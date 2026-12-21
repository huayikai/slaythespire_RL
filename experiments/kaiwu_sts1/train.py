"""Independent Kaiwu-style STS1 training entry point (DAG map + FiLM multi-head QK)."""

import argparse
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sts_rl import native as N, run_seed
from sts_rl.rewards import combat_hp_lost

from sts1_ppo.model import BATTLE_COL, LAYOUT, SCREEN, SCREEN_COL, policy_action_mask
from sts1_ppo.train import (ModelEMA, Rollout, as_tensor, build_optimizers, checkpoint,
                            optimize, read_checkpoint, resolve_device, summarize, write_scalars)

from .model import KaiwuPolicy, load_kaiwu_weights
from .rewards import AlphaDefectEnv


MODEL = 'kaiwu_dag_film_qk'
LOCKED_CONFIG = ('seed', 'character', 'ascension', 'final_act', 'd_model', 'layers', 'heads',
                 'score_heads', 'action_preview', 'paper_heads', 'future_head', 'privileged',
                 'hl_detach', 'action_cross_attn', 'deck_pma', 'pma_seeds',
                 'relic_tokens', 'pma_multi_token',
                 'practice_fraction', 'num_envs',
                 'max_episode_steps', 'gamma', 'gae_lambda', 'dual_gae', 'macro_gae_lambda')

# Conditional draft pairs (key, has_card_A, offered_card_B) monitored on standard-start runs.
COND_DRAFT_PAIRS = (
    ('fnp_given_corr', 'Corruption', 'Feel No Pain'),
    ('de_given_corr', 'Corruption', 'Dark Embrace'),
    ('bp_given_de', 'Dark Embrace', 'Burning Pact'),
    ('tg_given_de', 'Dark Embrace', 'True Grit'),
    ('sw_given_fnp', 'Feel No Pain', 'Second Wind'),
    ('corr_given_fnp', 'Feel No Pain', 'Corruption'),
    ('pt_given_ev', 'Evolve', 'Power Through'),
    ('ev_given_pt', 'Power Through', 'Evolve'),
    ('sw_given_pt', 'Power Through', 'Second Wind'),
    ('ent_given_bar', 'Barricade', 'Entrench'),
    ('bs_given_bar', 'Barricade', 'Body Slam'),
)
SYNERGY_PRACTICE_GROUPS = ('exhaust', 'evolve', 'barricade', 'strength')


def _base_card_name(name):
    return str(name).rstrip('+')


def _archetype_flags(deck):
    cards = {_base_card_name(c) for c in deck}
    exhaust_payoffs = cards & {'Corruption', 'Feel No Pain', 'Dark Embrace'}
    exhaust_all = cards & {'Corruption', 'Feel No Pain', 'Dark Embrace', 'Burning Pact', 'True Grit', 'Second Wind'}
    form_exhaust = bool(exhaust_payoffs) and len(exhaust_all) >= 2
    form_evolve = ('Evolve' in cards) and bool(cards & {'Power Through', 'Reckless Charge', 'Wild Strike', 'Immolate', 'Fire Breathing'})
    form_barricade = ('Barricade' in cards) and bool(cards & {'Entrench', 'Body Slam', 'Impervious'})
    return form_exhaust, form_evolve, form_barricade


def _conditional_draft_counts(ep):
    """Per-episode conditional draft counts {key: [hit_with_A, tot_with_A, hit_no_A, tot_no_A]}."""
    offers = ep.get('card_offers')
    if not offers:
        return {}
    held = set()
    for cid in ep.get('start_cards', ()):
        if isinstance(cid, int) and 0 <= cid < len(N.CARD_NAMES):
            held.add(_base_card_name(N.CARD_NAMES[cid]))
        else:
            held.add(_base_card_name(cid))
    added = sorted(ep.get('cards_added', ()), key=lambda x: x.get('floor', 0))
    add_i = 0
    counts = {}
    for offer in offers:
        fl = offer.get('floor', 0)
        while add_i < len(added) and added[add_i].get('floor', 0) < fl:
            held.add(_base_card_name(added[add_i].get('card', '')))
            add_i += 1
        offered = {_base_card_name(c) for c in offer.get('cards', ())}
        picked = _base_card_name(offer['picked']) if offer.get('picked') else None
        for key, card_a, card_b in COND_DRAFT_PAIRS:
            if card_b in offered:
                c = counts.get(key)
                if c is None:
                    c = [0, 0, 0, 0]
                    counts[key] = c
                if card_a in held:
                    c[1] += 1
                    if picked == card_b:
                        c[0] += 1
                else:
                    c[3] += 1
                    if picked == card_b:
                        c[2] += 1
        if picked:
            held.add(picked)
    return counts


def _summarize_conditional_drafts(window):
    totals = {key: [0, 0, 0, 0] for key, _, _ in COND_DRAFT_PAIRS}
    for ep_counts in window:
        for key, vals in ep_counts.items():
            t = totals[key]
            t[0] += vals[0]
            t[1] += vals[1]
            t[2] += vals[2]
            t[3] += vals[3]
    out = {}
    for key, _, _ in COND_DRAFT_PAIRS:
        h_a, n_a, h_no, n_no = totals[key]
        out[f'{key}_yes'] = (h_a / n_a) if n_a >= 5 else None
        out[f'{key}_no'] = (h_no / n_no) if n_no >= 5 else None
    return out


def make_env(cfg, n, training=False):
    practice_slots = 0
    if training and cfg.practice_fraction:
        practice_slots = min(n - 1, max(1, round(n * cfg.practice_fraction)))
    return AlphaDefectEnv(
        n=n,
        ascension=cfg.ascension,
        threads=min(n, cfg.env_threads),
        max_steps=cfg.max_episode_steps,
        final_act=cfg.final_act,
        floor_reward=cfg.floor_reward,
        elite_reward=cfg.elite_reward,
        act1_boss_reward=cfg.act1_boss_reward,
        act2_boss_reward=cfg.act2_boss_reward,
        act3_boss_reward=cfg.act3_boss_reward,
        act3_boss2_reward=cfg.act3_boss2_reward,
        win_reward=cfg.win_reward,
        key_reward=cfg.key_reward,
        act4_reward=cfg.act4_reward,
        heart_reward=cfg.heart_reward,
        loop_cut=cfg.loop_cut,
        stall_turns=cfg.stall_turns if training else cfg.eval_stall_turns,
        copy=False,
        characters=cfg.character,
        start_share=float(getattr(cfg, 'start_share', 0.0)) if training else 0.0,
        start_max=int(getattr(cfg, 'start_max', 0)) if training else 0,
        thin_share=float(getattr(cfg, 'thin_share', 0.0)) if training else 0.0,
        synergy_start_share=float(getattr(cfg, 'synergy_start_share', 0.0)) if training else 0.0,
        practice_slots=practice_slots,
        practice_boss_fraction=cfg.practice_boss_fraction if practice_slots else None,
        practice_act_weights=tuple(cfg.practice_act_weights),
        practice_mix_fraction=cfg.practice_mix_fraction if practice_slots else 0.0,
        practice_synergy_share=cfg.practice_synergy_share if practice_slots else 0.0,
        practice_bank_share=cfg.practice_bank_share if practice_slots else 0.0,
        practice_deck_bank=cfg.practice_deck_bank if practice_slots else None,
        practice_boss_chain=bool(getattr(cfg, 'practice_boss_chain', False)) if practice_slots else False,
    )


@torch.no_grad()
def evaluate_kaiwu(model, cfg, episodes, seed, device, ema=None):
    eval_model = model
    if ema is not None:
        eval_model = deepcopy(model)
        ema.copy_to(eval_model)
    eval_model.eval()
    result = []
    gold_taken = gold_skipped = 0
    combat_damage = 0.0
    choice_offset, n_choices, choice_width = LAYOUT['choices']
    choice_end = choice_offset + n_choices * choice_width
    gold_kind = N.CHOICE_KINDS.index('GOLD')
    skip_kind = N.CHOICE_KINDS.index('SKIP')
    for start in range(0, episodes, cfg.num_envs):
        n = min(cfg.num_envs, episodes - start)
        env = make_env(cfg, n, training=False)
        obs, info = env.reset(seed=seed + start)
        outcomes = [None] * n
        active = np.ones(n, dtype=bool)
        pending = n
        use_bf16 = bool(getattr(cfg, 'bf16', False)) and device.type == 'cuda'
        while pending:
            mask = as_tensor(policy_action_mask(obs, info['mask']), device).bool()
            preview = as_tensor(env.action_previews(), device) if cfg.action_preview else None
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = eval_model(as_tensor(obs, device), mask, preview)
            actions = logits.float().masked_fill(~mask, -torch.inf).argmax(dim=1).cpu().numpy()
            kinds = obs[:, choice_offset:choice_end].reshape(n, n_choices, choice_width)[:, :, 0]
            rewards = active & (obs[:, SCREEN_COL] == SCREEN['REWARDS'])
            choosing = (actions >= N.ACT_CHOOSE) & (actions < N.ACT_CONFIRM)
            chosen = kinds[np.arange(n), np.clip(actions - N.ACT_CHOOSE, 0, n_choices - 1)]
            gold_taken += int(np.count_nonzero(rewards & choosing & (chosen == gold_kind)))
            leaving = rewards & choosing & (chosen == skip_kind)
            gold_skipped += int(np.count_nonzero((kinds == gold_kind) & leaving[:, None]))
            prior = obs[:, :BATTLE_COL + 1].copy()
            obs, _, terminated, truncated, info = env.step(actions)
            hp_after = np.where(terminated | truncated, info['final_obs'][:, 0], obs[:, 0])
            combat_damage += float(combat_hp_lost(prior, hp_after)[active].sum())
            for ep in info['episodes']:
                slot = ep['slot']
                if outcomes[slot] is None:
                    outcomes[slot] = ep
                    active[slot] = False
                    pending -= 1
        result.extend(outcomes)
    stats = summarize(result)
    stats['mean_combat_hp_loss'] = combat_damage / episodes
    stats['reward_gold_claims'] = gold_taken
    stats['reward_gold_skips'] = gold_skipped
    stats['reward_gold_claim_rate'] = gold_taken / (gold_taken + gold_skipped) if gold_taken + gold_skipped else None
    return stats


def parse_args(argv):
    pre = argparse.ArgumentParser(add_help=False)
    source = pre.add_mutually_exclusive_group()
    source.add_argument('--resume', type=Path)
    source.add_argument('--init-from', type=Path)
    head, _ = pre.parse_known_args(argv)
    saved = read_checkpoint(head.resume or head.init_from) if (head.resume or head.init_from) else None

    p = argparse.ArgumentParser(description=__doc__, parents=[pre])
    p.add_argument('--out', required=True)
    p.add_argument('--total-steps', type=int, default=1_000_000)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--character', choices=[name.lower() for name in N.CHARACTERS], default='ironclad')
    p.add_argument('--ascension', type=int, choices=range(21), default=0)
    p.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--floor-reward', type=float, default=0.02)
    p.add_argument('--elite-reward', type=float, default=0.0,
                   help='Optional per-elite clean win shaping reward (e.g. 0.08 to break elite avoidance)')
    p.add_argument('--act1-boss-reward', type=float, default=0.5)
    p.add_argument('--act2-boss-reward', type=float, default=0.5)
    p.add_argument('--act3-boss-reward', type=float, default=1.5)
    p.add_argument('--act3-boss2-reward', type=float, default=2.0)
    p.add_argument('--win-reward', type=float, default=2.0)
    p.add_argument('--key-reward', type=float, default=0.0)
    p.add_argument('--act4-reward', type=float, default=0.0)
    p.add_argument('--heart-reward', type=float, default=2.0)

    p.add_argument('--num-envs', type=int, default=64)
    p.add_argument('--env-threads', type=int, default=8)
    p.add_argument('--torch-threads', type=int, default=2)
    p.add_argument('--max-episode-steps', type=int, default=5000)
    p.add_argument('--loop-cut', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--stall-turns', type=int, default=8)
    p.add_argument('--eval-stall-turns', type=int, default=20)
    p.add_argument('--start-share', type=float, default=0.0,
                   help='Training-only share of full runs starting with 1 random Rare + 2 Uncommon + up to start-max cards')
    p.add_argument('--start-max', type=int, default=4,
                   help='Max random start cards when --start-share > 0 (minimum 3 when triggered)')
    p.add_argument('--thin-share', type=float, default=0.0,
                   help='Training-only share of full runs starting with 2 Strikes and 2 Defends removed')
    p.add_argument('--synergy-start-share', type=float, default=0.0,
                   help='Training-only share of full runs starting with curated archetype synergy pair (60%%) or single core seed (40%%)')

    p.add_argument('--d-model', type=int, default=256)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--score-heads', type=int, default=8)
    p.add_argument('--action-preview', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--action-cross-attn', action=argparse.BooleanOptionalAction, default=True,
                   help='Enable Action-to-Entity Cross-Attention over board tokens before MHQK scoring')
    p.add_argument('--deck-pma', action=argparse.BooleanOptionalAction, default=True,
                   help='Enable Multi-Query Set-Attention Pooling (PMA) over piles, deck, and relics')
    p.add_argument('--pma-seeds', type=int, default=4,
                   help='Number of learned query seeds per pile when --deck-pma is enabled')
    p.add_argument('--relic-tokens', action=argparse.BooleanOptionalAction, default=True,
                   help='Feed each held relic as an individual token into the Transformer & Action Cross-Attention')
    p.add_argument('--pma-multi-token', action=argparse.BooleanOptionalAction, default=True,
                   help='Emit all PMA seed vectors for non-empty card piles as separate Transformer tokens')
    p.add_argument('--init-from-ema', action=argparse.BooleanOptionalAction, default=True,
                   help='When using --init-from, load EMA shadow weights if available in checkpoint')
    p.add_argument('--paper-heads', action=argparse.BooleanOptionalAction, default=True,
                   help='Enable privileged critic + HL-Gauss value + combat outcome auxiliary heads')
    p.add_argument('--privileged', action=argparse.BooleanOptionalAction, default=True,
                   help='Provide privileged critic inputs during training when --paper-heads is enabled')
    p.add_argument('--future-head', action=argparse.BooleanOptionalAction, default=True,
                   help='Enable 12-step candidate future readout head (requires --paper-heads)')
    p.add_argument('--hl-detach', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--hl-coef', type=float, default=0.1)
    p.add_argument('--aux-coef', type=float, default=0.25)
    p.add_argument('--fh-coef', type=float, default=0.05)

    p.add_argument('--practice-fraction', type=float, default=0.5)
    p.add_argument('--practice-boss-fraction', type=float, default=0.20)
    p.add_argument('--practice-act-weights', type=float, nargs=4, default=[0.35, 0.55, 0.10, 0.0],
                   metavar='WEIGHT')
    p.add_argument('--practice-mix-fraction', type=float, default=0.0,
                   help='Fixed share of practice fights using synthetic mixed/synergy decks (e.g. 0.15-0.20 early)')
    p.add_argument('--practice-synergy-share', type=float, default=0.0,
                   help='Share of synthetic practice decks seeded with a defensive/engine synergy pack (e.g. 0.0-0.2)')
    p.add_argument('--practice-bank-share', type=float, default=0.0,
                   help='Share of synthetic practice decks drawn from --practice-deck-bank (e.g. 0.5-0.6)')
    p.add_argument('--practice-deck-bank', default=None,
                   help='External JSON/JSONL file or .run/.json.gz directory of real winning/Heart decks')
    p.add_argument('--practice-boss-chain', action=argparse.BooleanOptionalAction, default=False,
                   help='On A20 Act 3 Boss (and Act 4 Shield & Spear) practice, chain directly into the second boss / The Heart with remaining HP and potions')

    p.add_argument('--rollout-steps', type=int, default=256)
    p.add_argument('--minibatch', type=int, default=2048)
    p.add_argument('--grad-accum', type=int, default=1)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--optimizer', choices=('adam', 'muon'), default='muon')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--muon-lr', type=float, default=None)
    p.add_argument('--fh-lr', type=float, default=1e-4)
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--gamma', type=float, default=1.0)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--dual-gae', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--macro-gae-lambda', type=float, default=0.95)
    p.add_argument('--fight-end-center', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--target-kl', type=float, default=0.03)
    p.add_argument('--value-coef', type=float, default=0.5)
    p.add_argument('--entropy-coef', type=float, default=0.01)
    p.add_argument('--macro-entropy-coef', type=float, default=0.05)
    p.add_argument('--macro-explore', type=float, default=0.0,
                   help='Forced uniform mixture exploration scale on out-of-combat full-run screens (e.g. 1.0)')
    p.add_argument('--card-entropy-coef', type=float, default=None,
                   help='Optional entropy weight for drafting/build screens (REWARDS/SHOP/BOSS_RELIC/out-of-combat CARD_SELECT)')
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--save-every', type=int, default=50)
    p.add_argument('--keep-every-steps', type=int, default=20_000_000,
                   help='Save non-overwritten milestone checkpoints (ckpt_XXXm.pt) every N env steps (0 = disable)')
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--eval-episodes', type=int, default=128)
    p.add_argument('--eval-seed', type=int, default=200001)
    p.add_argument('--tensorboard', action=argparse.BooleanOptionalAction, default=True)

    if saved:
        if saved['config'].get('model') != MODEL or saved['format'] != 2:
            p.error('--resume/--init-from needs a Kaiwu DAG+FiLM-QK checkpoint from this experiment')
        skip = {'resume', 'init_from', 'out'}
        if head.init_from:
            skip.add('total_steps')
        defaults = {key: value for key, value in saved['config'].items() if key not in skip}
        if head.resume:
            if 'paper_heads' not in saved['config']:
                defaults.setdefault('paper_heads', False)
                defaults.setdefault('future_head', False)
                defaults.setdefault('privileged', False)
            defaults.setdefault('action_cross_attn', False)
            defaults.setdefault('deck_pma', False)
            defaults.setdefault('relic_tokens', False)
            defaults.setdefault('pma_multi_token', False)
        p.set_defaults(**defaults)
    cfg = p.parse_args(argv)
    cfg.model = MODEL
    if saved and cfg.resume:
        for key in LOCKED_CONFIG:
            if key in saved['config'] and getattr(cfg, key) != saved['config'][key]:
                p.error(f'cannot change {key} when resuming')
        if cfg.total_steps <= saved['step']:
            p.error('--total-steps must exceed the saved step')
    if saved and cfg.init_from:
        for key in ('d_model', 'layers', 'heads', 'score_heads', 'action_preview'):
            if key in saved['config'] and getattr(cfg, key) != saved['config'][key]:
                p.error(f'cannot change architecture field {key} with --init-from')

    positive = ('total_steps', 'num_envs', 'env_threads', 'torch_threads', 'max_episode_steps', 'd_model',
                'layers', 'heads', 'score_heads', 'pma_seeds', 'rollout_steps', 'minibatch', 'grad_accum', 'epochs',
                'lr', 'fh_lr', 'clip', 'target_kl', 'max_grad_norm', 'save_every', 'log_every')
    if any(not np.isfinite(getattr(cfg, key)) or getattr(cfg, key) <= 0 for key in positive):
        p.error('step counts, sizes, learning rate and clipping limits must be positive and finite')
    if cfg.d_model < 2 or cfg.d_model % cfg.heads or cfg.d_model % cfg.score_heads:
        p.error('--d-model must be divisible by --heads and --score-heads')
    if not 0 <= cfg.practice_fraction < 1 or (cfg.practice_fraction and cfg.num_envs < 2):
        p.error('--practice-fraction requires [0, 1) and at least two environments when enabled')
    if not 0 <= cfg.practice_boss_fraction <= 1:
        p.error('--practice-boss-fraction must be in [0, 1]')
    if (not 0 <= cfg.practice_mix_fraction <= 1 or not 0 <= cfg.practice_synergy_share <= 1
            or not 0 <= cfg.practice_bank_share <= 1
            or cfg.practice_synergy_share + cfg.practice_bank_share > 1.0 + 1e-9):
        p.error('--practice-mix-fraction, --practice-synergy-share and --practice-bank-share must be in [0, 1] with synergy + bank <= 1')
    if cfg.practice_bank_share > 0 and not cfg.practice_deck_bank:
        p.error('--practice-bank-share > 0 requires --practice-deck-bank')
    if not all(np.isfinite(w) and w >= 0 for w in cfg.practice_act_weights) or not any(cfg.practice_act_weights):
        p.error('--practice-act-weights requires four nonnegative finite weights with at least one positive')
    if any(not 0 <= value <= 1 for value in (cfg.gamma, cfg.gae_lambda, cfg.macro_gae_lambda)):
        p.error('discount and GAE coefficients must be in [0, 1]')
    if not (0 <= cfg.ema_decay < 1):
        p.error('--ema-decay must be in [0, 1)')
    if cfg.stall_turns < 0 or cfg.eval_stall_turns < 0:
        p.error('--stall-turns and --eval-stall-turns must be nonnegative')
    if cfg.keep_every_steps < 0:
        p.error('--keep-every-steps must be nonnegative')
    if (not 0 <= cfg.start_share <= 1 or not 0 <= cfg.thin_share <= 1 or not 0 <= cfg.synergy_start_share <= 1
            or cfg.start_share + cfg.thin_share + cfg.synergy_start_share > 1.0 + 1e-9 or cfg.start_max < 0):
        p.error('--start-share, --thin-share and --synergy-start-share must be in [0, 1] with sum <= 1 and --start-max >= 0')
    if any(not np.isfinite(value) or value < 0 for value in (
            cfg.floor_reward, cfg.elite_reward, cfg.act1_boss_reward, cfg.act2_boss_reward, cfg.act3_boss_reward,
            cfg.act3_boss2_reward, cfg.win_reward, cfg.key_reward, cfg.act4_reward, cfg.heart_reward,
            cfg.hl_coef, cfg.aux_coef, cfg.fh_coef,
            cfg.value_coef, cfg.entropy_coef, cfg.macro_entropy_coef, cfg.macro_explore)):
        p.error('reward, aux, value, entropy and explore coefficients must be nonnegative and finite')
    if cfg.card_entropy_coef is not None and (not np.isfinite(cfg.card_entropy_coef) or cfg.card_entropy_coef < 0):
        p.error('--card-entropy-coef must be nonnegative and finite')
    if not cfg.deck_pma:
        cfg.pma_multi_token = False
    if not cfg.paper_heads:
        cfg.future_head = False
        cfg.privileged = False
    if cfg.muon_lr is None:
        cfg.muon_lr = 2.0 * cfg.lr
    elif not np.isfinite(cfg.muon_lr) or cfg.muon_lr <= 0:
        p.error('--muon-lr must be positive and finite')
    cfg.resume = str(cfg.resume) if cfg.resume else None
    cfg.init_from = str(cfg.init_from) if cfg.init_from else None
    return cfg, saved


def main(argv=None):
    cfg, saved = parse_args(argv)
    device = resolve_device(cfg.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    practice_slots = 0
    if cfg.practice_fraction:
        practice_slots = min(cfg.num_envs - 1, max(1, round(cfg.num_envs * cfg.practice_fraction)))

    model = KaiwuPolicy(
        cfg.d_model, cfg.layers, cfg.heads, cfg.action_preview,
        bool(practice_slots), score_heads=cfg.score_heads,
        paper_heads=cfg.paper_heads, future_head=cfg.future_head, hl_detach=cfg.hl_detach,
        action_cross_attn=cfg.action_cross_attn, deck_pma=cfg.deck_pma, pma_seeds=cfg.pma_seeds,
        relic_tokens=cfg.relic_tokens, pma_multi_token=cfg.pma_multi_token,
    ).to(device)
    if saved:
        upgraded, loaded_ema = load_kaiwu_weights(
            model, saved, bool(practice_slots),
            allow_upgrade=bool(cfg.init_from),
            use_ema=bool(cfg.init_from and cfg.init_from_ema),
        )
        if loaded_ema:
            print('Initialized Kaiwu weights from checkpoint EMA shadow.', flush=True)
        if upgraded:
            print('Upgraded Kaiwu checkpoint with zero-initialized new modules/heads.', flush=True)

    optimizer, muon, fh_opt, own_clip = build_optimizers(model, cfg, device)
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay > 0 else None

    step = update = episodes_total = 0
    recent = deque(maxlen=100)
    recent_standard = deque(maxlen=200)
    recent_syn_single = deque(maxlen=200)
    recent_syn_pair = deque(maxlen=200)
    draft_standard = deque(maxlen=400)
    practice_recent = deque(maxlen=100)
    practice_boss_results = [deque(maxlen=100) for _ in range(4)]
    practice_act4_chain = deque(maxlen=200)
    practice_heart_chain = deque(maxlen=200)
    practice_heart_direct = deque(maxlen=200)
    practice_syn_groups = {g: deque(maxlen=100) for g in SYNERGY_PRACTICE_GROUPS}
    if saved and cfg.resume:
        optimizer.load_state_dict(saved['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = cfg.lr
        if muon is not None and saved.get('muon') is not None:
            muon.load_state_dict(saved['muon'])
        if fh_opt is not None and saved.get('fh_opt') is not None:
            fh_opt.load_state_dict(saved['fh_opt'])
            for group in fh_opt.param_groups:
                group['lr'] = cfg.fh_lr
        if ema is not None and saved.get('ema') is not None:
            ema.load_state_dict(saved['ema'], device)
        step, update, episodes_total = saved['step'], saved['update'], saved['episodes_total']
        recent.extend(saved['recent'])
        rng.bit_generator.state = saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        print(f'Resuming from step {step}, update {update} with fresh game episodes.', flush=True)
    del saved

    forward_fn = torch.compile(model, dynamic=True) if (cfg.compile and device.type == 'cuda') else model
    env = make_env(cfg, cfg.num_envs, training=True)
    if cfg.paper_heads and cfg.privileged:
        env.native.enable_critic_training()
    obs, info = env.reset(seed=run_seed(cfg.seed, step) if cfg.resume else cfg.seed)
    mask = info['mask']
    batch = Rollout(cfg.rollout_steps, cfg.num_envs, cfg.action_preview, bool(practice_slots),
                    paper=cfg.paper_heads, use_privileged=cfg.privileged)
    out = Path(cfg.out)
    SummaryWriter = None
    if cfg.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(cfg), indent=2), encoding='utf-8')
    print(f'{cfg.model} on {device}, {sum(p.numel() for p in model.parameters()):,} parameters'
          f' (d={cfg.d_model}, L={cfg.layers}, score_heads={cfg.score_heads}, xattn={cfg.action_cross_attn},'
          f' pma={cfg.deck_pma}({cfg.pma_seeds},multi={cfg.pma_multi_token}), relic_tok={cfg.relic_tokens},'
          f' paper={cfg.paper_heads}, priv={cfg.privileged}, fh={cfg.future_head}, opt={cfg.optimizer},'
          f' ema={cfg.ema_decay}, elite_r={cfg.elite_reward}, macro_exp={cfg.macro_explore},'
          f' start={cfg.start_share}(max={cfg.start_max}), thin={cfg.thin_share},'
          f' syn_start={cfg.synergy_start_share},'
          f' bf16={cfg.bf16 and device.type == "cuda"})', flush=True)

    board = SummaryWriter(str(out / 'tensorboard'), flush_secs=10) if SummaryWriter is not None else nullcontext()
    keep_every = int(getattr(cfg, 'keep_every_steps', 0))
    next_keep_step = ((step // keep_every) + 1) * keep_every if keep_every > 0 else 0
    with (out / 'metrics.jsonl').open('w', encoding='utf-8') as log, board as writer:
        while step < cfg.total_steps:
            start = perf_counter()
            obs, mask, last, episodes = batch.collect(env, model, obs, mask, device, bf16=cfg.bf16,
                                                      macro_explore=cfg.macro_explore)
            sampled = perf_counter()
            stats = optimize(model, optimizer, batch, last, cfg, device, rng,
                             own_clip=own_clip, muon=muon, fh_opt=fh_opt, forward_fn=forward_fn)
            if ema is not None:
                ema.update(model)
            step += batch.actions.size
            update += 1
            for ep in episodes:
                if ep.get('practice'):
                    practice_recent.append(ep)
                    if not ep['truncated']:
                        syn_g = ep.get('synergy_group')
                        if syn_g in practice_syn_groups:
                            practice_syn_groups[syn_g].append(bool(ep['won']))
                        if ep.get('act4_chain'):
                            practice_act4_chain.append(ep)
                            if ep.get('act4_reached_heart'):
                                practice_heart_chain.append(ep)
                        elif ep['room'] == 'BOSS':
                            practice_boss_results[ep['act'] - 1].append(ep['won'])
                            if ep['act'] == 4:
                                practice_heart_direct.append(ep)
                else:
                    episodes_total += 1
                    summary = {key: ep[key] for key in ('act', 'floor', 'won', 'final_act', 'truncated', 'return', 'length')}
                    summary['stalled'] = bool(ep.get('stalled', False))
                    summary['path'] = [room for room in ep['path'] if room['room'] == 'BOSS']
                    curr = int(ep.get('start_curriculum', 0))
                    summary['start_curriculum'] = curr
                    f_ex, f_ev, f_bar = _archetype_flags(ep.get('deck', ()))
                    summary['form_exhaust'] = f_ex
                    summary['form_evolve'] = f_ev
                    summary['form_barricade'] = f_bar
                    recent.append(summary)
                    if curr == 0:
                        recent_standard.append(summary)
                        draft_standard.append(_conditional_draft_counts(ep))
                    elif curr == 3:
                        recent_syn_single.append(summary)
                    elif curr == 4:
                        recent_syn_pair.append(summary)
            train_stats = summarize(recent)
            train_stats['episodes_total'] = episodes_total
            if recent_standard:
                n_std = len(recent_standard)
                train_stats['standard_episodes'] = n_std
                train_stats['standard_win_rate'] = sum(e['won'] for e in recent_standard) / n_std
                train_stats['standard_mean_floor'] = sum(e['floor'] for e in recent_standard) / n_std
                train_stats['standard_act4_reach_rate'] = sum(e['act'] >= 4 for e in recent_standard) / n_std
                train_stats['std_form_exhaust'] = sum(e['form_exhaust'] for e in recent_standard) / n_std
                train_stats['std_form_evolve'] = sum(e['form_evolve'] for e in recent_standard) / n_std
                train_stats['std_form_barricade'] = sum(e['form_barricade'] for e in recent_standard) / n_std
            else:
                train_stats['standard_episodes'] = 0
                train_stats['standard_win_rate'] = None
                train_stats['standard_mean_floor'] = None
                train_stats['standard_act4_reach_rate'] = None
                train_stats['std_form_exhaust'] = None
                train_stats['std_form_evolve'] = None
                train_stats['std_form_barricade'] = None
            train_stats['synergy_single_episodes'] = len(recent_syn_single)
            train_stats['synergy_single_win_rate'] = (
                sum(e['won'] for e in recent_syn_single) / len(recent_syn_single) if recent_syn_single else None
            )
            train_stats['synergy_single_mean_floor'] = (
                sum(e['floor'] for e in recent_syn_single) / len(recent_syn_single) if recent_syn_single else None
            )
            train_stats['synergy_pair_episodes'] = len(recent_syn_pair)
            train_stats['synergy_pair_win_rate'] = (
                sum(e['won'] for e in recent_syn_pair) / len(recent_syn_pair) if recent_syn_pair else None
            )
            train_stats['synergy_pair_mean_floor'] = (
                sum(e['floor'] for e in recent_syn_pair) / len(recent_syn_pair) if recent_syn_pair else None
            )
            draft_stats = _summarize_conditional_drafts(draft_standard) if draft_standard else {}
            stats['learning_rate'] = optimizer.param_groups[0]['lr']
            speed = {'steps_per_second': batch.actions.size / (perf_counter() - start),
                     'rollout_steps_per_second': batch.actions.size / (sampled - start)}
            row = {'step': step, 'update': update, **speed, 'train': train_stats, **stats}
            if draft_stats:
                row['draft'] = draft_stats
            if practice_slots:
                n_p = len(practice_recent)
                completed = sum(not e['truncated'] for e in practice_recent)
                synth_completed = [e for e in practice_recent if e.get('synthetic') and not e['truncated']]
                bank_completed = [e for e in practice_recent if e.get('practice_source') == 'bank' and not e['truncated']]
                row['practice'] = {
                    'pool_size': env.native.practice_pool_size,
                    'step_share': float(batch.practice.mean()),
                    'episodes': n_p,
                    'win_rate': sum(e['won'] for e in practice_recent) / completed if completed else None,
                    'mean_hp_lost': sum(e['hp_lost'] for e in practice_recent) / n_p if n_p else None,
                    'boss_share': sum(e['room'] == 'BOSS' for e in practice_recent) / n_p if n_p else None,
                    'elite_share': sum(e['room'] == 'ELITE' for e in practice_recent) / n_p if n_p else None,
                    'synthetic_share': sum(bool(e.get('synthetic')) for e in practice_recent) / n_p if n_p else None,
                    'synthetic_win_rate': (sum(e['won'] for e in synth_completed) / len(synth_completed)
                                           if synth_completed else None),
                    'bank_share': sum(e.get('practice_source') == 'bank' for e in practice_recent) / n_p if n_p else None,
                    'bank_win_rate': (sum(e['won'] for e in bank_completed) / len(bank_completed)
                                      if bank_completed else None),
                    'synergy_share': sum(e.get('practice_source') == 'synergy' for e in practice_recent) / n_p if n_p else None,
                    'random_share': sum(e.get('practice_source') == 'random' for e in practice_recent) / n_p if n_p else None,
                }
                for g in SYNERGY_PRACTICE_GROUPS:
                    res = practice_syn_groups[g]
                    row['practice'][f'synergy_{g}_wr'] = sum(res) / len(res) if res else None
                for act, results in enumerate(practice_boss_results, start=1):
                    row['practice'][f'act{act}_boss_win_rate'] = sum(results) / len(results) if results else None
                    row['practice'][f'act{act}_boss_episodes'] = len(results)
                if practice_act4_chain:
                    n_c = len(practice_act4_chain)
                    row['practice']['act4_chain_win_rate'] = sum(e['won'] for e in practice_act4_chain) / n_c
                    row['practice']['shield_win_rate'] = sum(bool(e.get('act4_reached_heart')) for e in practice_act4_chain) / n_c
                    row['practice']['shield_hp_loss'] = sum(e.get('shield_hp_loss', 0) for e in practice_act4_chain) / n_c
                else:
                    row['practice']['act4_chain_win_rate'] = None
                    row['practice']['shield_win_rate'] = None
                    row['practice']['shield_hp_loss'] = None
                row['practice']['heart_direct_win_rate'] = (
                    sum(e['won'] for e in practice_heart_direct) / len(practice_heart_direct)
                    if practice_heart_direct else None
                )
                if practice_heart_chain:
                    n_hc = len(practice_heart_chain)
                    row['practice']['heart_chain_win_rate'] = sum(e['won'] for e in practice_heart_chain) / n_hc
                    row['practice']['heart_entry_hp'] = sum(e.get('heart_entry_hp', 0) for e in practice_heart_chain) / n_hc
                    row['practice']['heart_entry_potions'] = sum(e.get('heart_entry_potions', 0) for e in practice_heart_chain) / n_hc
                else:
                    row['practice']['heart_chain_win_rate'] = None
                    row['practice']['heart_entry_hp'] = None
                    row['practice']['heart_entry_potions'] = None
            final = step >= cfg.total_steps
            if final or update % cfg.save_every == 0:
                checkpoint(out / 'latest.pt', model, optimizer, cfg, step, update, rng, device, recent,
                           episodes_total, muon=muon, fh_opt=fh_opt, ema=ema)
            if keep_every > 0 and step >= next_keep_step:
                tag = f'{next_keep_step // 1_000_000:03d}m' if next_keep_step % 1_000_000 == 0 else f'{next_keep_step}'
                ckpt_path = out / f'ckpt_{tag}.pt'
                checkpoint(ckpt_path, model, optimizer, cfg, step, update, rng, device, recent,
                           episodes_total, muon=muon, fh_opt=fh_opt, ema=ema)
                print(f'Saved milestone checkpoint: {ckpt_path} (step={step:,})', flush=True)
                while next_keep_step <= step:
                    next_keep_step += keep_every
            if cfg.eval_episodes and (final or (cfg.eval_every and update % cfg.eval_every == 0)):
                row['eval'] = evaluate_kaiwu(model, cfg, cfg.eval_episodes, cfg.eval_seed, device, ema=ema)
            line = json.dumps(row, allow_nan=False)
            log.write(line + '\n')
            log.flush()
            if writer is not None:
                write_scalars(writer, 'train', train_stats, step)
                write_scalars(writer, 'ppo', stats, step)
                write_scalars(writer, 'speed', speed, step)
                if practice_slots:
                    write_scalars(writer, 'practice', row['practice'], step)
                if 'draft' in row:
                    write_scalars(writer, 'draft', row['draft'], step)
                if 'eval' in row:
                    write_scalars(writer, 'eval', row['eval'], step)
            if final or update == 1 or update % cfg.log_every == 0 or 'eval' in row:
                print(line, flush=True)


if __name__ == '__main__':
    main()
