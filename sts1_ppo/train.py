"""Synchronous clipped PPO using the batched C++ environment."""

import argparse
from collections import deque
from copy import deepcopy
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from sts_rl import StsVecEnv, RewardConfig, native as N, run_seed
from sts_rl.rewards import combat_hp_lost
from .model import (ACTION_PREVIEW_W, BATTLE_COL, LAYOUT, SCREEN, SCREEN_COL,
                    build_model, distribution, env_signature, policy_action_mask)


def as_tensor(x, device):
    return torch.as_tensor(x, device=device)


def compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam, trace_cut=None):
    next_values = np.where(terminated, 0.0, next_values)
    deltas = rewards + gamma * next_values - values
    keep = ~(terminated | truncated)
    if trace_cut is not None:
        keep &= ~trace_cut
    advantages = np.empty_like(values)
    carry = np.zeros(values.shape[1], dtype=np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        carry = deltas[t] + gamma * lam * keep[t] * carry
        advantages[t] = carry
    return advantages, advantages + values


def compute_dual_gae(rewards, values, next_values, terminated, truncated, battle, combat_cut,
                     gamma, lam, macro_lam):
    advantages, _ = compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam, combat_cut)

    # For each slot, walk back to the previous non-combat decision. Sum the intervening
    # rewards without a per-action discount, cutting at episode and rollout boundaries.
    interval_reward = np.zeros_like(values[0])
    next_macro_value = next_values[-1].copy()
    macro_carry = np.zeros_like(interval_reward)
    for t in range(len(rewards) - 1, -1, -1):
        ended = terminated[t] | truncated[t]
        interval_reward[ended] = 0
        macro_carry[ended] = 0
        next_macro_value[ended] = np.where(terminated[t, ended], 0.0, next_values[t, ended])
        interval_reward += rewards[t]
        macro = ~battle[t]
        macro_carry[macro] = (interval_reward[macro] + next_macro_value[macro] - values[t, macro]
                              + macro_lam * macro_carry[macro])
        advantages[t, macro] = macro_carry[macro]
        interval_reward[macro] = 0
        next_macro_value[macro] = values[t, macro]

    return advantages, advantages + values


def normalize_advantage(advantage):
    if advantage.size < 2:
        return advantage
    return (advantage - advantage.mean()) / max(float(advantage.std()), 1e-8)


class Rollout:
    def __init__(self, steps, n, action_preview=False, combat_practice=False, paper=False):
        shape = (steps, n)
        self.obs = np.empty((*shape, N.OBS_SIZE), dtype=np.float32)
        self.masks = np.empty((*shape, N.N_ACTIONS), dtype=np.bool_)
        self.actions = np.empty(shape, dtype=np.int64)
        self.logps = np.empty(shape, dtype=np.float32)
        self.values = np.empty(shape, dtype=np.float32)
        self.rewards = np.empty(shape, dtype=np.float32)
        self.term = np.empty(shape, dtype=np.bool_)
        self.trunc = np.empty(shape, dtype=np.bool_)
        self.trunc_values = np.zeros(shape, dtype=np.float32)
        self.previews = np.empty((*shape, N.N_ACTIONS, ACTION_PREVIEW_W), dtype=np.float32) if action_preview else None
        self.practice = np.empty(shape, dtype=np.bool_) if combat_practice else None
        self.privileged = np.empty((*shape, N.CRITIC_INPUT_W), dtype=np.int16) if paper else None
        self.after_hp = np.empty(shape, dtype=np.float32) if paper else None
        self.after_enemy = np.empty(shape, dtype=np.float32) if paper else None
        self.fight_result = np.empty(shape, dtype=np.int8) if paper else None
        self.pending_outcomes = None
        if paper:
            from .paper_losses import PendingCombatOutcomes
            self.pending_outcomes = PendingCombatOutcomes(n)

    @torch.no_grad()
    def collect(self, env, model, obs, mask, device):
        episodes = []
        model.eval()
        for t in range(len(self.obs)):
            # copy=False lets native buffers be reused. Snapshot before env.step().
            self.obs[t] = obs
            self.masks[t] = policy_action_mask(self.obs[t], mask)
            mask_t = as_tensor(self.masks[t], device)
            previews = None
            if self.previews is not None:
                self.previews[t] = env.action_previews()
                previews = as_tensor(self.previews[t], device)
            practice = None
            if self.practice is not None:
                self.practice[t] = env.practice_mask()
                practice = as_tensor(self.practice[t], device)
            kwargs = {}
            if self.privileged is not None:
                self.privileged[t] = env.native.critic_inputs()
                kwargs['privileged'] = as_tensor(self.privileged[t], device)
            logits, values = model(as_tensor(self.obs[t], device), mask_t, previews, practice, **kwargs)
            dist = distribution(logits, mask_t)
            action = dist.sample()
            self.actions[t] = action.cpu().numpy()
            self.logps[t] = dist.log_prob(action).cpu().numpy()
            self.values[t] = values.cpu().numpy()
            obs, reward, term, trunc, info = env.step(self.actions[t])
            self.rewards[t], self.term[t], self.trunc[t] = reward, term, trunc
            if self.privileged is not None:
                from .paper_losses import record_combat_step
                record_combat_step(self, t, obs, info['final_obs'], env.native.won)
            if trunc.any():
                final_obs = info['final_obs'][trunc]
                mode = None if self.practice is None else as_tensor(self.practice[t, trunc], device)
                tail = {}
                if self.privileged is not None:
                    final_mask = policy_action_mask(final_obs, env.native.final_critic_mask[trunc])
                    tail = {'mask': as_tensor(final_mask, device),
                            'privileged': as_tensor(env.native.critic_inputs(final=True)[trunc], device)}
                    if self.previews is not None:
                        tail['previews'] = as_tensor(env.native.final_critic_previews[trunc], device)
                self.trunc_values[t, trunc] = model.value(as_tensor(final_obs, device), mode, **tail).cpu().numpy()
            mask = info['mask']
            episodes.extend(info['episodes'])
        mode = None if self.practice is None else as_tensor(env.practice_mask(), device)
        tail = {}
        if self.privileged is not None:
            tail = {'mask': as_tensor(policy_action_mask(obs, mask), device),
                    'privileged': as_tensor(env.native.critic_inputs(), device)}
            if self.previews is not None:
                tail['previews'] = as_tensor(env.action_previews(), device)
        return obs, mask, model.value(as_tensor(obs, device), mode, **tail).cpu().numpy(), episodes

    def targets(self, last, gamma, lam, macro_lam=None):
        next_values = np.concatenate((self.values[1:], last[None]), axis=0)
        next_values[self.trunc] = self.trunc_values[self.trunc]
        if macro_lam is not None:
            battle = self.obs[..., BATTLE_COL].astype(bool)
            on_map = self.obs[..., SCREEN_COL] == SCREEN['MAP']
            floors = self.obs[..., LAYOUT['global'][0] + 3]
            turns = self.obs[..., LAYOUT['player'][0] + 4]
            combat_cut = np.zeros_like(battle)
            new_fight = battle[1:] & (~battle[:-1] | (floors[1:] != floors[:-1]) | (turns[1:] < turns[:-1]))
            combat_cut[:-1] = on_map[1:] | new_fight
            return compute_dual_gae(self.rewards, self.values, next_values, self.term, self.trunc, battle,
                                    combat_cut, gamma, lam, macro_lam)
        return compute_gae(self.rewards, self.values, next_values, self.term, self.trunc, gamma, lam)


def optimize(model, optimizer, batch, last, cfg, device, rng):
    macro_lam = cfg.macro_gae_lambda if cfg.dual_gae else None
    advantage, returns = batch.targets(last, cfg.gamma, cfg.gae_lambda, macro_lam)
    if cfg.dual_gae:
        battle = batch.obs[..., BATTLE_COL].astype(bool)
        if batch.practice is not None:
            battle |= batch.practice
        for group in (battle, ~battle):
            advantage[group] = normalize_advantage(advantage[group])
    elif batch.practice is None:
        advantage = (advantage - advantage.mean()) / max(float(advantage.std()), 1e-8)
    else:
        for group in (batch.practice, ~batch.practice):
            advantage[group] = normalize_advantage(advantage[group])
    total = batch.actions.size
    previews = None if batch.previews is None else batch.previews.reshape(total, N.N_ACTIONS, ACTION_PREVIEW_W)
    practice = None if batch.practice is None else batch.practice.ravel()
    arrays = (batch.obs.reshape(total, N.OBS_SIZE), batch.masks.reshape(total, N.N_ACTIONS),
              batch.actions.ravel(), batch.logps.ravel(), advantage.ravel(), returns.ravel())
    paper = batch.privileged is not None
    if paper:
        from .paper_losses import compute_labels, paper_losses
        aux, future = compute_labels(batch, last, model.future_readout is not None)
        delayed = batch.pending_outcomes.advance(batch)
        privileged = batch.privileged.reshape(total, -1)
        aux = aux.reshape(total, 3)
        future = future.reshape(total, 6) if future is not None else None
    paper_sums = np.zeros(3, dtype=np.float64)
    sums = np.zeros(7, dtype=np.float64)
    samples = 0
    model.train()
    for epoch in range(cfg.epochs):
        previous_kl, previous_samples = sums[4], samples
        order = rng.permutation(total)
        for start in range(0, total, cfg.minibatch):
            idx = order[start:start + cfg.minibatch]
            obs, mask, action, old_logp, adv, target = (as_tensor(x[idx], device) for x in arrays)
            preview = None if previews is None else as_tensor(previews[idx], device)
            mode = None if practice is None else as_tensor(practice[idx], device)
            if paper:
                output = model(obs, mask, preview, mode, as_tensor(privileged[idx], device), training_heads=True)
                logits, value = output[:2]
                future_target = None if future is None else as_tensor(future[idx], device)
                hl_loss, outcome_loss, future_loss = paper_losses(model, output, action, target,
                                                                  as_tensor(aux[idx], device), future_target)
            else:
                logits, value = model(obs, mask, preview, mode)
            dist = distribution(logits, mask)
            log_ratio = dist.log_prob(action) - old_logp
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)
            policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
            value_loss = F.mse_loss(value, target)
            action_entropy = dist.entropy()
            entropy = action_entropy.mean()
            entropy_bonus = cfg.entropy_coef * entropy
            if cfg.dual_gae:
                entropy_coef = torch.where(obs[:, BATTLE_COL].bool(), cfg.entropy_coef, cfg.macro_entropy_coef)
                entropy_bonus = (entropy_coef * action_entropy).mean()
            loss = policy_loss + cfg.value_coef * value_loss - entropy_bonus
            if paper:
                loss = loss + cfg.value_coef * 0.1 * hl_loss + 0.25 * outcome_loss + 0.05 * future_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1.0 - log_ratio).mean()
                clipfrac = ((ratio - 1.0).abs() > cfg.clip).float().mean()
                metrics = torch.stack((loss, policy_loss, value_loss, entropy, kl, clipfrac, grad_norm))
            sums += metrics.cpu().numpy() * len(idx)
            if paper:
                paper_sums += torch.stack((hl_loss, outcome_loss, future_loss)).detach().cpu().numpy() * len(idx)
            samples += len(idx)
        epoch_kl = (sums[4] - previous_kl) / (samples - previous_samples)
        if cfg.target_kl is not None and epoch_kl > 1.5 * cfg.target_kl:
            break
    names = ('total_loss', 'policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'grad_norm')
    stats = dict(zip(names, (sums / samples).tolist()))
    if paper:
        stats.update(zip(('hl_loss', 'fight_outcome_loss', 'future_readout_loss'), (paper_sums / samples).tolist()))
        stats.update(optimize_delayed_outcomes(model, optimizer, delayed, cfg, device))
    stats['epochs_done'] = epoch + 1
    var = float(returns.var())
    stats['explained_variance'] = 1.0 - float((returns - batch.values).var()) / var if var > 1e-8 else None
    return stats


def optimize_delayed_outcomes(model, optimizer, completed, cfg, device):
    from .paper_losses import combat_outcome_loss, outcome_minibatches

    loss_sum, samples = 0.0, 0
    for minibatch in outcome_minibatches(completed, cfg.minibatch):
        obs, mask, previews, practice, privileged, labels = (
            as_tensor(x, device) if x is not None else None for x in minibatch
        )
        prediction = model(obs, mask, previews, practice, privileged, training_heads=True)[3]
        loss = combat_outcome_loss(prediction, labels)
        # These rows came from older policies and only supply supervised labels.
        optimizer.zero_grad(set_to_none=True)
        (0.25 * loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        loss_sum += loss.detach().item() * len(labels)
        samples += len(labels)
    return {'delayed_outcome_samples': samples,
            'delayed_outcome_loss': loss_sum / samples if samples else None}


def summarize(episodes):
    if not episodes:
        return {'episodes': 0}
    n = len(episodes)
    floors = np.array([ep['floor'] for ep in episodes])
    # Act 1/2 boss wins can precede the act transition when a run is cut at a reward screen.
    boss_reached = np.zeros(3, dtype=int)
    cleared = np.zeros(3, dtype=int)
    heart_wins = 0
    final_clears = 0
    for ep in episodes:
        act = ep['act']
        bosses = [room for room in ep['path'] if room['room'] == 'BOSS' and room['fought']]
        for i in (1, 2, 3):
            reached = act > i or any(room['act'] == i for room in bosses)
            boss_reached[i - 1] += reached
        for i in (1, 2):
            cleared[i - 1] += act > i or any(room['act'] == i and room['hp_after'] > 0 for room in bosses)
        # The engine enters Act 4 or reports victory after all required Act 3 bosses (two on A20).
        act3_clear = act >= 4 or bool(ep['won'])
        heart_win = act == 4 and bool(ep['won'])
        cleared[2] += act3_clear
        heart_wins += heart_win
        final_clears += heart_win if ep['final_act'] else act3_clear

    stats = {
        'episodes': n,
        'win_rate': sum(bool(ep['won']) for ep in episodes) / n,
        'final_clear_rate': final_clears / n,
        'act4_reach_rate': sum(ep['act'] >= 4 for ep in episodes) / n,
        'heart_win_rate': heart_wins / n,
        'mean_floor': float(floors.mean()),
        'median_floor': float(np.median(floors)),
        'p90_floor': float(np.percentile(floors, 90)),
        'max_floor': int(floors.max()),
        'mean_return': sum(ep['return'] for ep in episodes) / n,
        'mean_length': sum(ep['length'] for ep in episodes) / n,
        'truncation_rate': sum(bool(ep['truncated']) for ep in episodes) / n,
    }
    for i, (reached, cleared_count) in enumerate(zip(boss_reached, cleared), start=1):
        stats[f'act{i}_boss_reach_rate'] = int(reached) / n
        stats[f'act{i}_clear_rate'] = int(cleared_count) / n
    act1_boss_reached = int(boss_reached[0])
    stats['act1_boss_win_rate'] = int(cleared[0]) / act1_boss_reached if act1_boss_reached else None
    return stats


def write_scalars(writer, group, stats, step):
    for key, value in stats.items():
        if value is not None:
            writer.add_scalar(f'{group}/{key}', value, step)


@torch.no_grad()
def evaluate(model, cfg, episodes, seed, device):
    """Evaluate fixed episodes by tracking the first run per slot, regardless of length."""
    model.eval()
    result = []
    gold_taken = gold_skipped = 0
    combat_damage = 0
    choice_offset, n_choices, choice_width = LAYOUT['choices']
    choice_end = choice_offset + n_choices * choice_width
    gold_kind = N.CHOICE_KINDS.index('GOLD')
    skip_kind = N.CHOICE_KINDS.index('SKIP')
    for start in range(0, episodes, cfg.num_envs):
        n = min(cfg.num_envs, episodes - start)
        env = make_env(cfg, n)
        obs, info = env.reset(seed=seed + start)
        outcomes = [None] * n
        active = np.ones(n, dtype=bool)
        pending = n
        while pending:
            mask = as_tensor(policy_action_mask(obs, info['mask']), device).bool()
            preview = as_tensor(env.action_previews(), device) if getattr(cfg, 'action_preview', False) else None
            logits, _ = model(as_tensor(obs, device), mask, preview)
            actions = logits.masked_fill(~mask, -torch.inf).argmax(dim=1).cpu().numpy()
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


def make_env(cfg, n, training=False):
    practice = {}
    if training and cfg.combat_practice:
        full_slots = min(n - 1, max(1, ceil(n * cfg.full_run_fraction)))
        practice['practice_slots'] = n - full_slots
        if cfg.practice_boss_fraction is not None:
            practice['practice_boss_fraction'] = cfg.practice_boss_fraction
            practice['practice_act_weights'] = cfg.practice_act_weights
        if cfg.practice_boss_damage_coef:
            practice['practice_boss_damage_coef'] = cfg.practice_boss_damage_coef
        if cfg.practice_hp_loss_coef is not None:
            practice['practice_hp_loss_coef'] = cfg.practice_hp_loss_coef
    return StsVecEnv(n=n, ascension=cfg.ascension, threads=min(n, cfg.env_threads),
                     max_steps=cfg.max_episode_steps, reward=RewardConfig(**cfg.reward),
                     final_act=cfg.final_act, record=True, copy=False, characters=cfg.character, **practice)


def model_from_config(cfg):
    return build_model(cfg.model, cfg.d_model, cfg.layers, cfg.heads, cfg.content_prior,
                       getattr(cfg, 'action_preview', False), getattr(cfg, 'practice_mode_embedding', False),
                       cfg.character)


def checkpoint(path, model, optimizer, cfg, step, update, rng, device, recent, episodes_total):
    pending = path.with_suffix('.tmp')
    weights = model.state_dict()
    practice_value = None
    if model.practice_critic is not None:
        practice_value = model.practice_critic.state_dict()
        weights = {key: value for key, value in weights.items() if not key.startswith('practice_critic.')}
    torch.save({
        'format': 2,
        'env_signature': env_signature(),
        'config': vars(cfg),
        'model': weights,
        'practice_value': practice_value,
        'optimizer': optimizer.state_dict(),
        'step': step,
        'update': update,
        'episodes_total': episodes_total,
        'recent': list(recent),
        'numpy_rng': rng.bit_generator.state,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }, pending)
    pending.replace(path)


def read_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['format'] not in (1, 2) or state['env_signature'] != env_signature():
        raise ValueError('Checkpoint format or native observation/action vocabulary differs')
    return state


def load_checkpoint(path, device):
    state = read_checkpoint(path)
    cfg = argparse.Namespace(**state['config'])
    model = model_from_config(cfg)
    model.load_state_dict(state['model'])
    return model.to(device), cfg, state['step']


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, help='New output directory')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--resume', help='Continue the same training stage from a checkpoint')
    source.add_argument('--init-from', help='Start a new training stage with checkpoint model weights')
    p.add_argument('--model', choices=('alphadefect', 'entity', 'mlp'), default='alphadefect')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--character', choices=('ironclad', 'silent', 'defect', 'watcher'), default='ironclad')
    p.add_argument('--ascension', type=int, choices=range(21), default=0, metavar='0..20')
    p.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=True)
    reward = p.add_mutually_exclusive_group()
    reward.add_argument('--reward', default='{}', help='JSON mapping of RewardConfig overrides')
    reward.add_argument('--progress-reward', action='store_true',
                        help='Shape progress, gold collection and combat HP loss while keeping victory milestones')
    p.add_argument('--num-envs', type=int, default=64)
    p.add_argument('--combat-practice', action=argparse.BooleanOptionalAction, default=False,
                   help='Use some training slots to practice single fights from real run snapshots')
    p.add_argument('--full-run-fraction', type=float, default=0.5,
                   help='Fraction of environment slots reserved for full runs with combat practice enabled')
    p.add_argument('--practice-mode-embedding', action=argparse.BooleanOptionalAction, default=False,
                   help='Condition the shared entity network on full-run versus combat-practice mode')
    p.add_argument('--practice-boss-fraction', type=float,
                   help='Probability of selecting the Boss pool when both Boss and non-Boss pools exist')
    p.add_argument('--practice-act-weights', type=float, nargs=4, default=[1.0] * 4,
                   metavar='WEIGHT', help='Relative snapshot sampling weights for Acts 1–4')
    p.add_argument('--practice-boss-damage-coef', type=float, default=0.0,
                   help='Partial credit for enemy HP removed in lost Boss practice fights')
    p.add_argument('--practice-hp-loss-coef', type=float,
                   help='Override the per-HP penalty in practice fights; 0 disables it')
    p.add_argument('--env-threads', type=int, default=4)
    p.add_argument('--torch-threads', type=int, default=2)
    p.add_argument('--rollout-steps', type=int, default=128)
    p.add_argument('--max-episode-steps', type=int, default=3000)
    p.add_argument('--total-steps', type=int, default=1_000_000, help='Cumulative target within the training stage')
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--content-prior', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--action-preview', action=argparse.BooleanOptionalAction, default=False,
                   help='Add public immediate-action previews to the entity policy')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--dual-gae', action=argparse.BooleanOptionalAction, default=False,
                   help='Assign combat and non-combat credit on separate timescales')
    p.add_argument('--macro-gae-lambda', type=float, default=0.95, help='GAE lambda per non-combat decision')
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--target-kl', type=float,
                   help='Stop PPO epochs after an epoch exceeds 1.5 times this approximate KL target')
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--entropy-coef', type=float, default=0.01)
    p.add_argument('--macro-entropy-coef', type=float, default=0.05, help='Non-combat entropy weight with --dual-gae')
    p.add_argument('--value-coef', type=float, default=0.5)
    p.add_argument('--max-grad-norm', type=float, default=0.5)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--eval-every', type=int, default=50, help='Updates between evaluations; 0 evaluates only at end')
    p.add_argument('--eval-episodes', type=int, default=32, help='0 disables evaluation')
    p.add_argument('--eval-seed', type=int, default=200001)
    cfg = p.parse_args(argv)
    if cfg.model == 'alphadefect':
        p.set_defaults(d_model=256, layers=6, action_preview=True)
        cfg = p.parse_args(argv)
    state = None
    if cfg.resume or cfg.init_from:
        path = cfg.resume or cfg.init_from
        try:
            state = read_checkpoint(path)
        except (OSError, ValueError) as exc:
            p.error(f'{path}: {exc}')
        new_defaults = ('action_preview', 'dual_gae', 'macro_gae_lambda', 'macro_entropy_coef', 'combat_practice',
                        'full_run_fraction', 'practice_mode_embedding', 'practice_boss_fraction',
                        'practice_act_weights', 'practice_boss_damage_coef', 'practice_hp_loss_coef', 'target_kl')
        saved = {**{key: p.get_default(key) for key in new_defaults}, **state['config']}
        local = {'out', 'resume', 'init_from'}
        if cfg.init_from:
            local.add('total_steps')
        inherited = (vars(cfg).keys() & saved.keys()) - local
        p.set_defaults(**{key: saved[key] for key in inherited})
        cfg = p.parse_args(argv)
        locked = {'model', 'd_model', 'layers', 'heads', 'content_prior'}
        if cfg.resume:
            overridable = local | {'device', 'total_steps', 'env_threads', 'torch_threads',
                                   'log_every', 'save_every', 'eval_every', 'eval_episodes', 'eval_seed'}
            locked = vars(cfg).keys() - overridable
            if cfg.total_steps <= state['step']:
                p.error(f'--total-steps must exceed checkpoint step {state["step"]} when resuming')
    else:
        locked = set()
    for name in ('num_envs', 'env_threads', 'torch_threads', 'rollout_steps', 'max_episode_steps',
                 'total_steps', 'd_model', 'layers', 'heads', 'epochs', 'minibatch', 'log_every', 'save_every'):
        if getattr(cfg, name) < 1:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if cfg.model != 'mlp' and cfg.d_model % cfg.heads:
        p.error('--d-model must be divisible by --heads')
    if cfg.action_preview and cfg.model == 'mlp':
        p.error('--action-preview requires an entity-based model')
    if cfg.combat_practice and cfg.num_envs < 2:
        p.error('--combat-practice requires at least two environments')
    if cfg.practice_mode_embedding and cfg.model == 'mlp':
        p.error('--practice-mode-embedding requires an entity-based model')
    if not 0 < cfg.full_run_fraction < 1:
        p.error('--full-run-fraction must be between 0 and 1')
    if cfg.practice_boss_fraction is not None and not 0 <= cfg.practice_boss_fraction <= 1:
        p.error('--practice-boss-fraction must be in [0, 1]')
    if not all(np.isfinite(w) and w >= 0 for w in cfg.practice_act_weights) or not any(cfg.practice_act_weights):
        p.error('--practice-act-weights requires four finite nonnegative weights, at least one positive')
    if cfg.practice_act_weights != [1.0] * 4 and cfg.practice_boss_fraction is None:
        p.error('--practice-act-weights requires --practice-boss-fraction')
    if not 0 <= cfg.practice_boss_damage_coef <= 1:
        p.error('--practice-boss-damage-coef must be in [0, 1]')
    if cfg.practice_hp_loss_coef is not None and (not np.isfinite(cfg.practice_hp_loss_coef) or cfg.practice_hp_loss_coef < 0):
        p.error('--practice-hp-loss-coef must be finite and nonnegative')
    if cfg.target_kl is not None and (not np.isfinite(cfg.target_kl) or cfg.target_kl <= 0):
        p.error('--target-kl must be finite and positive')
    if not (all(0 <= x <= 1 for x in (cfg.gamma, cfg.gae_lambda, cfg.macro_gae_lambda)) and 0 < cfg.clip < 1):
        p.error('gamma and both GAE lambdas must be in [0, 1], and clip in (0, 1)')
    for name, minimum, inclusive in (('lr', 0, False), ('max_grad_norm', 0, False),
                                     ('entropy_coef', 0, True), ('macro_entropy_coef', 0, True),
                                     ('value_coef', 0, True)):
        value = getattr(cfg, name)
        if not np.isfinite(value) or value < minimum or (not inclusive and value == minimum):
            p.error(f'Invalid --{name.replace("_", "-")}')
    if min(cfg.eval_episodes, cfg.eval_every) < 0 or (cfg.eval_episodes and cfg.seed == cfg.eval_seed):
        p.error('evaluation settings must be nonnegative and use a distinct seed')
    try:
        overrides = json.loads(cfg.reward) if isinstance(cfg.reward, str) else cfg.reward
        if not isinstance(overrides, dict) or any(type(v) not in (int, float) or not np.isfinite(v) for v in overrides.values()):
            raise ValueError('expected an object with finite numeric values')
        cfg.reward = RewardConfig(**overrides).to_dict()
        if cfg.progress_reward:
            cfg.reward = RewardConfig(win=cfg.reward['win'], heart=cfg.reward['heart'], floor=0.0,
                                      gold_earned=0.0001, progress_score=0.002, combat_hp_loss=0.002).to_dict()
    except (TypeError, ValueError) as exc:
        p.error(f'--reward: {exc}')
    del cfg.progress_reward
    if state is not None:
        if 'reward' in locked and 'reward' in saved:
            saved['reward'] = RewardConfig(**saved['reward']).to_dict()
        changed = sorted(key for key in locked if key in saved and getattr(cfg, key) != saved[key])
        if changed:
            flags = ', '.join('--' + key.replace('_', '-') for key in changed)
            hint = '; use --init-from for a new training stage' if cfg.resume else ''
            p.error(f'{flags} must match the checkpoint{hint}')
    return cfg, state


def resolve_device(name):
    auto = name == 'auto'
    if auto:
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in this PyTorch installation')
        try:
            # A visible GPU can still lack compatible kernels in the installed wheel.
            torch.ones(1, device=device).sum().item()
        except RuntimeError as exc:
            if not auto:
                raise RuntimeError(f'PyTorch could not execute on {device}: {exc}') from exc
            print(f'PyTorch could not execute on {device}; using CPU: {str(exc).splitlines()[0]}', file=sys.stderr)
            device = torch.device('cpu')
    return device


def main(argv=None):
    cfg, state = parse_args(argv)
    from torch.utils.tensorboard import SummaryWriter

    device = resolve_device(cfg.device)
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = model_from_config(cfg).to(device)
    if state is not None:
        weights = state['model'].copy()
        if cfg.init_from:
            for flag, module in (('action_preview', 'preview_projection'),
                                 ('practice_mode_embedding', 'mode_embedding')):
                if getattr(cfg, flag) != state['config'].get(flag, False):
                    key = f'{module}.weight'
                    if getattr(cfg, flag):
                        weights[key] = getattr(model, module).weight.detach()
                    else:
                        weights.pop(key)
        model.load_state_dict(weights)
    if cfg.combat_practice and cfg.model != 'alphadefect':
        model.practice_critic = deepcopy(model.combat_value if cfg.model == 'entity' else model.critic)
        if state is not None and state.get('practice_value') is not None:
            model.practice_critic.load_state_dict(state['practice_value'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    recent = deque(maxlen=100)
    step = 0
    update = 0
    episodes_total = 0
    env_seed = cfg.seed
    if cfg.resume:
        step = state['step']
        # A new seed stream prevents restarting at the original run's first maps.
        env_seed = run_seed(cfg.seed, step)
        if state['format'] == 1:
            update = step // (cfg.num_envs * cfg.rollout_steps)
            torch.manual_seed(env_seed)
            rng = np.random.default_rng(env_seed)
            print('Legacy checkpoint: restarting optimizer, RNG streams and episode statistics.',
                  file=sys.stderr, flush=True)
        else:
            optimizer.load_state_dict(state['optimizer'])
            update = state['update']
            episodes_total = state['episodes_total']
            recent.extend(state['recent'])
            rng.bit_generator.state = state['numpy_rng']
            torch.set_rng_state(state['torch_rng'])
            if device.type == 'cuda' and state['cuda_rng'] is not None:
                torch.cuda.set_rng_state(state['cuda_rng'], device)
        print(f'Resuming from step {step}, update {update} with fresh game episodes.', flush=True)
    del state
    env = make_env(cfg, cfg.num_envs, training=True)
    if cfg.model == 'alphadefect':
        env.native.enable_critic_training()
    obs, info = env.reset(seed=env_seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(cfg), indent=2), encoding='utf-8')
    mask = info['mask']
    batch = Rollout(cfg.rollout_steps, cfg.num_envs, cfg.action_preview, cfg.combat_practice,
                    paper=cfg.model == 'alphadefect')
    practice_recent = deque(maxlen=100)
    practice_boss_results = [deque(maxlen=100) for _ in range(4)]
    print(f'{cfg.model} on {device}, {sum(p.numel() for p in model.parameters()):,} parameters', flush=True)
    tb = out / 'tensorboard'
    with (out / 'metrics.jsonl').open('w', encoding='utf-8') as log, SummaryWriter(str(tb), flush_secs=10) as writer:
        while step < cfg.total_steps:
            start = perf_counter()
            obs, mask, last, episodes = batch.collect(env, model, obs, mask, device)
            sampled = perf_counter()
            stats = optimize(model, optimizer, batch, last, cfg, device, rng)
            update += 1
            step += batch.actions.size
            for ep in episodes:
                if ep.get('practice'):
                    practice_recent.append(ep)
                    if ep['room'] == 'BOSS' and not ep['truncated']:
                        practice_boss_results[ep['act'] - 1].append(ep['won'])
                    continue
                episodes_total += 1
                summary = {key: ep[key] for key in ('act', 'floor', 'won', 'final_act', 'truncated', 'return', 'length')}
                summary['path'] = [room for room in ep['path'] if room['room'] == 'BOSS']
                recent.append(summary)
            final = step >= cfg.total_steps
            elapsed = perf_counter() - start
            speed = {'steps_per_second': batch.actions.size / elapsed,
                     'rollout_steps_per_second': batch.actions.size / (sampled - start)}
            stats['learning_rate'] = optimizer.param_groups[0]['lr']
            train_stats = summarize(recent)
            train_stats['episodes_total'] = episodes_total
            row = {'step': step, 'update': update, **speed, 'train': train_stats, **stats}
            if cfg.combat_practice:
                n = len(practice_recent)
                completed = sum(not e['truncated'] for e in practice_recent)
                row['practice'] = {
                    'pool_size': env.native.practice_pool_size,
                    'step_share': float(batch.practice.mean()),
                    'episodes': n,
                    'win_rate': sum(e['won'] for e in practice_recent) / completed if completed else None,
                    'mean_hp_lost': sum(e['hp_lost'] for e in practice_recent) / n if n else None,
                    'boss_share': sum(e['room'] == 'BOSS' for e in practice_recent) / n if n else None,
                    'elite_share': sum(e['room'] == 'ELITE' for e in practice_recent) / n if n else None,
                }
                for act, results in enumerate(practice_boss_results, start=1):
                    row['practice'][f'act{act}_boss_win_rate'] = sum(results) / len(results) if results else None
                    row['practice'][f'act{act}_boss_episodes'] = len(results)
            if final or update % cfg.save_every == 0:
                checkpoint(out / 'latest.pt', model, optimizer, cfg, step, update,
                           rng, device, recent, episodes_total)
            if cfg.eval_episodes and (final or (cfg.eval_every and update % cfg.eval_every == 0)):
                row['eval'] = evaluate(model, cfg, cfg.eval_episodes, cfg.eval_seed, device)
            line = json.dumps(row, allow_nan=False)
            log.write(line + '\n')
            log.flush()
            write_scalars(writer, 'ppo', stats, step)
            write_scalars(writer, 'speed', speed, step)
            write_scalars(writer, 'train', train_stats, step)
            if cfg.combat_practice:
                write_scalars(writer, 'practice', row['practice'], step)
            if 'eval' in row:
                write_scalars(writer, 'eval', row['eval'], step)
            if update == 1 or final or update % cfg.log_every == 0 or 'eval' in row:
                print(line, flush=True)


if __name__ == '__main__':
    main()
