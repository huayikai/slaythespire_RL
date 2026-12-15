"""Offline Apotheosis-style KL + Regret Macro Distiller for KaiwuPolicy.

Distills K-world determinized Macro Rollout Search datasets (from macro_search.py) into
a KaiwuPolicy macro network with:
  1) Paired-SE noise shrinkage (empirical Bayes LCB regret) to eliminate Winner's Curse
  2) Prior-KL trust region to the initial policy over the full legal action mask
  3) True dual-model mode (--combat-checkpoint freezes combat 100%, macro trains freely)
  4) Validation Epoch-0 baseline + EMA best-epoch early stopping
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from sts_rl import StsVecEnv, RewardConfig, native as N
from sts1_ppo.model import ACTION_PREVIEW_W, BATTLE_COL, env_signature, policy_action_mask
from sts1_ppo.muon import Muon, select
from sts1_ppo.train import ModelEMA, load_checkpoint, read_checkpoint, resolve_device

from .macro_search import summarize_search_runs
from .model import KaiwuPolicy, load_kaiwu_weights


def _load_datasets(paths: list[str]) -> dict[str, torch.Tensor]:
    parts = [torch.load(p, map_location='cpu', weights_only=False) for p in paths]
    keys = ('macro_obs', 'macro_mask', 'macro_eval_mask', 'macro_q', 'macro_dup', 'macro_screen',
            'anchor_obs', 'anchor_mask', 'anchor_prev', 'anchor_logits', 'anchor_val')
    merged = {}
    for k in keys:
        tensors = [pt[k] for pt in parts if k in pt and pt[k].numel() > 0]
        if tensors:
            merged[k] = torch.cat(tensors, dim=0)
        else:
            merged[k] = parts[0][k]

    if all('macro_q_se' in pt and pt['macro_q_se'].numel() > 0 for pt in parts):
        merged['macro_q_se'] = torch.cat([pt['macro_q_se'] for pt in parts], dim=0)
        merged['has_q_se'] = bool((merged['macro_q_se'] > 0).any().item())
    else:
        merged['macro_q_se'] = torch.zeros_like(merged['macro_q'])
        merged['has_q_se'] = False
    return merged


@torch.no_grad()
def _precompute_ref_logits(
    model: torch.nn.Module,
    obs: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 1024,
) -> torch.Tensor:
    model.eval()
    n = len(obs)
    out = torch.empty((n, N.N_ACTIONS), dtype=torch.float32)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        o_b = obs[s:e].to(device)
        m_b = mask[s:e].to(device)
        p_b = torch.zeros((e - s, N.N_ACTIONS, ACTION_PREVIEW_W), dtype=torch.float32, device=device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = model(o_b, m_b, p_b)
        out[s:e] = logits.float().cpu()
    return out


@torch.no_grad()
def evaluate_full_diag(
    macro_model: torch.nn.Module,
    device: torch.device,
    episodes: int,
    seed: int,
    ascension: int,
    final_act: bool,
    character: str,
    bf16: bool,
    ema=None,
    combat_model: torch.nn.Module | None = None,
) -> dict:
    eval_macro = macro_model
    if ema is not None:
        eval_macro = deepcopy(macro_model)
        ema.copy_to(eval_macro)
    eval_macro.eval()
    eval_combat = combat_model if combat_model is not None else eval_macro
    eval_combat.eval()
    dual = eval_combat is not eval_macro

    use_bf16 = bool(bf16) and device.type == 'cuda'
    batch_n = min(episodes, 128)
    all_eps = []
    for start in range(0, episodes, batch_n):
        n = min(batch_n, episodes - start)
        env = StsVecEnv(
            n=n, ascension=ascension, threads=min(n, 8), max_steps=5000,
            reward=RewardConfig.alphadefect(), final_act=final_act, record=True, copy=False,
            characters=character, loop_cut=True, stall_turns=20,
        )
        obs, info = env.reset(seed=seed + start)
        outcomes = [None] * n
        pending = n
        while pending:
            mask = torch.as_tensor(policy_action_mask(obs, info['mask']), device=device).bool()
            prev = torch.as_tensor(env.action_previews(), device=device)
            obs_t = torch.as_tensor(obs, device=device)
            acts = np.empty(n, dtype=np.int64)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                if not dual:
                    logits, _ = eval_macro(obs_t, mask, prev)
                    acts[:] = logits.float().masked_fill(~mask, -torch.inf).argmax(dim=1).cpu().numpy()
                else:
                    in_b = obs[:, BATTLE_COL] != 0
                    if in_b.any():
                        idx = np.flatnonzero(in_b)
                        l_b, _ = eval_combat(obs_t[idx], mask[idx], prev[idx])
                        acts[idx] = l_b.float().masked_fill(~mask[idx], -torch.inf).argmax(dim=1).cpu().numpy()
                    if (~in_b).any():
                        idx = np.flatnonzero(~in_b)
                        l_m, _ = eval_macro(obs_t[idx], mask[idx], prev[idx])
                        acts[idx] = l_m.float().masked_fill(~mask[idx], -torch.inf).argmax(dim=1).cpu().numpy()
            obs, _, _, _, info = env.step(acts)
            for ep in info['episodes']:
                s = ep['slot']
                if outcomes[s] is None:
                    outcomes[s] = ep
                    pending -= 1
        all_eps.extend(outcomes)

    title = "Distilled Dual-Model Eval" if dual else "Distilled Single-Model Eval"
    summarize_search_runs(all_eps, title=title)
    floors = [e['floor'] for e in all_eps]
    a1 = a2r = a2c = a3r = a3c = 0
    for ep in all_eps:
        bosses = [r for r in ep.get('path', []) if r['room'] == 'BOSS' and r.get('fought')]
        if ep['act'] > 1 or any(r['act'] == 1 and r.get('hp_after', 0) > 0 for r in bosses):
            a1 += 1
        if ep['act'] > 2 or any(r['act'] == 2 for r in bosses):
            a2r += 1
        if ep['act'] > 2 or any(r['act'] == 2 and r.get('hp_after', 0) > 0 for r in bosses):
            a2c += 1
        if ep['act'] > 3 or any(r['act'] == 3 for r in bosses):
            a3r += 1
        if ep['won']:
            a3c += 1
    return {
        'episodes': episodes,
        'dual_model': dual,
        'mean_floor': float(np.mean(floors)),
        'act1_clear_rate': a1 / episodes,
        'act2_boss_reach_rate': a2r / episodes,
        'act2_clear_rate': a2c / episodes,
        'act2_boss_win_rate': a2c / max(a2r, 1),
        'act3_boss_reach_rate': a3r / episodes,
        'win_rate': a3c / episodes,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Base Kaiwu checkpoint to initialize the distilled macro model')
    p.add_argument('--combat-checkpoint', default=None,
                   help='Optional frozen combat checkpoint for true dual-model distillation & eval')
    p.add_argument('--data', required=True, nargs='+', help='One or more .pt datasets from macro_search.py')
    p.add_argument('--out', required=True, help='Output directory for distilled latest.pt and metrics')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--muon-lr', type=float, default=1.5e-4)
    p.add_argument('--optimizer', choices=('adam', 'muon'), default='adam')
    p.add_argument('--tau', type=float, default=0.45, help='Target softmax temperature over shrunk Q(a) - Q*')
    p.add_argument('--regret-beta', type=float, default=1.0, help='Apotheosis regret penalty weight')
    p.add_argument('--se-shrink', type=float, default=0.75,
                   help='Empirical Bayes paired-SE shrinkage: shrunk_regret = max(0, gap - se_shrink * SE)')
    p.add_argument('--min-z', type=float, default=1.0,
                   help='Minimum paired z-score (gap/SE) for a decision to receive non-zero search weight')
    p.add_argument('--min-spread', type=float, default=0.05,
                   help='Fallback Q*-Q_min threshold when dataset has no paired SE (K=1)')
    p.add_argument('--prior-kl-coef', type=float, default=0.25,
                   help='Trust-region KL(pi || pi_ref) weight over full legal mask to prevent overfitting')
    p.add_argument('--value-coef', type=float, default=0.25)
    p.add_argument('--anchor-coef', type=float, default=None,
                   help='Combat anchor KL weight (default: 0.0 when --combat-checkpoint is set, else 2.0)')
    p.add_argument('--freeze-encoder', action=argparse.BooleanOptionalAction, default=False,
                   help='Freeze Transformer encoder & combat heads; train macro heads only')
    p.add_argument('--early-stop', action=argparse.BooleanOptionalAction, default=True,
                   help='Restore the checkpoint with lowest validation policy loss before saving & eval')
    p.add_argument('--ema-decay', type=float, default=0.985)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--eval-episodes', type=int, default=256)
    p.add_argument('--eval-seed', type=int, default=200001)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.anchor_coef is None:
        args.anchor_coef = 0.0 if args.combat_checkpoint else 2.0

    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = bool(args.bf16) and device.type == 'cuda'
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    saved = read_checkpoint(args.checkpoint)
    cfg = SimpleNamespace(**saved['config'])
    has_practice = saved.get('practice_value') is not None
    paper_heads = bool(getattr(cfg, 'paper_heads', False))
    model = KaiwuPolicy(
        d=cfg.d_model, layers=cfg.layers, heads=cfg.heads,
        action_preview=getattr(cfg, 'action_preview', True),
        practice=has_practice,
        score_heads=getattr(cfg, 'score_heads', 8),
        paper_heads=paper_heads,
        future_head=bool(getattr(cfg, 'future_head', False)) if paper_heads else False,
        hl_detach=bool(getattr(cfg, 'hl_detach', False)),
        action_cross_attn=bool(getattr(cfg, 'action_cross_attn', False)),
        deck_pma=bool(getattr(cfg, 'deck_pma', False)),
        pma_seeds=int(getattr(cfg, 'pma_seeds', 4)),
        relic_tokens=bool(getattr(cfg, 'relic_tokens', False)),
        pma_multi_token=bool(getattr(cfg, 'pma_multi_token', False)),
    ).to(device)
    load_kaiwu_weights(model, saved, practice_slots=has_practice, allow_upgrade=False, use_ema=True)

    combat_model = None
    if args.combat_checkpoint:
        combat_model, _, c_step = load_checkpoint(args.combat_checkpoint, device, use_ema=True)
        combat_model.eval()
        print(f"Dual-model mode: frozen combat={args.combat_checkpoint} (step={c_step}), anchor_coef={args.anchor_coef}", flush=True)

    if args.freeze_encoder:
        macro_prefixes = ('macro_actor.', 'macro_film.', 'macro_gate.', 'macro_value.', 'macro_hl.',
                          'candidate.', 'xattn_', 'choice_', 'map_', 'pma_', 'relic_token_')
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(macro_prefixes)

    trainable = [p for p in model.parameters() if p.requires_grad]
    muon = None
    if args.optimizer == 'muon':
        items = [(n, p, k) for n, p, k in select(model) if p.requires_grad]
        muon_ids = {id(p) for _, p, _ in items}
        adam_params = [p for p in trainable if id(p) not in muon_ids]
        muon = Muon(items, lr=args.muon_lr) if items else None
    else:
        adam_params = trainable
    adam_kwargs = {'lr': args.lr, 'eps': 1e-5, 'weight_decay': 1e-4}
    if device.type == 'cuda':
        adam_kwargs['fused'] = True
    optimizer = torch.optim.AdamW(adam_params, **adam_kwargs) if adam_params else None
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    data = _load_datasets(args.data)
    m_obs = data['macro_obs']
    m_mask = data['macro_mask']
    m_eval = data['macro_eval_mask']
    m_q = data['macro_q']
    m_q_se = data['macro_q_se']
    has_q_se = bool(data['has_q_se'])
    m_dup = data['macro_dup']
    n_macro = len(m_obs)
    n_anchor = len(data['anchor_obs'])
    has_anchors = n_anchor > 0 and args.anchor_coef > 0.0

    # Precompute frozen initial macro policy logits for trust-region KL regularization
    m_ref_logits = _precompute_ref_logits(model, m_obs, m_mask, device, use_bf16)

    # Train / validation split (90% / 10%, capped at 2048 val samples)
    perm_all = rng.permutation(n_macro)
    n_val = max(1, min(2048, n_macro // 10)) if n_macro >= 40 else 0
    val_idx = perm_all[:n_val]
    train_idx = perm_all[n_val:] if n_val else perm_all

    # Compute dataset signal statistics
    q_best_all = m_q.masked_fill(~m_eval, -torch.inf).amax(dim=1)
    q_min_all = m_q.masked_fill(~m_eval, torch.inf).amin(dim=1)
    spread_all = (q_best_all - q_min_all).clamp_min(0.0)
    if has_q_se:
        raw_r_all = (q_best_all[:, None] - m_q).clamp_min(0.0)
        z_all = (raw_r_all / m_q_se.clamp_min(1e-3)).masked_fill(~m_eval, 0.0).amax(dim=1)
        sig_frac = (z_all >= args.min_z).float().mean().item()
        sig_desc = f"paired_SE=True, z>={args.min_z}: {sig_frac:.1%}, mean_max_z={z_all.mean():.2f}"
    else:
        sig_frac = (spread_all > args.min_spread).float().mean().item()
        sig_desc = f"paired_SE=False, spread>{args.min_spread}: {sig_frac:.1%}"

    print(
        f"Loaded {n_macro} macro labels (train={len(train_idx)}, val={len(val_idx)}, "
        f"{sig_desc}, mean_spread={spread_all.mean():.3f}) + {n_anchor} anchors | "
        f"trainable={sum(p.numel() for p in trainable):,}",
        flush=True,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'distill_config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    zero_prev_cache: dict[int, torch.Tensor] = {}

    def _zero_prev(bs: int) -> torch.Tensor:
        t = zero_prev_cache.get(bs)
        if t is None:
            t = torch.zeros((bs, N.N_ACTIONS, ACTION_PREVIEW_W), dtype=torch.float32, device=device)
            zero_prev_cache[bs] = t
        return t

    def _macro_loss_batch(eval_net: torch.nn.Module, idx_np: np.ndarray):
        obs = m_obs[idx_np].to(device)
        mask = m_mask[idx_np].to(device)
        ev_mask = m_eval[idx_np].to(device)
        q = m_q[idx_np].to(device)
        q_se = m_q_se[idx_np].to(device)
        dup = m_dup[idx_np].to(device)
        ref_l = m_ref_logits[idx_np].to(device)
        prev = _zero_prev(len(idx_np))

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            logits, val = eval_net(obs, mask, prev)
        logits_f = logits.float()
        val_f = val.float()

        q_best = q.masked_fill(~ev_mask, -torch.inf).amax(dim=1)
        q_min = q.masked_fill(~ev_mask, torch.inf).amin(dim=1)
        spread = (q_best - q_min).clamp_min(0.0)
        raw_regret = (q_best[:, None] - q).clamp_min(0.0).masked_fill(~ev_mask, 0.0)

        if has_q_se:
            shrunk_regret = (raw_regret - args.se_shrink * q_se).clamp_min(0.0).masked_fill(~ev_mask, 0.0)
            z_scores = (raw_regret / q_se.clamp_min(1e-3)).masked_fill(~ev_mask, 0.0)
            max_z = z_scores.amax(dim=1)
            # Smooth confidence ramp: zero search weight below min_z (keeps prior instead of uniform!)
            weight = ((max_z - args.min_z) / 1.0).clamp(0.0, 1.0)
            sig = max_z >= args.min_z
        else:
            shrunk_regret = raw_regret
            weight = (spread > args.min_spread).float()
            sig = spread > args.min_spread

        # Target policy over evaluated actions using noise-shrunk regret
        log_w = (-shrunk_regret / max(args.tau, 1e-4)) - dup.float().clamp_min(1.0).log()
        log_w = log_w.masked_fill(~ev_mask, -torch.inf)
        target_p = F.softmax(log_w, dim=1)

        # Student policy over evaluated actions (for search KL + regret)
        ev_logits = logits_f.masked_fill(~ev_mask, -torch.inf)
        log_pi_ev = F.log_softmax(ev_logits, dim=1)
        pi_ev = log_pi_ev.exp()

        kl = (target_p * (target_p.clamp_min(1e-8).log() - log_pi_ev.masked_fill(~ev_mask, 0.0))).sum(dim=1)
        reg_loss = (pi_ev * shrunk_regret).sum(dim=1)

        # Prior-KL trust region over FULL legal mask: KL(pi_student || pi_ref)
        full_s = logits_f.masked_fill(~mask, -torch.inf)
        full_r = ref_l.masked_fill(~mask, -torch.inf)
        log_pi_full = F.log_softmax(full_s, dim=1)
        pi_full = log_pi_full.exp()
        log_ref_full = F.log_softmax(full_r, dim=1)
        prior_kl = (pi_full * (log_pi_full.masked_fill(~mask, 0.0) - log_ref_full.masked_fill(~mask, 0.0))).sum(dim=1).clamp_min(0.0)

        w_sum = weight.sum()
        if float(w_sum.item()) > 1e-6:
            search_loss = ((kl + args.regret_beta * reg_loss) * weight).sum() / w_sum
            kl_mean = ((kl * weight).sum() / w_sum).item()
            reg_mean = ((reg_loss * weight).sum() / w_sum).item()
        else:
            search_loss = torch.zeros((), device=device)
            kl_mean = 0.0
            reg_mean = 0.0

        prior_kl_mean = prior_kl.mean()
        pol_loss = search_loss + args.prior_kl_coef * prior_kl_mean
        val_loss = F.smooth_l1_loss(val_f, q_best, beta=0.5)

        with torch.no_grad():
            chosen = ev_logits.argmax(dim=1)
            chosen_raw = raw_regret.gather(1, chosen[:, None]).squeeze(1)
            chosen_shrunk = shrunk_regret.gather(1, chosen[:, None]).squeeze(1)
            top1_opt = (chosen_shrunk <= 1e-3).float()
            top1_sig = top1_opt[sig].mean().item() if sig.any() else float('nan')
            mean_raw = chosen_raw[sig].mean().item() if sig.any() else 0.0
            mean_shrunk = chosen_shrunk[sig].mean().item() if sig.any() else 0.0
        return (
            pol_loss, val_loss, kl_mean, reg_mean,
            prior_kl_mean.item(), top1_sig, mean_raw, mean_shrunk,
        )

    @torch.no_grad()
    def _eval_validation(eval_net: torch.nn.Module) -> dict:
        if len(val_idx) == 0:
            return {}
        eval_net.eval()
        pol_l, v_val, v_kl, v_reg, v_pkl, v_top1, v_raw, v_shrunk = _macro_loss_batch(eval_net, val_idx)
        return {
            'val_search_loss': float(v_kl + args.regret_beta * v_reg),
            'val_pol_loss': float(pol_l.item()),
            'val_kl': float(v_kl),
            'val_regret': float(v_reg),
            'val_prior_kl': float(v_pkl),
            'val_val_loss': float(v_val.item()),
            'val_top1_opt': float(v_top1) if not np.isnan(v_top1) else None,
            'val_chosen_raw_regret': float(v_raw),
            'val_chosen_shrunk_regret': float(v_shrunk),
        }

    eval_copy = deepcopy(model) if ema is not None else None
    best_val_loss = float('inf')
    best_epoch = 0
    best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ema_state = deepcopy(ema.state_dict()) if ema is not None else None

    metrics_path = out_dir / 'distill_metrics.jsonl'
    with metrics_path.open('w', encoding='utf-8') as log_f:
        # Epoch 0 baseline before any update
        if len(val_idx) > 0:
            row0 = {'epoch': 0, **_eval_validation(model)}
            best_val_loss = row0['val_search_loss']
            line0 = json.dumps(row0)
            log_f.write(line0 + '\n')
            log_f.flush()
            print(line0, flush=True)

        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(train_idx)
            ep_stats = {'kl': [], 'reg': [], 'pkl': [], 'val': [], 'top1': [], 'c_kl': [], 'c_top1': []}
            for s in range(0, len(order), args.batch_size):
                b_idx = order[s:s + args.batch_size]
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                if muon is not None:
                    for p in muon.params:
                        p.grad = None

                pol_loss, val_loss, kl_v, reg_v, pkl_v, top1_v, _, _ = _macro_loss_batch(model, b_idx)
                loss = pol_loss + args.value_coef * val_loss

                if has_anchors:
                    a_idx = rng.integers(0, n_anchor, size=min(len(b_idx), n_anchor))
                    a_obs = data['anchor_obs'][a_idx].to(device)
                    a_mask = data['anchor_mask'][a_idx].to(device)
                    a_prev = data['anchor_prev'][a_idx].to(device)
                    t_logits = data['anchor_logits'][a_idx].to(device)
                    t_val = data['anchor_val'][a_idx].to(device)
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                        s_logits, s_val = model(a_obs, a_mask, a_prev)
                    t_masked = t_logits.float().masked_fill(~a_mask, -torch.inf)
                    s_masked = s_logits.float().masked_fill(~a_mask, -torch.inf)
                    t_p = F.softmax(t_masked, dim=1)
                    s_lp = F.log_softmax(s_masked, dim=1)
                    a_kl = (t_p * (t_p.clamp_min(1e-8).log() - s_lp.masked_fill(~a_mask, 0.0))).sum(dim=1).mean()
                    a_vloss = F.mse_loss(s_val.float(), t_val.float())
                    loss = loss + args.anchor_coef * (a_kl + 0.25 * a_vloss)
                    ep_stats['c_kl'].append(a_kl.item())
                    ep_stats['c_top1'].append((s_masked.argmax(1) == t_masked.argmax(1)).float().mean().item())

                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                if torch.isfinite(gn):
                    if muon is not None:
                        muon.step(torch.ones((), device=device))
                        for p in muon.params:
                            p.grad = None
                    if optimizer is not None:
                        optimizer.step()
                    if ema is not None:
                        ema.update(model)

                ep_stats['kl'].append(kl_v)
                ep_stats['reg'].append(reg_v)
                ep_stats['pkl'].append(pkl_v)
                ep_stats['val'].append(val_loss.item())
                if not np.isnan(top1_v):
                    ep_stats['top1'].append(top1_v)

            row = {
                'epoch': epoch,
                'train_kl': float(np.mean(ep_stats['kl'])),
                'train_regret': float(np.mean(ep_stats['reg'])),
                'train_prior_kl': float(np.mean(ep_stats['pkl'])),
                'train_val_loss': float(np.mean(ep_stats['val'])),
                'train_top1_opt': float(np.mean(ep_stats['top1'])) if ep_stats['top1'] else None,
                'combat_anchor_kl': float(np.mean(ep_stats['c_kl'])) if ep_stats['c_kl'] else None,
                'combat_top1_agree': float(np.mean(ep_stats['c_top1'])) if ep_stats['c_top1'] else None,
            }
            if len(val_idx) > 0:
                if ema is not None:
                    ema.copy_to(eval_copy)
                    v_metrics = _eval_validation(eval_copy)
                else:
                    v_metrics = _eval_validation(model)
                row.update(v_metrics)
                if v_metrics['val_search_loss'] < best_val_loss:
                    best_val_loss = v_metrics['val_search_loss']
                    best_epoch = epoch
                    best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_ema_state = deepcopy(ema.state_dict()) if ema is not None else None
                    row['best'] = True
            line = json.dumps(row)
            log_f.write(line + '\n')
            log_f.flush()
            print(line, flush=True)

    if args.early_stop and len(val_idx) > 0:
        print(f"\nRestoring best validation epoch={best_epoch} (val_search_loss={best_val_loss:.4f})", flush=True)
        model.load_state_dict(best_model_state)
        if ema is not None and best_ema_state is not None:
            ema.load_state_dict(best_ema_state, device)

    # Save standard format=2 Kaiwu checkpoint compatible with evaluate.py, macro_search.py, and train.py --init-from
    weights = model.state_dict()
    practice_value = None
    if model.practice_critic is not None:
        practice_value = model.practice_critic.state_dict()
        weights = {k: v for k, v in weights.items() if not k.startswith('practice_critic.')}
    ckpt_payload = {
        'format': 2,
        'env_signature': env_signature(),
        'config': dict(saved['config']),
        'model': weights,
        'practice_value': practice_value,
        'optimizer': None,
        'muon': None,
        'fh_opt': None,
        'ema': ema.state_dict() if ema is not None else None,
        'step': int(saved.get('step', 0)),
        'update': int(saved.get('update', 0)),
        'episodes_total': int(saved.get('episodes_total', 0)),
        'recent': list(saved.get('recent', [])),
        'numpy_rng': rng.bit_generator.state,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
        'distilled_from': str(args.checkpoint),
        'combat_checkpoint': str(args.combat_checkpoint) if args.combat_checkpoint else None,
        'distill_datasets': [str(p) for p in args.data],
        'best_epoch': best_epoch,
    }
    ckpt_path = out_dir / 'latest.pt'
    torch.save(ckpt_payload, ckpt_path)
    (out_dir / 'config.json').write_text(json.dumps(saved['config'], indent=2), encoding='utf-8')
    print(f"Saved distilled checkpoint to {ckpt_path}", flush=True)

    if args.eval_episodes > 0:
        print(f"\nRunning {args.eval_episodes}-episode greedy A{cfg.ascension} eval on distilled checkpoint...", flush=True)
        ev = evaluate_full_diag(
            model, device, args.eval_episodes, args.eval_seed,
            ascension=int(cfg.ascension), final_act=bool(getattr(cfg, 'final_act', False)),
            character=str(getattr(cfg, 'character', 'ironclad')), bf16=args.bf16,
            ema=ema, combat_model=combat_model,
        )
        print("Distilled Eval Summary:", json.dumps(ev, indent=2), flush=True)


if __name__ == '__main__':
    main()
