"""Offline Apotheosis-style KL + Regret Macro Distiller for KaiwuPolicy.

Distills ground-truth Macro Rollout Search datasets (from macro_search.py) into
KaiwuPolicy's macro policy & value heads while preserving combat strength via
combat KL/value anchor regularization.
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
from sts1_ppo.model import ACTION_PREVIEW_W, env_signature, policy_action_mask
from sts1_ppo.muon import Muon, select
from sts1_ppo.train import ModelEMA, read_checkpoint, resolve_device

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
    return merged


@torch.no_grad()
def evaluate_full_diag(model: torch.nn.Module, device: torch.device, episodes: int, seed: int,
                       ascension: int, final_act: bool, character: str, bf16: bool, ema=None) -> dict:
    eval_model = model
    if ema is not None:
        eval_model = deepcopy(model)
        ema.copy_to(eval_model)
    eval_model.eval()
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
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = eval_model(torch.as_tensor(obs, device=device), mask, prev)
            acts = logits.float().masked_fill(~mask, -torch.inf).argmax(dim=1).cpu().numpy()
            obs, _, _, _, info = env.step(acts)
            for ep in info['episodes']:
                s = ep['slot']
                if outcomes[s] is None:
                    outcomes[s] = ep
                    pending -= 1
        all_eps.extend(outcomes)

    summarize_search_runs(all_eps)
    floors = [e['floor'] for e in all_eps]
    a1 = a2 = a3 = 0
    for ep in all_eps:
        bosses = [r for r in ep.get('path', []) if r['room'] == 'BOSS' and r.get('fought')]
        if ep['act'] > 1 or any(r['act'] == 1 and r.get('hp_after', 0) > 0 for r in bosses):
            a1 += 1
        if ep['act'] > 2 or any(r['act'] == 2 and r.get('hp_after', 0) > 0 for r in bosses):
            a2 += 1
        if ep['won']:
            a3 += 1
    return {
        'episodes': episodes,
        'mean_floor': float(np.mean(floors)),
        'act1_clear_rate': a1 / episodes,
        'act2_clear_rate': a2 / episodes,
        'win_rate': a3 / episodes,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Base Kaiwu checkpoint to distill from')
    p.add_argument('--data', required=True, nargs='+', help='One or more .pt datasets from macro_search.py')
    p.add_argument('--out', required=True, help='Output directory for distilled latest.pt and metrics')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--muon-lr', type=float, default=2e-4)
    p.add_argument('--optimizer', choices=('adam', 'muon'), default='adam')
    p.add_argument('--tau', type=float, default=0.20, help='Target softmax temperature over Q(a) - Q*')
    p.add_argument('--regret-beta', type=float, default=2.0, help='Apotheosis regret penalty weight')
    p.add_argument('--min-spread', type=float, default=0.05, help='Q*-Q_min threshold for full sample weight')
    p.add_argument('--tie-weight', type=float, default=0.15, help='Sample weight for near-tie decisions')
    p.add_argument('--value-coef', type=float, default=0.5)
    p.add_argument('--anchor-coef', type=float, default=2.0, help='Combat anchor KL preservation weight')
    p.add_argument('--freeze-encoder', action=argparse.BooleanOptionalAction, default=False,
                   help='Freeze Transformer encoder & combat heads; train macro heads only')
    p.add_argument('--ema-decay', type=float, default=0.99)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--eval-episodes', type=int, default=256)
    p.add_argument('--eval-seed', type=int, default=200001)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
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
    m_dup = data['macro_dup']
    n_macro = len(m_obs)
    n_anchor = len(data['anchor_obs'])
    has_anchors = n_anchor > 0 and args.anchor_coef > 0.0

    # Train / validation split (95% / 5%)
    perm_all = rng.permutation(n_macro)
    n_val = max(1, min(1024, n_macro // 20)) if n_macro >= 40 else 0
    val_idx = perm_all[:n_val]
    train_idx = perm_all[n_val:] if n_val else perm_all

    # Compute dataset statistics
    q_best_all = m_q.masked_fill(~m_eval, -torch.inf).amax(dim=1)
    q_min_all = m_q.masked_fill(~m_eval, torch.inf).amin(dim=1)
    spread_all = (q_best_all - q_min_all).clamp_min(0.0)
    print(
        f"Loaded {n_macro} macro labels (train={len(train_idx)}, val={len(val_idx)}, "
        f"spread>{args.min_spread}: {(spread_all > args.min_spread).float().mean():.1%}, "
        f"mean_spread={spread_all.mean():.3f}) + {n_anchor} combat anchors | "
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

    def _macro_loss_batch(idx_np: np.ndarray):
        obs = m_obs[idx_np].to(device)
        mask = m_mask[idx_np].to(device)
        ev_mask = m_eval[idx_np].to(device)
        q = m_q[idx_np].to(device)
        dup = m_dup[idx_np].to(device)
        prev = _zero_prev(len(idx_np))

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            logits, val = model(obs, mask, prev)
        logits_f = logits.float()
        val_f = val.float()

        q_best = q.masked_fill(~ev_mask, -torch.inf).amax(dim=1)
        q_min = q.masked_fill(~ev_mask, torch.inf).amin(dim=1)
        spread = (q_best - q_min).clamp_min(0.0)
        weight = torch.where(spread > args.min_spread, 1.0, args.tie_weight)

        log_w = ((q - q_best[:, None]) / max(args.tau, 1e-4)) - dup.float().clamp_min(1.0).log()
        log_w = log_w.masked_fill(~ev_mask, -torch.inf)
        target_p = F.softmax(log_w, dim=1)

        ev_logits = logits_f.masked_fill(~ev_mask, -torch.inf)
        log_pi = F.log_softmax(ev_logits, dim=1)
        pi = log_pi.exp()

        kl = (target_p * (target_p.clamp_min(1e-8).log() - log_pi.masked_fill(~ev_mask, 0.0))).sum(dim=1)
        regret = (q_best[:, None] - q).clamp_min(0.0).masked_fill(~ev_mask, 0.0)
        reg_loss = (pi * regret).sum(dim=1)

        w_sum = weight.sum().clamp_min(1.0)
        pol_loss = ((kl + args.regret_beta * reg_loss) * weight).sum() / w_sum
        val_loss = F.smooth_l1_loss(val_f, q_best, beta=0.5)

        with torch.no_grad():
            chosen = ev_logits.argmax(dim=1)
            chosen_regret = (q_best - q.gather(1, chosen[:, None]).squeeze(1)).clamp_min(0.0)
            top1_opt = (chosen_regret <= 1e-3).float()
            sig = spread > args.min_spread
            top1_sig = top1_opt[sig].mean().item() if sig.any() else float('nan')
            mean_reg = chosen_regret[sig].mean().item() if sig.any() else 0.0
        return pol_loss, val_loss, (kl * weight).sum().item() / w_sum.item(), (reg_loss * weight).sum().item() / w_sum.item(), top1_sig, mean_reg

    metrics_path = out_dir / 'distill_metrics.jsonl'
    with metrics_path.open('w', encoding='utf-8') as log_f:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(train_idx)
            ep_stats = {'kl': [], 'reg': [], 'val': [], 'top1': [], 'c_kl': [], 'c_top1': []}
            for s in range(0, len(order), args.batch_size):
                b_idx = order[s:s + args.batch_size]
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                if muon is not None:
                    for p in muon.params:
                        p.grad = None

                pol_loss, val_loss, kl_v, reg_v, top1_v, _ = _macro_loss_batch(b_idx)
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
                ep_stats['val'].append(val_loss.item())
                if not np.isnan(top1_v):
                    ep_stats['top1'].append(top1_v)

            row = {
                'epoch': epoch,
                'train_kl': float(np.mean(ep_stats['kl'])),
                'train_regret': float(np.mean(ep_stats['reg'])),
                'train_val_loss': float(np.mean(ep_stats['val'])),
                'train_top1_opt': float(np.mean(ep_stats['top1'])) if ep_stats['top1'] else None,
                'combat_anchor_kl': float(np.mean(ep_stats['c_kl'])) if ep_stats['c_kl'] else None,
                'combat_top1_agree': float(np.mean(ep_stats['c_top1'])) if ep_stats['c_top1'] else None,
            }
            if len(val_idx) > 0:
                model.eval()
                with torch.no_grad():
                    _, v_val, v_kl, v_reg, v_top1, v_creg = _macro_loss_batch(val_idx)
                row.update({'val_kl': v_kl, 'val_regret': v_reg, 'val_top1_opt': v_top1, 'val_chosen_regret': v_creg})
            line = json.dumps(row)
            log_f.write(line + '\n')
            log_f.flush()
            print(line, flush=True)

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
        'distill_datasets': [str(p) for p in args.data],
    }
    ckpt_path = out_dir / 'latest.pt'
    torch.save(ckpt_payload, ckpt_path)
    (out_dir / 'config.json').write_text(json.dumps(saved['config'], indent=2), encoding='utf-8')
    print(f"\nSaved distilled checkpoint to {ckpt_path}", flush=True)

    if args.eval_episodes > 0:
        print(f"\nRunning {args.eval_episodes}-episode greedy A{cfg.ascension} eval on distilled checkpoint...", flush=True)
        ev = evaluate_full_diag(
            model, device, args.eval_episodes, args.eval_seed,
            ascension=int(cfg.ascension), final_act=bool(getattr(cfg, 'final_act', False)),
            character=str(getattr(cfg, 'character', 'ironclad')), bf16=args.bf16, ema=ema,
        )
        print("Distilled Eval Summary:", json.dumps(ev, indent=2), flush=True)


if __name__ == '__main__':
    main()
