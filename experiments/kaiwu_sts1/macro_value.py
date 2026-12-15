"""Apotheosis-style Afterstate Macro Value Network W(s') for STS1 KaiwuPolicy.

Three subcommands:
  1) collect : High-throughput VecEnv rollout collector (50% greedy + 50% single-deviation
               counterfactual runs) saving unbiased (obs_fp16, 7-dim outcome targets, run_id).
  2) train   : Supervised multi-head MacroValueNet W(s') warm-started from KaiwuPolicy,
               with strict run-level train/val split, BCE+Huber losses, and EMA early stopping.
  3) eval    : Zero-leakage dual-model A20 evaluation using frozen combat_model in battle
               and 1-step/2-step W(s') lookahead (with Env.reseed averaging) on macro screens.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sts_rl import native as N, run_seed
from sts1_ppo.model import (ACTION_PREVIEW_W, BATTLE_COL, CHOICE, LAYOUT, SCREEN, SCREEN_COL,
                            env_signature, policy_action_mask)
from sts1_ppo.train import ModelEMA, load_checkpoint, read_checkpoint, resolve_device

from .macro_search import _choice_dedup_key, make_root_env, summarize_search_runs
from .model import KaiwuPolicy, load_kaiwu_weights


DEFAULT_W_SCREENS = ('BOSS_RELIC', 'REWARDS', 'CARD_SELECT', 'REST', 'SHOP', 'EVENT')
TARGET_NAMES = ('a1_clear', 'a2_boss', 'a2_clear', 'a3_boss', 'a3_boss1', 'win', 'norm_floor')
DEFAULT_SCORE_WEIGHTS = (0.5, 0.8, 1.5, 1.5, 2.5, 4.0, 1.0)
CHOICE_START, CHOICE_ROWS, CHOICE_WIDTH = LAYOUT['choices']


def outcome_targets(final_floor: int, won: bool) -> np.ndarray:
    """Exact 7-dim A20 outcome vector from final_floor and won flag.

    Floor milestones in slaythespire_env:
      Act 1 Boss = floor 16 -> clear enters Boss Treasure floor 17
      Act 2 Boss = floor 33 -> clear enters Boss Treasure floor 34
      Act 3 Boss #1 = floor 50 -> clear enters Boss #2 floor 51 (A20) or Victory floor 52
    """
    fl = int(final_floor)
    w = bool(won)
    return np.array([
        1.0 if (fl >= 17 or w) else 0.0,
        1.0 if (fl >= 33 or w) else 0.0,
        1.0 if (fl >= 34 or w) else 0.0,
        1.0 if (fl >= 50 or w) else 0.0,
        1.0 if (fl >= 51 or w) else 0.0,
        1.0 if w else 0.0,
        min(max(fl, 0), 52) / 52.0,
    ], dtype=np.float32)


def terminal_score(final_floor: int, won: bool, weights: np.ndarray) -> float:
    """Exact terminal composite score when a candidate action immediately ends the run."""
    return float(np.dot(outcome_targets(final_floor, won), weights))


class MacroValueNet(nn.Module):
    """Afterstate run-outcome value network W(s') built on KaiwuPolicy's Transformer encoder."""

    def __init__(self, backbone: KaiwuPolicy):
        super().__init__()
        self.backbone = backbone
        d = backbone.d
        self.outcome_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, len(TARGET_NAMES)),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        state, _, _ = self.backbone.encode(obs)
        return self.outcome_head(state)

    def predict_probs_and_floor(self, obs: torch.Tensor) -> torch.Tensor:
        raw = self.forward(obs).float()
        return torch.sigmoid(raw)


def build_kaiwu_from_cfg(cfg: SimpleNamespace, has_practice: bool) -> KaiwuPolicy:
    paper_heads = bool(getattr(cfg, 'paper_heads', False))
    return KaiwuPolicy(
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
    )


def load_macro_value_net(path: str, device: torch.device, use_ema: bool = True) -> tuple[MacroValueNet, SimpleNamespace]:
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg = SimpleNamespace(**saved['config'])
    has_practice = bool(saved.get('has_practice', False))
    backbone = build_kaiwu_from_cfg(cfg, has_practice=has_practice)
    net = MacroValueNet(backbone).to(device)
    if use_ema and saved.get('ema') is not None:
        ema = ModelEMA(net, decay=0.99)
        ema.load_state_dict(saved['ema'], device)
        ema.copy_to(net)
    else:
        net.load_state_dict(saved['model'])
    net.eval()
    return net, cfg


def _pick_deviation_action(obs_row: np.ndarray, mask_row: np.ndarray, rng: np.random.Generator) -> int:
    """Pick a uniform random unique legal macro action (excluding SKIP on BOSS_RELIC)."""
    legal = np.flatnonzero(mask_row)
    if len(legal) <= 1:
        return int(legal[0])
    scr_id = int(obs_row[SCREEN_COL])
    groups: dict[tuple, list[int]] = {}
    for a in legal.tolist():
        if scr_id == SCREEN['BOSS_RELIC'] and N.ACT_CHOOSE <= a < N.ACT_CONFIRM:
            kind = int(obs_row[CHOICE_START + (a - N.ACT_CHOOSE) * CHOICE_WIDTH])
            if kind == CHOICE['SKIP']:
                continue
        key = _choice_dedup_key(obs_row, scr_id, a)
        groups.setdefault(key, []).append(a)
    reps = [acts[0] for acts in groups.values()]
    if not reps:
        reps = legal.tolist()
    return int(reps[int(rng.integers(0, len(reps)))])


# ---------------------------------------------------------------------------
# Subcommand 1: collect
# ---------------------------------------------------------------------------
def cmd_collect(args) -> None:
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = bool(args.bf16) and device.type == 'cuda'
    rng = np.random.default_rng(args.seed)

    combat_model, _, ckpt_step = load_checkpoint(args.checkpoint, device, use_ema=args.ema)
    combat_model.eval()
    macro_model = None
    if args.macro_checkpoint and args.macro_checkpoint != args.checkpoint:
        macro_model, _, _ = load_checkpoint(args.macro_checkpoint, device, use_ema=args.ema)
        macro_model.eval()
    dual = (macro_model is not None) and (macro_model is not combat_model)

    n = int(args.num_envs)
    vec = N.VecEnv(
        n, int(args.ascension), int(args.env_threads), int(args.max_steps),
        bool(args.final_act), False, [args.character] * n,
        0.0, 0, 0.0, True, int(args.stall_turns),
    )
    vec.reset([run_seed(int(args.seed), i) for i in range(n)])

    # Pre-allocate float32 output arrays (OBS_MAP contains 32-bit edge masks that overflow float16!)
    cap = int(args.max_samples)
    out_obs = np.empty((cap, N.OBS_SIZE), dtype=np.float32)
    out_y = np.empty((cap, len(TARGET_NAMES)), dtype=np.float32)
    out_run_id = np.empty((cap,), dtype=np.int32)
    out_is_dev = np.empty((cap,), dtype=np.uint8)
    n_saved = 0

    # Per-slot episode buffers & single-deviation state
    slot_obs: list[list[np.ndarray]] = [[] for _ in range(n)]
    slot_is_dev: list[bool] = [False] * n
    slot_dev_done: list[bool] = [True] * n
    slot_dev_target: list[int] = [0] * n
    slot_macro_cnt: list[int] = [0] * n
    prev_in_battle = np.zeros(n, dtype=np.bool_)

    def _init_slot(i: int) -> None:
        slot_obs[i].clear()
        slot_macro_cnt[i] = 0
        is_dev = bool(rng.random() < args.dev_fraction)
        slot_is_dev[i] = is_dev
        if is_dev:
            slot_dev_done[i] = False
            # Sample deviation point across early/mid/late game (0..max_dev_idx)
            slot_dev_target[i] = int(rng.integers(0, args.max_dev_decisions))
        else:
            slot_dev_done[i] = True
            slot_dev_target[i] = -1

    for i in range(n):
        _init_slot(i)

    runs_done = 0
    greedy_stats = np.zeros(len(TARGET_NAMES), dtype=np.float64)
    greedy_runs = 0
    dev_runs = 0
    total_steps = 0
    t_start = perf_counter()
    t_last = t_start

    print(
        f"Collecting {args.runs} A{args.ascension} runs (max_samples={cap:,}, dev_fraction={args.dev_fraction}) "
        f"| n_envs={n}, threads={args.env_threads}, dual={dual}, bf16={use_bf16}",
        flush=True,
    )

    while runs_done < args.runs and n_saved < cap:
        obs = vec.obs
        raw_mask = vec.mask.view(np.bool_)
        mask = policy_action_mask(obs, raw_mask)
        in_b = obs[:, BATTLE_COL] != 0
        battle_entry = in_b & (~prev_in_battle)

        # Record unbiased states (greedy runs: entire run; dev runs: ONLY at/after the deviation step!)
        for i in range(n):
            if not slot_dev_done[i]:
                continue
            if (not in_b[i]) or (args.include_battle_entry and battle_entry[i]):
                # Always keep the first post-deviation state; subsample subsequent ones by keep_prob
                if (len(slot_obs[i]) == 0) or (rng.random() < args.keep_prob):
                    slot_obs[i].append(obs[i].copy())

        # Batched GPU inference
        previews = vec.action_previews()
        obs_t = torch.as_tensor(obs, device=device)
        mask_t = torch.as_tensor(mask, device=device)
        prev_t = torch.as_tensor(previews, device=device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            if not dual:
                logits_t, _ = combat_model(obs_t, mask_t, prev_t)
                acts = logits_t.float().masked_fill(~mask_t, -torch.inf).argmax(dim=1).cpu().numpy()
            else:
                acts = np.empty(n, dtype=np.int64)
                if in_b.any():
                    idx = np.flatnonzero(in_b)
                    lb, _ = combat_model(obs_t[idx], mask_t[idx], prev_t[idx])
                    acts[idx] = lb.float().masked_fill(~mask_t[idx], -torch.inf).argmax(dim=1).cpu().numpy()
                if (~in_b).any():
                    idx = np.flatnonzero(~in_b)
                    lm, _ = macro_model(obs_t[idx], mask_t[idx], prev_t[idx])
                    acts[idx] = lm.float().masked_fill(~mask_t[idx], -torch.inf).argmax(dim=1).cpu().numpy()

        # Apply single-deviation counterfactual action on scheduled out-of-combat decisions
        macro_idx = np.flatnonzero(~in_b)
        for i in macro_idx.tolist():
            if not slot_dev_done[i]:
                n_legal = int(mask[i].sum())
                if n_legal >= 2:
                    if slot_macro_cnt[i] == slot_dev_target[i]:
                        acts[i] = _pick_deviation_action(obs[i], mask[i], rng)
                        slot_dev_done[i] = True
                    slot_macro_cnt[i] += 1

        prev_in_battle = in_b.copy()
        vec.step(acts.astype(np.int32))
        total_steps += n

        ended = (vec.terminated | vec.truncated).astype(bool)
        if ended.any():
            end_idx = np.flatnonzero(ended)
            for i in end_idx.tolist():
                fl = int(vec.final_obs[i, 3])
                w = bool(vec.won[i])
                y = outcome_targets(fl, w)
                runs_done += 1
                if slot_is_dev[i]:
                    dev_runs += 1
                else:
                    greedy_runs += 1
                    greedy_stats += y

                buf = slot_obs[i]
                if buf and n_saved < cap:
                    take = min(len(buf), cap - n_saved)
                    out_obs[n_saved:n_saved + take] = np.stack(buf[:take], axis=0)
                    out_y[n_saved:n_saved + take] = y
                    out_run_id[n_saved:n_saved + take] = runs_done
                    out_is_dev[n_saved:n_saved + take] = 1 if slot_is_dev[i] else 0
                    n_saved += take

                prev_in_battle[i] = False
                _init_slot(i)

        now = perf_counter()
        if now - t_last >= args.log_every_sec:
            el = now - t_start
            g = greedy_stats / max(greedy_runs, 1)
            print(
                f"[{el:6.1f}s] runs={runs_done:,}/{args.runs:,} ({runs_done/el:.1f} runs/s, {total_steps/el:.0f} sps) "
                f"| samples={n_saved:,}/{cap:,} | greedy(n={greedy_runs:,}): fl={g[6]*52:.2f} "
                f"a1={g[0]:.1%} a2r={g[1]:.1%} a2c={g[2]:.1%} a3r={g[3]:.1%} win={g[5]:.2%}",
                flush=True,
            )
            t_last = now

    el = perf_counter() - t_start
    g = greedy_stats / max(greedy_runs, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'source_checkpoint': str(args.checkpoint),
        'source_macro_checkpoint': str(args.macro_checkpoint or args.checkpoint),
        'source_step': int(ckpt_step),
        'target_names': list(TARGET_NAMES),
        'runs_done': int(runs_done),
        'greedy_runs': int(greedy_runs),
        'dev_runs': int(dev_runs),
        'obs': torch.from_numpy(out_obs[:n_saved]),
        'targets': torch.from_numpy(out_y[:n_saved]),
        'run_id': torch.from_numpy(out_run_id[:n_saved]),
        'is_dev': torch.from_numpy(out_is_dev[:n_saved]),
    }
    torch.save(payload, out_path)
    print(
        f"\nDone in {el:.1f}s: {runs_done:,} runs ({greedy_runs:,} greedy, {dev_runs:,} single-dev) -> "
        f"{n_saved:,} states saved to {out_path}\n"
        f"Greedy baseline ({greedy_runs:,} runs): fl={g[6]*52:.2f} | a1={g[0]:.1%} | "
        f"a2r={g[1]:.1%} a2c={g[2]:.1%} | a3r={g[3]:.1%} a3b1={g[4]:.1%} win={g[5]:.2%}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: train
# ---------------------------------------------------------------------------
def cmd_train(args) -> None:
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = bool(args.bf16) and device.type == 'cuda'
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    saved = read_checkpoint(args.checkpoint)
    cfg = SimpleNamespace(**saved['config'])
    has_practice = saved.get('practice_value') is not None
    backbone = build_kaiwu_from_cfg(cfg, has_practice=has_practice).to(device)
    load_kaiwu_weights(backbone, saved, practice_slots=has_practice, allow_upgrade=False, use_ema=True)
    net = MacroValueNet(backbone).to(device)

    # Load and merge datasets
    parts = [torch.load(p, map_location='cpu', weights_only=False) for p in args.data]
    obs_all = torch.cat([pt['obs'] for pt in parts], dim=0)
    y_all = torch.cat([pt['targets'] for pt in parts], dim=0)
    # Make run_ids globally unique across merged datasets
    run_ids_list = []
    offset = 0
    for pt in parts:
        rid = pt['run_id'].clone()
        rid = rid + offset
        offset = int(rid.max().item()) + 1 if rid.numel() > 0 else offset
        run_ids_list.append(rid)
    run_id_all = torch.cat(run_ids_list, dim=0)

    # Strict run-level train/val split (zero same-run leakage!)
    unique_runs = torch.unique(run_id_all).numpy()
    rng.shuffle(unique_runs)
    n_val_runs = max(1, int(len(unique_runs) * args.val_fraction)) if len(unique_runs) >= 20 else 0
    val_run_set = set(unique_runs[:n_val_runs].tolist())
    run_id_np = run_id_all.numpy()
    is_val = np.isin(run_id_np, list(val_run_set)) if n_val_runs else np.zeros(len(run_id_np), dtype=bool)
    val_idx = np.flatnonzero(is_val)
    train_idx = np.flatnonzero(~is_val)

    # Initialize outcome_head bias to empirical log-odds / mean floor for fast stable convergence
    y_mean = y_all[train_idx].float().mean(dim=0).clamp(1e-4, 1.0 - 1e-4)
    with torch.no_grad():
        net.outcome_head[-1].bias.copy_(torch.log(y_mean / (1.0 - y_mean)))

    print(
        f"Loaded {len(obs_all):,} states from {len(unique_runs):,} runs "
        f"(train={len(train_idx):,}, val={len(val_idx):,} from {n_val_runs:,} held-out runs)\n"
        f"Train target means: " + ", ".join(f"{k}={v:.4f}" for k, v in zip(TARGET_NAMES, y_mean.tolist())),
        flush=True,
    )

    # Separate LR for pretrained backbone vs fresh outcome head
    head_params = list(net.outcome_head.parameters())
    head_ids = {id(p) for p in head_params}
    enc_params = [p for p in net.parameters() if id(p) not in head_ids and p.requires_grad]
    adam_kwargs = {'eps': 1e-5, 'weight_decay': args.weight_decay}
    if device.type == 'cuda':
        adam_kwargs['fused'] = True
    optimizer = torch.optim.AdamW([
        {'params': enc_params, 'lr': args.lr},
        {'params': head_params, 'lr': args.head_lr},
    ], **adam_kwargs)
    total_steps = max(1, args.epochs * ((len(train_idx) + args.batch_size - 1) // args.batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)
    ema = ModelEMA(net, decay=args.ema_decay) if args.ema_decay > 0 else None

    # Task loss weights (emphasize rare Act2/3/Win milestones slightly so gradients aren't drowned)
    loss_w = torch.tensor([1.0, 1.0, 1.2, 1.5, 2.0, 3.0], device=device, dtype=torch.float32)

    def _compute_loss(pred_raw: torch.Tensor, y_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bce_per_head = F.binary_cross_entropy_with_logits(pred_raw[:, :6], y_true[:, :6], reduction='none').mean(dim=0)
        bce = (bce_per_head * loss_w).sum() / loss_w.sum()
        pred_fl = torch.sigmoid(pred_raw[:, 6])
        fl_loss = F.smooth_l1_loss(pred_fl, y_true[:, 6], beta=0.05)
        return bce + args.floor_loss_coef * fl_loss, bce_per_head, fl_loss

    @torch.no_grad()
    def _eval_val(eval_net: MacroValueNet) -> dict:
        if len(val_idx) == 0:
            return {}
        eval_net.eval()
        tot_loss = 0.0
        tot_bce = torch.zeros(6, device=device)
        tot_fl_mae = 0.0
        n_seen = 0
        for s in range(0, len(val_idx), args.batch_size * 2):
            b = val_idx[s:s + args.batch_size * 2]
            o = obs_all[b].to(device, dtype=torch.float32)
            y = y_all[b].to(device, dtype=torch.float32)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                raw = eval_net(o)
            raw_f = raw.float()
            loss, bce_h, _ = _compute_loss(raw_f, y)
            bs = len(b)
            tot_loss += loss.item() * bs
            tot_bce += bce_h * bs
            tot_fl_mae += (torch.sigmoid(raw_f[:, 6]) - y[:, 6]).abs().sum().item() * 52.0
            n_seen += bs
        avg_bce = (tot_bce / max(n_seen, 1)).cpu().tolist()
        return {
            'val_loss': tot_loss / max(n_seen, 1),
            'val_floor_mae': tot_fl_mae / max(n_seen, 1),
            'val_bce_a1': avg_bce[0],
            'val_bce_a2r': avg_bce[1],
            'val_bce_a2c': avg_bce[2],
            'val_bce_a3r': avg_bce[3],
            'val_bce_win': avg_bce[5],
        }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'train_config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')

    eval_copy = deepcopy(net) if ema is not None else None
    best_val = float('inf')
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    best_ema = deepcopy(ema.state_dict()) if ema is not None else None

    metrics_path = out_dir / 'value_metrics.jsonl'
    with metrics_path.open('w', encoding='utf-8') as log_f:
        if len(val_idx) > 0:
            row0 = {'epoch': 0, **_eval_val(net)}
            best_val = row0['val_loss']
            s0 = json.dumps(row0)
            log_f.write(s0 + '\n'); log_f.flush(); print(s0, flush=True)

        for epoch in range(1, args.epochs + 1):
            t0 = perf_counter()
            net.train()
            order = rng.permutation(train_idx)
            tr_loss = 0.0
            tr_n = 0
            for s in range(0, len(order), args.batch_size):
                b = order[s:s + args.batch_size]
                o = obs_all[b].to(device, dtype=torch.float32)
                y = y_all[b].to(device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    raw = net(o)
                loss, _, _ = _compute_loss(raw.float(), y)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
                if torch.isfinite(gn):
                    optimizer.step()
                    scheduler.step()
                    if ema is not None:
                        ema.update(net)
                tr_loss += loss.item() * len(b)
                tr_n += len(b)

            row = {'epoch': epoch, 'sec': round(perf_counter() - t0, 1), 'train_loss': tr_loss / max(tr_n, 1)}
            if len(val_idx) > 0:
                if ema is not None:
                    ema.copy_to(eval_copy)
                    vm = _eval_val(eval_copy)
                else:
                    vm = _eval_val(net)
                row.update(vm)
                if vm['val_loss'] < best_val:
                    best_val = vm['val_loss']
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    best_ema = deepcopy(ema.state_dict()) if ema is not None else None
                    row['best'] = True
            line = json.dumps(row)
            log_f.write(line + '\n'); log_f.flush(); print(line, flush=True)

    if len(val_idx) > 0:
        print(f"\nRestoring best epoch={best_epoch} (val_loss={best_val:.4f})", flush=True)
        net.load_state_dict(best_state)
        if ema is not None and best_ema is not None:
            ema.load_state_dict(best_ema, device)

    ckpt_path = out_dir / 'macro_value.pt'
    torch.save({
        'format': 'macro_value_v1',
        'env_signature': env_signature(),
        'config': dict(saved['config']),
        'has_practice': has_practice,
        'target_names': list(TARGET_NAMES),
        'model': net.state_dict(),
        'ema': ema.state_dict() if ema is not None else None,
        'best_epoch': best_epoch,
        'best_val_loss': best_val,
        'source_checkpoint': str(args.checkpoint),
        'datasets': [str(p) for p in args.data],
    }, ckpt_path)
    print(f"Saved MacroValueNet to {ckpt_path}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: eval (Zero-leakage 1-step / 2-step W(s') lookahead)
# ---------------------------------------------------------------------------
def _unique_legal_actions(obs_row: np.ndarray, mask_row: np.ndarray) -> list[int]:
    legal = np.flatnonzero(mask_row)
    if len(legal) <= 1:
        return legal.tolist()
    scr_id = int(obs_row[SCREEN_COL])
    seen = set()
    reps = []
    for a in legal.tolist():
        key = _choice_dedup_key(obs_row, scr_id, a)
        if key not in seen:
            seen.add(key)
            reps.append(a)
    return reps


def cmd_eval(args) -> None:
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = bool(args.bf16) and device.type == 'cuda'
    rng = np.random.default_rng(args.seed + 99991)

    combat_model, _, c_step = load_checkpoint(args.combat_checkpoint, device, use_ema=True)
    combat_model.eval()
    w_net, _ = load_macro_value_net(args.value_checkpoint, device, use_ema=True)
    w_net.eval()

    weights = np.array([float(x) for x in args.score_weights.split(',')], dtype=np.float32)
    assert len(weights) == len(TARGET_NAMES), f"Expected {len(TARGET_NAMES)} score weights, got {len(weights)}"
    weights_t = torch.as_tensor(weights, device=device)

    w_screen_ids = {SCREEN[s.strip().upper()] for s in args.w_screens.split(',') if s.strip()}
    can_reseed = hasattr(N.Env, 'reseed') and args.reseed_samples > 0
    m_worlds = max(1, int(args.reseed_samples)) if can_reseed else 1
    has_batch_cpp = hasattr(N, 'batch_observe') and hasattr(N, 'batch_step')

    print(
        f"Evaluating {args.episodes} A{args.ascension} runs (seed={args.seed}) | "
        f"combat={args.combat_checkpoint} (step={c_step}) | W={args.value_checkpoint}\n"
        f"W screens={[N.SCREEN_NAMES[i] for i in sorted(w_screen_ids)]} | "
        f"reseed_samples={m_worlds} (can_reseed={can_reseed}) | depth2_card_select={args.depth2} | "
        f"weights={weights.tolist()}",
        flush=True,
    )

    t0 = perf_counter()
    all_eps: list[dict] = []
    batch_n = min(args.episodes, args.concurrent_envs)

    for start in range(0, args.episodes, batch_n):
        n = min(batch_n, args.episodes - start)
        envs = [make_root_env(args.seed + start + i, args.ascension, args.final_act, args.character, args.stall_turns)
                for i in range(n)]
        active = list(range(n))
        same_scr_cnt = [0] * n
        last_fl_scr = [(-1, -1)] * n

        while active:
            cur_envs = [envs[i] for i in active]
            if has_batch_cpp:
                obs, raw_mask_u8, previews = N.batch_observe(cur_envs, args.env_threads)
                raw_mask = raw_mask_u8.view(np.bool_)
            else:
                k = len(cur_envs)
                obs = np.empty((k, N.OBS_SIZE), dtype=np.float32)
                raw_mask = np.empty((k, N.N_ACTIONS), dtype=np.bool_)
                previews = np.zeros((k, N.N_ACTIONS, ACTION_PREVIEW_W), dtype=np.float32)
                for j, e in enumerate(cur_envs):
                    obs[j] = e.observe()
                    raw_mask[j] = e.mask()
                    if obs[j, BATTLE_COL] != 0:
                        previews[j] = e.action_previews()
            mask = policy_action_mask(obs, raw_mask)

            actions = np.empty(len(active), dtype=np.int64)
            base_indices = []
            w_jobs = []  # (local_j, unique_actions, world_seeds)

            for j, slot_i in enumerate(active):
                in_b = obs[j, BATTLE_COL] != 0
                scr_id = int(obs[j, SCREEN_COL])
                fl = int(obs[j, 3])
                if (fl, scr_id) == last_fl_scr[slot_i]:
                    same_scr_cnt[slot_i] += 1
                else:
                    last_fl_scr[slot_i] = (fl, scr_id)
                    same_scr_cnt[slot_i] = 0

                if (not in_b) and (scr_id in w_screen_ids) and same_scr_cnt[slot_i] < 20:
                    reps = _unique_legal_actions(obs[j], mask[j])
                    if len(reps) == 1:
                        actions[j] = reps[0]
                    else:
                        wseeds = [int(rng.integers(1, 1 << 62)) for _ in range(m_worlds)]
                        w_jobs.append((j, reps, wseeds))
                else:
                    base_indices.append(j)

            # 1) Base policy (combat + non-W macro screens)
            if base_indices:
                b_idx = np.asarray(base_indices, dtype=np.int64)
                obs_t = torch.as_tensor(obs[b_idx], device=device)
                mask_t = torch.as_tensor(mask[b_idx], device=device)
                prev_t = torch.as_tensor(previews[b_idx], device=device)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    logits_t, _ = combat_model(obs_t, mask_t, prev_t)
                b_acts = logits_t.float().masked_fill(~mask_t, -torch.inf).argmax(dim=1).cpu().numpy()
                actions[b_idx] = b_acts

            # 2) Zero-leakage 1-step / 2-step W(s') lookahead across all W-controlled slots
            if w_jobs:
                eval_obs_list: list[np.ndarray] = []
                # Track how each candidate leaf maps back to (job_idx, act_idx, world_idx)
                leaf_meta: list[tuple[int, int, int]] = []
                # Store immediate terminal scores directly
                cand_world_scores: list[list[list[float]]] = []

                for job_idx, (j, reps, wseeds) in enumerate(w_jobs):
                    src_env = cur_envs[j]
                    per_act_worlds: list[list[float]] = [[-1e9] * m_worlds for _ in reps]
                    cand_world_scores.append(per_act_worlds)
                    for ai, act in enumerate(reps):
                        for wi, ws in enumerate(wseeds):
                            b_env = src_env.clone()
                            b_env.record = False
                            if can_reseed:
                                b_env.reseed(ws)
                            b_env.step(int(act))
                            if b_env.done:
                                per_act_worlds[ai][wi] = terminal_score(b_env.floor, b_env.won, weights)
                                continue
                            b_obs = b_env.observe()
                            # Depth-2 expansion when action opens a CARD_SELECT sub-screen (e.g. REST->Smith, SHOP->Remove)
                            if (args.depth2 and b_obs[BATTLE_COL] == 0
                                    and int(b_obs[SCREEN_COL]) == SCREEN['CARD_SELECT']):
                                if wi >= min(m_worlds, 2):
                                    continue
                                b_mask = policy_action_mask(b_obs[None], b_env.mask().astype(bool)[None])[0]
                                sub_reps = _unique_legal_actions(b_obs, b_mask)[:16]
                                if sub_reps:
                                    for sub_a in sub_reps:
                                        b2 = b_env.clone()
                                        b2.record = False
                                        if can_reseed:
                                            b2.reseed(ws ^ 0x9E3779B97F4A7C15)
                                        b2.step(int(sub_a))
                                        if b2.done:
                                            sc = terminal_score(b2.floor, b2.won, weights)
                                            if sc > per_act_worlds[ai][wi]:
                                                per_act_worlds[ai][wi] = sc
                                        else:
                                            eval_obs_list.append(b2.observe())
                                            leaf_meta.append((job_idx, ai, wi))
                                    continue
                            eval_obs_list.append(b_obs)
                            leaf_meta.append((job_idx, ai, wi))

                if eval_obs_list:
                    leaf_obs = np.stack(eval_obs_list, axis=0)
                    leaf_scores = np.empty(len(leaf_obs), dtype=np.float32)
                    with torch.no_grad():
                        for s in range(0, len(leaf_obs), 2048):
                            o_t = torch.as_tensor(leaf_obs[s:s + 2048], device=device)
                            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                                probs = w_net.predict_probs_and_floor(o_t)
                            leaf_scores[s:s + 2048] = (probs * weights_t[None, :]).sum(dim=1).cpu().numpy()
                    for (job_idx, ai, wi), sc in zip(leaf_meta, leaf_scores.tolist()):
                        if sc > cand_world_scores[job_idx][ai][wi]:
                            cand_world_scores[job_idx][ai][wi] = sc

                for job_idx, (j, reps, _) in enumerate(w_jobs):
                    per_act = cand_world_scores[job_idx]
                    means = []
                    for world_vals in per_act:
                        valid_vals = [v for v in world_vals if v > -1e8]
                        means.append(float(np.mean(valid_vals)) if valid_vals else -1e9)
                    best_ai = int(np.argmax(means))
                    actions[j] = reps[best_ai]

            # Step all active envs in parallel
            if has_batch_cpp:
                done_arr, _ = N.batch_step(cur_envs, actions, args.env_threads)
            else:
                done_arr = np.empty(len(cur_envs), dtype=np.uint8)
                for j, (e, a) in enumerate(zip(cur_envs, actions)):
                    e.step(int(a))
                    done_arr[j] = 1 if e.done else 0

            next_active = []
            for j, slot_i in enumerate(active):
                if done_arr[j]:
                    all_eps.append(envs[slot_i].episode())
                else:
                    next_active.append(slot_i)
            active = next_active

    el = perf_counter() - t0
    summarize_search_runs(all_eps, title=f"W(s') 1-Step/2-Step Lookahead Eval ({el:.1f}s)")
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
    n_ep = len(all_eps)
    print("Eval JSON:", json.dumps({
        'episodes': n_ep,
        'elapsed_sec': round(el, 1),
        'mean_floor': float(np.mean(floors)),
        'act1_clear_rate': a1 / n_ep,
        'act2_boss_reach_rate': a2r / n_ep,
        'act2_clear_rate': a2c / n_ep,
        'act2_boss_win_rate': a2c / max(a2r, 1),
        'act3_boss_reach_rate': a3r / n_ep,
        'win_rate': a3c / n_ep,
    }, indent=2), flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    # collect
    c = sub.add_parser('collect', help='Collect greedy + single-deviation A20 outcome dataset via fast VecEnv')
    c.add_argument('--checkpoint', required=True)
    c.add_argument('--macro-checkpoint', default=None)
    c.add_argument('--out', required=True)
    c.add_argument('--runs', type=int, default=60000)
    c.add_argument('--max-samples', type=int, default=800000)
    c.add_argument('--keep-prob', type=float, default=0.15, help='Subsample probability per macro state after first')
    c.add_argument('--dev-fraction', type=float, default=0.50, help='Fraction of runs with a single random macro deviation')
    c.add_argument('--max-dev-decisions', type=int, default=42, help='Upper bound on target macro decision index for deviation')
    c.add_argument('--include-battle-entry', action=argparse.BooleanOptionalAction, default=True)
    c.add_argument('--num-envs', type=int, default=1024)
    c.add_argument('--env-threads', type=int, default=16)
    c.add_argument('--ascension', type=int, default=20)
    c.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=False)
    c.add_argument('--character', default='ironclad')
    c.add_argument('--max-steps', type=int, default=4000)
    c.add_argument('--stall-turns', type=int, default=16)
    c.add_argument('--seed', type=int, default=500001)
    c.add_argument('--ema', action=argparse.BooleanOptionalAction, default=True)
    c.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    c.add_argument('--device', default='auto')
    c.add_argument('--log-every-sec', type=float, default=15.0)

    # train
    t = sub.add_parser('train', help='Train supervised multi-head MacroValueNet W(s\')')
    t.add_argument('--checkpoint', required=True, help='Base Kaiwu checkpoint to warm-start encoder')
    t.add_argument('--data', required=True, nargs='+', help='One or more .pt datasets from collect')
    t.add_argument('--out', required=True, help='Output directory for macro_value.pt and value_metrics.jsonl')
    t.add_argument('--epochs', type=int, default=6)
    t.add_argument('--batch-size', type=int, default=1024)
    t.add_argument('--lr', type=float, default=5e-5, help='Backbone learning rate')
    t.add_argument('--head-lr', type=float, default=3e-4, help='Outcome head learning rate')
    t.add_argument('--weight-decay', type=float, default=1e-4)
    t.add_argument('--floor-loss-coef', type=float, default=1.0)
    t.add_argument('--val-fraction', type=float, default=0.05)
    t.add_argument('--ema-decay', type=float, default=0.995)
    t.add_argument('--max-grad-norm', type=float, default=1.0)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    t.add_argument('--device', default='auto')

    # eval
    e = sub.add_parser('eval', help='Evaluate frozen combat + zero-leakage 1-step/2-step W(s\') macro lookahead')
    e.add_argument('--combat-checkpoint', required=True)
    e.add_argument('--value-checkpoint', required=True)
    e.add_argument('--episodes', type=int, default=256)
    e.add_argument('--concurrent-envs', type=int, default=128)
    e.add_argument('--env-threads', type=int, default=16)
    e.add_argument('--seed', type=int, default=200001)
    e.add_argument('--ascension', type=int, default=20)
    e.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=False)
    e.add_argument('--character', default='ironclad')
    e.add_argument('--stall-turns', type=int, default=20)
    e.add_argument('--w-screens', default=','.join(DEFAULT_W_SCREENS))
    e.add_argument('--reseed-samples', type=int, default=4,
                   help='Paired reseeded worlds per candidate action for stochastic 1-step outcomes')
    e.add_argument('--depth2', action=argparse.BooleanOptionalAction, default=True,
                   help='Expand 2nd step whenever a macro action opens CARD_SELECT (Smith, Shop Remove, Events)')
    e.add_argument('--score-weights', default=','.join(str(x) for x in DEFAULT_SCORE_WEIGHTS),
                   help='7 weights for [a1_clear, a2_boss, a2_clear, a3_boss, a3_boss1, win, norm_floor]')
    e.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    e.add_argument('--device', default='auto')

    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == 'collect':
        cmd_collect(args)
    elif args.cmd == 'train':
        cmd_train(args)
    elif args.cmd == 'eval':
        cmd_eval(args)


if __name__ == '__main__':
    main()
