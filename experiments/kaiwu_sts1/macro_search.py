"""GPU-batched Macro Rollout Search & Dataset Collector for STS1 KaiwuPolicy.

Uses a strong combat policy (and optionally a separate macro policy) to roll out every
unique legal macro choice (BOSS_RELIC, REWARDS, CARD_SELECT, SHOP, REST, EVENT, MAP)
across K independently determinized worlds (paired Common Random Numbers via Env.reseed).

Outputs a compact .pt dataset containing:
  - Macro decision labels (obs, mask, eval_mask, q_values, q_se, dup_counts, screen)
  - Combat anchor frames from the same searched runs (optional, for single-model distill)
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from sts_rl import native as N
from sts1_ppo.model import (ACTION_PREVIEW_W, BATTLE_COL, CHOICE, LAYOUT, SCREEN, SCREEN_COL,
                            policy_action_mask)
from sts1_ppo.train import load_checkpoint, resolve_device


DEFAULT_SEARCH_SCREENS = ('BOSS_RELIC', 'REWARDS', 'CARD_SELECT', 'REST', 'SHOP', 'EVENT')
CHOICE_START, CHOICE_ROWS, CHOICE_WIDTH = LAYOUT['choices']


def branch_score(env: N.Env, obs: np.ndarray) -> float:
    """Ground-truth run outcome score on PPO's return scale (~0.0 to ~6.77, inside hl_edges [-2.5, 9.0])."""
    floor = float(env.floor)
    act = int(obs[4])
    won = bool(env.won)
    score = (
        0.02 * floor
        + 0.25 * float(act >= 2)
        + 1.00 * float(act >= 3)
        + 2.00 * float(floor >= 51 or won)
        + 2.50 * float(won)
    )
    if not env.done:
        hp = max(float(obs[0]), 0.0)
        max_hp = max(float(obs[1]), 1.0)
        score += 0.10 * (hp / max_hp)
    return float(score)


def _choice_dedup_key(obs: np.ndarray, screen_id: int, action: int) -> tuple:
    """Group functionally identical macro choices (e.g. 5 identical Strikes on CARD_SELECT)."""
    if N.ACT_CHOOSE <= action < N.ACT_CONFIRM:
        slot = action - N.ACT_CHOOSE
        off = CHOICE_START + slot * CHOICE_WIDTH
        kind = int(obs[off])
        cid = int(obs[off + 1])
        detail = int(obs[off + 2])
        if screen_id == SCREEN['CARD_SELECT'] and kind in (CHOICE['CARD'], CHOICE['MATCH_CARD']):
            return ('card_sel', kind, cid, detail)
        if screen_id == SCREEN['SHOP'] and kind in (CHOICE['CARD'], CHOICE['RELIC'], CHOICE['POTION']):
            return ('shop', kind, cid, detail, int(obs[off + 3]))
    return ('act', action)


def select_macro_branches(
    obs: np.ndarray,
    mask: np.ndarray,
    logits: np.ndarray,
    screen_id: int,
    max_branches: int,
    rng: np.random.Generator,
) -> list[tuple[int, list[int]]]:
    """Return list of (representative_action, all_duplicate_actions) groups to evaluate."""
    legal = np.flatnonzero(mask)
    if len(legal) <= 1:
        return []

    groups: dict[tuple, list[int]] = {}
    for a in legal.tolist():
        key = _choice_dedup_key(obs, screen_id, a)
        groups.setdefault(key, []).append(a)

    group_list = [(acts[0], acts) for acts in groups.values()]
    if len(group_list) <= 1:
        return []
    if len(group_list) <= max_branches:
        return group_list

    # Priority ordering when > max_branches (e.g. rich SHOP or large CARD_SELECT):
    # 1) Always include SKIP / CARD_REMOVE if present
    # 2) Top policy-scored unique groups
    # 3) Random diverse groups from the remainder so zero-prob defense/exhaust/remove choices are tested
    must_keep = []
    rest = []
    for rep, acts in group_list:
        is_special = False
        if N.ACT_CHOOSE <= rep < N.ACT_CONFIRM:
            kind = int(obs[CHOICE_START + (rep - N.ACT_CHOOSE) * CHOICE_WIDTH])
            if kind in (CHOICE['SKIP'], CHOICE['CARD_REMOVE']):
                is_special = True
        if is_special:
            must_keep.append((rep, acts))
        else:
            rest.append((rep, acts))

    rest.sort(key=lambda item: float(logits[item[0]]), reverse=True)
    slots_left = max(1, max_branches - len(must_keep))
    n_top = max(1, slots_left // 2)
    chosen = must_keep + rest[:n_top]
    rem = rest[n_top:]
    need = max_branches - len(chosen)
    if need > 0 and rem:
        pick_idx = rng.choice(len(rem), size=min(need, len(rem)), replace=False)
        for idx in pick_idx.tolist():
            chosen.append(rem[idx])
    return chosen[:max_branches]


@dataclass
class PendingDecision:
    obs: np.ndarray
    mask: np.ndarray
    screen_id: int
    groups: list[tuple[int, list[int]]]
    scores: np.ndarray  # shape (G, K), paired by world index k
    remaining: int


@dataclass
class RootSlot:
    env: N.Env
    seed: int
    waiting: PendingDecision | None = None


@dataclass
class BranchTask:
    env: N.Env
    root_idx: int
    group_idx: int
    world_idx: int
    start_floor: int
    steps_taken: int = 0


def make_root_env(seed: int, ascension: int, final_act: bool, character: str, stall_turns: int) -> N.Env:
    e = N.Env()
    e.record = True
    e.loop_cut = True
    e.stall_turns = stall_turns
    e.reset(int(seed), int(ascension), bool(final_act), character)
    return e


def _step_batch_gpu(
    envs: list[N.Env],
    combat_model: torch.nn.Module,
    macro_model: torch.nn.Module | None,
    device: torch.device,
    use_bf16: bool,
    temperature: float = 0.0,
    env_threads: int = 16,
    need_outputs: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Run one batched forward pass over a list of native.Env objects (single or dual model)."""
    n = len(envs)
    if hasattr(N, 'batch_observe'):
        obs, raw_mask_u8, previews = N.batch_observe(envs, env_threads)
        raw_mask = raw_mask_u8.view(np.bool_)
    else:
        obs = np.empty((n, N.OBS_SIZE), dtype=np.float32)
        raw_mask = np.empty((n, N.N_ACTIONS), dtype=np.bool_)
        previews = np.zeros((n, N.N_ACTIONS, ACTION_PREVIEW_W), dtype=np.float32)
        for i, e in enumerate(envs):
            obs[i] = e.observe()
            raw_mask[i] = e.mask()
            if obs[i, BATTLE_COL] != 0:
                previews[i] = e.action_previews()
    mask = policy_action_mask(obs, raw_mask)

    obs_t = torch.as_tensor(obs, device=device)
    mask_t = torch.as_tensor(mask, device=device)
    prev_t = torch.as_tensor(previews, device=device)

    dual = (macro_model is not None) and (macro_model is not combat_model)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
        if not dual:
            logits_t, vals_t = combat_model(obs_t, mask_t, prev_t)
            logits_f = logits_t.float()
            vals_f = vals_t.float() if need_outputs else None
        else:
            logits_f = torch.empty((n, N.N_ACTIONS), dtype=torch.float32, device=device)
            vals_f = torch.empty((n,), dtype=torch.float32, device=device) if need_outputs else None
            in_b = obs[:, BATTLE_COL] != 0
            if in_b.any():
                idx = np.flatnonzero(in_b)
                l_b, v_b = combat_model(obs_t[idx], mask_t[idx], prev_t[idx])
                logits_f[idx] = l_b.float()
                if vals_f is not None:
                    vals_f[idx] = v_b.float()
            if (~in_b).any():
                idx = np.flatnonzero(~in_b)
                l_m, v_m = macro_model(obs_t[idx], mask_t[idx], prev_t[idx])
                logits_f[idx] = l_m.float()
                if vals_f is not None:
                    vals_f[idx] = v_m.float()

    logits_f = logits_f.masked_fill(~mask_t, -torch.inf)
    if temperature > 0.0:
        probs = torch.softmax(logits_f / temperature, dim=1)
        actions = torch.distributions.Categorical(probs=probs, validate_args=False).sample().cpu().numpy()
    else:
        actions = logits_f.argmax(dim=1).cpu().numpy()
    if need_outputs:
        return obs, mask, previews, logits_f.cpu().numpy(), vals_f.cpu().numpy(), actions
    return obs, mask, previews, None, None, actions


def summarize_search_runs(episodes: list[dict], title: str = "Macro Search Run Summary") -> None:
    if not episodes:
        return
    n = len(episodes)
    floors = [e['floor'] for e in episodes]
    a1 = a2r = a2c = a3r = a3c = 0
    picked, boss_relics = Counter(), Counter()
    elites = {1: [], 2: [], 3: []}
    rem_strikes = rem_defends = rem_other = 0
    for ep in episodes:
        path = ep.get('path', [])
        bosses = [r for r in path if r['room'] == 'BOSS' and r.get('fought')]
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
        for o in ep.get('card_offers', []):
            if o.get('picked'):
                picked[o['picked']] += 1
        for r in ep.get('relics_gained', []):
            if r.get('source') in ('boss_chest', 'boss'):
                boss_relics[r['relic']] += 1
        for c in ep.get('cards_removed', []):
            cname = str(c.get('card', ''))
            if cname.startswith('Strike'):
                rem_strikes += 1
            elif cname.startswith('Defend'):
                rem_defends += 1
            else:
                rem_other += 1
        for a in (1, 2, 3):
            if ep['act'] >= a:
                elites[a].append(sum(r['act'] == a and r['room'] == 'ELITE' for r in path))

    bwr = a2c / max(a2r, 1)
    print(
        f"\n=== {title} ({n} A20 runs) ===\n"
        f"  mean_floor={np.mean(floors):.2f}  median={np.median(floors):.1f}  p90={np.percentile(floors, 90):.1f}\n"
        f"  a1_clear={a1/n:.1%}  a2_boss_reach={a2r/n:.1%}  a2_clear={a2c/n:.1%} (bwr={bwr:.1%})  "
        f"a3_boss_reach={a3r/n:.1%}  a3_win={a3c/n:.2%}\n"
        f"  Elites/act: { {a: round(float(np.mean(v)), 2) if v else 0 for a, v in elites.items()} }\n"
        f"  Removed cards: Strike={rem_strikes}, Defend={rem_defends}, Other={rem_other}\n"
        f"  Top 10 Boss Relics: {boss_relics.most_common(10)}\n"
        f"  Top 15 Picked Cards: {picked.most_common(15)}",
        flush=True,
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Combat (and default macro) Kaiwu checkpoint')
    p.add_argument('--macro-checkpoint', default=None,
                   help='Optional separate macro policy checkpoint for dual-model rollout & root stepping')
    p.add_argument('--out', required=True, help='Output .pt dataset path')
    p.add_argument('--device', default='auto')
    p.add_argument('--runs', type=int, default=384, help='Number of searched A20 root runs to complete')
    p.add_argument('--seed', type=int, default=300001, help='Starting run seed (keep disjoint from eval seed 200001)')
    p.add_argument('--ascension', type=int, default=20)
    p.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--character', default='ironclad')
    p.add_argument('--concurrent-roots', type=int, default=256)
    p.add_argument('--rollout-batch', type=int, default=2048, help='Max GPU batch size for parallel branch rollouts')
    p.add_argument('--env-threads', type=int, default=16, help='OpenMP CPU threads for C++ batch_observe / batch_step')
    p.add_argument('--search-screens', default=','.join(DEFAULT_SEARCH_SCREENS),
                   help='Comma-separated macro screens to search')
    p.add_argument('--max-branches', type=int, default=8, help='Max unique candidate branches per macro decision')
    p.add_argument('--k-rollouts', type=int, default=6,
                   help='Paired determinized worlds per candidate action (CRN across actions per world)')
    p.add_argument('--reseed', action=argparse.BooleanOptionalAction, default=True,
                   help='Call env.reseed(world_seed) before stepping each candidate branch (requires rebuilt slaythespire_env)')
    p.add_argument('--rollout-temp', type=float, default=0.0, help='Sampling temperature during branch rollouts (0=greedy)')
    p.add_argument('--horizon-floors', type=int, default=60, help='Max floors to roll out per branch (60=full run)')
    p.add_argument('--max-branch-steps', type=int, default=1200, help='Safety cap on steps per branch rollout')
    p.add_argument('--stall-turns', type=int, default=16)
    p.add_argument('--root-select', choices=('best', 'softmax'), default='best')
    p.add_argument('--root-temp', type=float, default=0.15, help='Temperature when --root-select softmax')
    p.add_argument('--anchor-rate', type=float, default=0.10, help='Fraction of root combat steps saved as anchor frames')
    p.add_argument('--max-anchors', type=int, default=40000)
    p.add_argument('--ema', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--log-every-sec', type=float, default=20.0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = bool(args.bf16) and device.type == 'cuda'
    rng = np.random.default_rng(args.seed)

    # Verify Env.reseed support upfront if --reseed is enabled
    if args.reseed and not hasattr(N.Env, 'reseed'):
        raise RuntimeError(
            "sts_rl.native.Env has no .reseed() method yet. Rebuild slaythespire_env first:\n"
            "  cd ~/slaythespire_env && python scripts/build.py\n"
            "(Or pass --no-reseed only for local smoke testing.)"
        )

    combat_model, _, ckpt_step = load_checkpoint(args.checkpoint, device, use_ema=args.ema)
    combat_model.eval()
    macro_model = None
    macro_step = ckpt_step
    if args.macro_checkpoint and args.macro_checkpoint != args.checkpoint:
        macro_model, _, macro_step = load_checkpoint(args.macro_checkpoint, device, use_ema=args.ema)
        macro_model.eval()

    search_screen_ids = {SCREEN[name.strip().upper()] for name in args.search_screens.split(',') if name.strip()}
    print(f'Combat model: {args.checkpoint} (step={ckpt_step}) on {device}, bf16={use_bf16}', flush=True)
    if macro_model is not None:
        print(f'Macro  model: {args.macro_checkpoint} (step={macro_step})', flush=True)
    has_batch_cpp = hasattr(N, 'batch_observe') and hasattr(N, 'batch_step')
    print(f'Searching {args.runs} A{args.ascension} runs | screens={[N.SCREEN_NAMES[i] for i in sorted(search_screen_ids)]}'
          f' | concurrent_roots={args.concurrent_roots} | rollout_batch={args.rollout_batch}'
          f' | K={args.k_rollouts} | reseed={args.reseed} | horizon={args.horizon_floors} floors'
          f' | cpp_omp_batch={has_batch_cpp} (threads={args.env_threads})', flush=True)

    n_conc = min(args.concurrent_roots, args.runs)
    next_seed = args.seed
    roots: list[RootSlot | None] = []
    for _ in range(n_conc):
        roots.append(RootSlot(env=make_root_env(next_seed, args.ascension, args.final_act, args.character, args.stall_turns),
                              seed=next_seed))
        next_seed += 1

    active_branches: list[BranchTask] = []
    macro_obs, macro_mask, macro_eval_mask, macro_q, macro_q_se, macro_dup, macro_scr = [], [], [], [], [], [], []
    anchor_obs, anchor_mask, anchor_prev, anchor_logits, anchor_val = [], [], [], [], []
    finished_episodes: list[dict] = []
    total_rollout_steps = 0
    total_branches_done = 0
    sig_decisions = 0
    t_start = perf_counter()
    t_last_log = t_start

    def _finish_decision(root_idx: int) -> None:
        nonlocal sig_decisions
        slot = roots[root_idx]
        assert slot is not None and slot.waiting is not None
        dec = slot.waiting
        g_count, k_count = dec.scores.shape
        group_means = dec.scores.mean(axis=1).astype(np.float32)
        best_g = int(np.argmax(group_means))

        # Paired standard error SE(Q(best) - Q(g)) cancels world-difficulty variance via CRN
        group_pair_se = np.zeros(g_count, dtype=np.float32)
        if k_count >= 2:
            diffs = dec.scores[best_g][None, :] - dec.scores  # (G, K)
            group_pair_se = (diffs.std(axis=1, ddof=1) / np.sqrt(k_count)).astype(np.float32)
            group_pair_se[best_g] = 0.0
            gaps = group_means[best_g] - group_means
            z_vals = np.where(gaps > 1e-4, gaps / np.maximum(group_pair_se, 1e-3), 0.0)
            if float(z_vals.max()) >= 1.0:
                sig_decisions += 1
        else:
            if float(group_means.max() - group_means.min()) > 0.05:
                sig_decisions += 1

        q_vec = np.zeros(N.N_ACTIONS, dtype=np.float32)
        q_se_vec = np.zeros(N.N_ACTIONS, dtype=np.float32)
        eval_mask = np.zeros(N.N_ACTIONS, dtype=np.bool_)
        dup_vec = np.ones(N.N_ACTIONS, dtype=np.uint8)
        for gi, (_, acts) in enumerate(dec.groups):
            mean_q = float(group_means[gi])
            se_q = float(group_pair_se[gi])
            cnt = min(255, len(acts))
            for a in acts:
                q_vec[a] = mean_q
                q_se_vec[a] = se_q
                eval_mask[a] = True
                dup_vec[a] = cnt

        macro_obs.append(dec.obs)
        macro_mask.append(dec.mask)
        macro_eval_mask.append(eval_mask)
        macro_q.append(q_vec)
        macro_q_se.append(q_se_vec)
        macro_dup.append(dup_vec)
        macro_scr.append(dec.screen_id)

        if args.root_select == 'softmax' and g_count > 1:
            z = (group_means - group_means.max()) / max(args.root_temp, 1e-4)
            p = np.exp(z)
            p /= p.sum()
            chosen_g = int(rng.choice(g_count, p=p))
        else:
            chosen_g = best_g
        chosen_action = dec.groups[chosen_g][0]
        slot.waiting = None
        slot.env.step(int(chosen_action))

    def _check_root_done(root_idx: int) -> None:
        nonlocal next_seed
        slot = roots[root_idx]
        if slot is None or not slot.env.done:
            return
        finished_episodes.append(slot.env.episode())
        if len(finished_episodes) + sum(1 for r in roots if r is not None) - 1 < args.runs:
            roots[root_idx] = RootSlot(
                env=make_root_env(next_seed, args.ascension, args.final_act, args.character, args.stall_turns),
                seed=next_seed,
            )
            next_seed += 1
        else:
            roots[root_idx] = None

    while len(finished_episodes) < args.runs:
        # 1) Step ready root envs until branch queue saturates rollout_batch (or no ready roots left)
        root_iters = 0
        while len(active_branches) < args.rollout_batch and root_iters < 8:
            ready_indices = [i for i, r in enumerate(roots) if r is not None and r.waiting is None and not r.env.done]
            if not ready_indices:
                break
            root_iters += 1
            ready_envs = [roots[i].env for i in ready_indices]
            obs, mask, prevs, logits, vals, actions = _step_batch_gpu(
                ready_envs, combat_model, macro_model, device, use_bf16,
                temperature=0.0, env_threads=args.env_threads, need_outputs=True,
            )
            step_envs = []
            step_acts = []
            step_ris = []
            for j, ri in enumerate(ready_indices):
                slot = roots[ri]
                assert slot is not None
                in_battle = obs[j, BATTLE_COL] != 0
                scr_id = int(obs[j, SCREEN_COL])
                if (not in_battle) and (scr_id in search_screen_ids):
                    groups = select_macro_branches(obs[j], mask[j], logits[j], scr_id, args.max_branches, rng)
                    if len(groups) >= 2:
                        k_worlds = args.k_rollouts
                        world_seeds = [int(rng.integers(1, 1 << 62)) for _ in range(k_worlds)]
                        dec = PendingDecision(
                            obs=obs[j].copy(),
                            mask=mask[j].copy(),
                            screen_id=scr_id,
                            groups=groups,
                            scores=np.zeros((len(groups), k_worlds), dtype=np.float32),
                            remaining=len(groups) * k_worlds,
                        )
                        slot.waiting = dec
                        start_fl = int(slot.env.floor)
                        for gi, (rep_act, _) in enumerate(groups):
                            for wi, wseed in enumerate(world_seeds):
                                b_env = slot.env.clone()
                                b_env.record = False
                                if args.reseed:
                                    b_env.reseed(wseed)
                                b_env.step(int(rep_act))
                                if b_env.done or b_env.floor >= start_fl + args.horizon_floors:
                                    dec.scores[gi, wi] = branch_score(b_env, b_env.observe())
                                    dec.remaining -= 1
                                    total_branches_done += 1
                                else:
                                    active_branches.append(BranchTask(
                                        env=b_env, root_idx=ri, group_idx=gi, world_idx=wi,
                                        start_floor=start_fl, steps_taken=1,
                                    ))
                        if dec.remaining == 0:
                            _finish_decision(ri)
                            _check_root_done(ri)
                        continue

                # Not a searched macro decision: optionally record combat anchor, then advance root
                if in_battle and args.anchor_rate > 0 and len(anchor_obs) < args.max_anchors and rng.random() < args.anchor_rate:
                    anchor_obs.append(obs[j].copy())
                    anchor_mask.append(mask[j].copy())
                    anchor_prev.append(prevs[j].copy())
                    anchor_logits.append(logits[j].copy())
                    anchor_val.append(float(vals[j]))
                step_envs.append(slot.env)
                step_acts.append(int(actions[j]))
                step_ris.append(ri)

            if step_envs:
                if has_batch_cpp:
                    N.batch_step(step_envs, np.asarray(step_acts, dtype=np.int64), args.env_threads)
                else:
                    for e, a in zip(step_envs, step_acts):
                        e.step(a)
                for ri in step_ris:
                    _check_root_done(ri)

        # 2) Step a big GPU batch of active rollout branches
        if active_branches:
            batch_n = min(len(active_branches), args.rollout_batch)
            cur = active_branches[:batch_n]
            b_envs = [b.env for b in cur]
            _, _, _, _, _, b_acts = _step_batch_gpu(
                b_envs, combat_model, macro_model, device, use_bf16,
                temperature=args.rollout_temp, env_threads=args.env_threads, need_outputs=False,
            )
            total_rollout_steps += batch_n
            if has_batch_cpp:
                done_arr, floor_arr = N.batch_step(b_envs, b_acts, args.env_threads)
            else:
                done_arr = np.empty(batch_n, dtype=np.uint8)
                floor_arr = np.empty(batch_n, dtype=np.int32)
                for i, (task, act) in enumerate(zip(cur, b_acts)):
                    task.env.step(int(act))
                    done_arr[i] = 1 if task.env.done else 0
                    floor_arr[i] = task.env.floor
            survivors = []
            for i, task in enumerate(cur):
                task.steps_taken += 1
                if (done_arr[i]
                        or int(floor_arr[i]) >= task.start_floor + args.horizon_floors
                        or task.steps_taken >= args.max_branch_steps):
                    slot = roots[task.root_idx]
                    assert slot is not None and slot.waiting is not None
                    slot.waiting.scores[task.group_idx, task.world_idx] = branch_score(task.env, task.env.observe())
                    slot.waiting.remaining -= 1
                    total_branches_done += 1
                    if slot.waiting.remaining == 0:
                        _finish_decision(task.root_idx)
                        _check_root_done(task.root_idx)
                else:
                    survivors.append(task)
            active_branches = survivors + active_branches[batch_n:]

        now = perf_counter()
        if now - t_last_log >= args.log_every_sec:
            elapsed = now - t_start
            cur_fl = np.mean([e['floor'] for e in finished_episodes]) if finished_episodes else 0.0
            cur_win = np.mean([e['won'] for e in finished_episodes]) if finished_episodes else 0.0
            sig_pct = (sig_decisions / max(len(macro_obs), 1)) * 100.0
            print(
                f"[{elapsed:6.1f}s] runs={len(finished_episodes)}/{args.runs} "
                f"(fl={cur_fl:.1f}, win={cur_win:.2%}) | labels={len(macro_obs)} (sig={sig_pct:.1f}%) "
                f"| branches={total_branches_done} (active={len(active_branches)}) "
                f"| rollout_sps={total_rollout_steps/elapsed:.0f}",
                flush=True,
            )
            t_last_log = now

    summarize_search_runs(finished_episodes, title=f"Macro Search Run Summary (K={args.k_rollouts}, reseed={args.reseed})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'source_checkpoint': str(args.checkpoint),
        'source_macro_checkpoint': str(args.macro_checkpoint or args.checkpoint),
        'source_step': int(ckpt_step),
        'k_rollouts': int(args.k_rollouts),
        'reseed': bool(args.reseed),
        'args': vars(args),
        'macro_obs': torch.from_numpy(np.asarray(macro_obs, dtype=np.float32)),
        'macro_mask': torch.from_numpy(np.asarray(macro_mask, dtype=np.bool_)),
        'macro_eval_mask': torch.from_numpy(np.asarray(macro_eval_mask, dtype=np.bool_)),
        'macro_q': torch.from_numpy(np.asarray(macro_q, dtype=np.float32)),
        'macro_q_se': torch.from_numpy(np.asarray(macro_q_se, dtype=np.float32)),
        'macro_dup': torch.from_numpy(np.asarray(macro_dup, dtype=np.uint8)),
        'macro_screen': torch.from_numpy(np.asarray(macro_scr, dtype=np.int8)),
        'anchor_obs': torch.from_numpy(np.asarray(anchor_obs, dtype=np.float32)) if anchor_obs else torch.empty(0, N.OBS_SIZE),
        'anchor_mask': torch.from_numpy(np.asarray(anchor_mask, dtype=np.bool_)) if anchor_mask else torch.empty(0, N.N_ACTIONS, dtype=torch.bool),
        'anchor_prev': torch.from_numpy(np.asarray(anchor_prev, dtype=np.float32)) if anchor_prev else torch.empty(0, N.N_ACTIONS, ACTION_PREVIEW_W),
        'anchor_logits': torch.from_numpy(np.asarray(anchor_logits, dtype=np.float32)) if anchor_logits else torch.empty(0, N.N_ACTIONS),
        'anchor_val': torch.from_numpy(np.asarray(anchor_val, dtype=np.float32)) if anchor_val else torch.empty(0),
    }
    torch.save(payload, out_path)
    scr_counts = Counter(N.SCREEN_NAMES[int(s)] for s in macro_scr)
    sig_pct = (sig_decisions / max(len(macro_obs), 1)) * 100.0
    print(f"\nSaved {len(macro_obs)} macro labels (sig z>=1: {sig_pct:.1f}%) + {len(anchor_obs)} anchors to {out_path}", flush=True)
    print("Labels by screen:", dict(scr_counts.most_common()), flush=True)


if __name__ == '__main__':
    main()
