"""Low-Variance GPU-Batched In-Combat Determinization Search & Paired A/B Evaluator.

Evaluates a KaiwuPolicy checkpoint with zero-leakage K-world determinized combat rollout
search (paired Common Random Numbers via Env.reseed) on targeted high-stakes fights
(e.g., Act 4 Shield & Spear + The Heart, or Act 3/4 Bosses).

Because a single STS1 combat lasts only ~3-8 turns, K=6..8 paired worlds have very low
variance while keeping 256-episode A20H evaluation fast (~1-3 min on A800).
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from sts_rl import native as N, run_seed
from sts_rl.rewards import G_ACT, G_FLOOR, G_HP, G_MAX_HP, G_POTIONS, G_ROOM, ROOM_BOSS, ROOM_ELITE
from sts1_ppo.model import ACTION_PREVIEW_W, BATTLE_COL, LAYOUT, policy_action_mask
from sts1_ppo.train import load_checkpoint, resolve_device

from .macro_search import make_root_env


HAND_OFF, HAND_ROWS, HAND_W = LAYOUT['hand']
MON_OFF, MON_ROWS, MON_W = LAYOUT['monsters']


def _enemy_hp_frac(obs: np.ndarray) -> float:
    mons = obs[MON_OFF:MON_OFF + MON_ROWS * MON_W].reshape(MON_ROWS, MON_W)
    alive = (mons[:, 0] > 0) & (mons[:, 4] == 0)
    if not alive.any():
        return 0.0
    hp = np.maximum(mons[alive, 1], 0.0).sum()
    mx = np.maximum(mons[alive, 2], 1.0).sum()
    return float(hp / mx)


def _should_search_combat(obs_row: np.ndarray, mode: str) -> bool:
    if obs_row[BATTLE_COL] == 0:
        return False
    act = int(obs_row[G_ACT])
    room = int(obs_row[G_ROOM])
    if mode == 'act4':
        return act == 4
    if mode == 'act34_boss':
        return (act == 4) or (act == 3 and room == ROOM_BOSS)
    if mode == 'all_boss':
        return (act == 4) or (room == ROOM_BOSS)
    if mode == 'act234_boss_elite':
        return (act == 4) or (room == ROOM_BOSS) or (act >= 2 and room == ROOM_ELITE)
    if mode == 'all':
        return True
    return False


def _combat_action_dedup_key(obs_row: np.ndarray, action: int) -> tuple:
    """Group functionally identical card plays in hand (same card id, upgraded, cost, target)."""
    if N.ACT_PLAY <= action < N.ACT_POTION:
        h = action // 5
        t = action % 5
        off = HAND_OFF + h * HAND_W
        cid = int(obs_row[off])
        upg = int(obs_row[off + 1])
        cost = int(obs_row[off + 2])
        # Keep unique card play (ignore copy index in hand)
        return ('play', cid, upg, cost, t)
    if N.ACT_POTION <= action < N.ACT_DISCARD:
        slot = (action - N.ACT_POTION) // 5
        t = (action - N.ACT_POTION) % 5
        pid = int(obs_row[G_POTIONS.start + slot])
        return ('pot', pid, t)
    return ('act', action)


def select_combat_candidates(
    obs_row: np.ndarray,
    mask_row: np.ndarray,
    logits_row: np.ndarray,
    top_m: int,
    skip_prob: float,
) -> tuple[list[int], list[float]]:
    """Return (candidate_actions, log_probs) to search, or empty list if policy is already confident."""
    legal = np.flatnonzero(mask_row)
    if len(legal) <= 1:
        return [], []

    l_legal = logits_row[legal]
    l_max = float(l_legal.max())
    ex = np.exp(l_legal - l_max)
    probs = ex / ex.sum()
    if float(probs.max()) >= skip_prob:
        return [], []
    log_probs_all = l_legal - l_max - float(np.log(ex.sum()))

    # Sort legal actions by policy score descending and deduplicate identical hand copies
    order = np.argsort(-l_legal)
    seen = set()
    cands = []
    cand_lp = []
    for idx in order.tolist():
        a = int(legal[idx])
        key = _combat_action_dedup_key(obs_row, a)
        if key in seen:
            continue
        seen.add(key)
        cands.append(a)
        cand_lp.append(float(log_probs_all[idx]))
        if len(cands) >= top_m:
            break
    if len(cands) <= 1:
        return [], []
    return cands, cand_lp


def combat_branch_score(
    env: N.Env,
    obs: np.ndarray,
    start_floor: int,
    start_act: int,
    start_room: int,
    hp_weight: float,
    potion_weight: float,
) -> float:
    """Low-variance single-fight outcome score.

    Won fight:  +2.0 + hp_weight * (hp / max_hp) + potion_bonus (0 on The Heart)
    Lost fight: -1.0 + 0.5 * (1 - enemy_hp_frac)
    Unfinished (step cap): 0.5 * (hp / max_hp) - enemy_hp_frac
    """
    is_heart = (start_act == 4 and start_room == ROOM_BOSS)
    hp = max(float(obs[G_HP]), 0.0)
    mx = max(float(obs[G_MAX_HP]), 1.0)
    if env.done:
        if env.won:
            return 2.0 + hp_weight * (hp / mx)
        return -1.0 + 0.5 * (1.0 - _enemy_hp_frac(obs))

    pots = int(np.count_nonzero(obs[G_POTIONS] > 0))
    p_bonus = 0.0 if is_heart else potion_weight * float(pots)
    if obs[BATTLE_COL] == 0 or int(obs[G_FLOOR]) != start_floor:
        return 2.0 + hp_weight * (hp / mx) + p_bonus
    return 0.5 * (hp / mx) - _enemy_hp_frac(obs)


@dataclass
class CombatDecision:
    cands: list[int]
    cand_lp: list[float]
    scores: np.ndarray  # shape (C, K)
    remaining: int


@dataclass
class CombatBranch:
    env: N.Env
    root_idx: int
    cand_idx: int
    world_idx: int
    start_floor: int
    start_act: int
    start_room: int
    steps: int = 0


def _batch_forward(
    envs: list[N.Env],
    model: torch.nn.Module,
    device: torch.device,
    use_bf16: bool,
    env_threads: int,
    need_logits: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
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
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
        logits_t, _ = model(obs_t, mask_t, prev_t)
    logits_f = logits_t.float().masked_fill(~mask_t, -torch.inf)
    actions = logits_f.argmax(dim=1).cpu().numpy()
    logits_np = logits_f.cpu().numpy() if need_logits else None
    return obs, mask, logits_np, actions


def _is_branch_over(env: N.Env, obs_after: np.ndarray, task: CombatBranch, max_steps: int) -> bool:
    if env.done:
        return True
    if obs_after[BATTLE_COL] == 0:
        return True
    if int(obs_after[G_FLOOR]) != task.start_floor:
        return True
    if task.steps >= max_steps:
        return True
    return False


def run_eval_arm(
    model: torch.nn.Module,
    device: torch.device,
    use_bf16: bool,
    episodes: int,
    seed: int,
    ascension: int,
    final_act: bool,
    character: str,
    stall_turns: int,
    concurrent_roots: int,
    rollout_batch: int,
    env_threads: int,
    search_mode: str,
    k_worlds: int,
    top_m: int,
    skip_prob: float,
    prior_coef: float,
    hp_weight: float,
    potion_weight: float,
    max_rollout_steps: int,
    reseed: bool,
) -> tuple[list[dict], dict]:
    do_search = (search_mode != 'none') and (k_worlds >= 1) and (top_m >= 2)
    has_batch_cpp = hasattr(N, 'batch_observe') and hasattr(N, 'batch_step')
    can_reseed = reseed and hasattr(N.Env, 'reseed')
    if do_search and reseed and not can_reseed:
        raise RuntimeError("Env.reseed() missing! Rebuild slaythespire_env first (or pass --no-reseed for smoke test).")

    rng = np.random.default_rng(seed + 77777)
    n_conc = min(concurrent_roots, episodes)
    roots: list[N.Env | None] = []
    waiting: list[CombatDecision | None] = [None] * n_conc
    next_idx = 0
    for _ in range(n_conc):
        roots.append(make_root_env(run_seed(seed, next_idx), ascension, final_act, character, stall_turns))
        next_idx += 1

    active_branches: list[CombatBranch] = []
    finished: list[dict] = []
    decisions_searched = 0
    decisions_changed = 0
    total_branch_steps = 0
    t0 = perf_counter()

    def _finish_root_if_done(ri: int) -> None:
        nonlocal next_idx
        e = roots[ri]
        if e is None or not e.done:
            return
        finished.append(e.episode())
        if next_idx < episodes:
            roots[ri] = make_root_env(run_seed(seed, next_idx), ascension, final_act, character, stall_turns)
            next_idx += 1
        else:
            roots[ri] = None

    def _resolve_decision(ri: int) -> None:
        nonlocal decisions_searched, decisions_changed
        dec = waiting[ri]
        assert dec is not None
        means = dec.scores.mean(axis=1)
        combined = means + prior_coef * np.asarray(dec.cand_lp, dtype=np.float32)
        best_ci = int(np.argmax(combined))
        chosen = dec.cands[best_ci]
        decisions_searched += 1
        if best_ci != 0:
            decisions_changed += 1
        waiting[ri] = None
        e = roots[ri]
        assert e is not None
        e.step(int(chosen))
        _finish_root_if_done(ri)

    while len(finished) < episodes:
        # 1) Advance ready root environments
        root_iters = 0
        while (not do_search or len(active_branches) < rollout_batch) and root_iters < 8:
            ready = [i for i, e in enumerate(roots) if e is not None and waiting[i] is None and not e.done]
            if not ready:
                break
            root_iters += 1
            r_envs = [roots[i] for i in ready]
            obs, mask, logits, acts = _batch_forward(
                r_envs, model, device, use_bf16, env_threads, need_logits=do_search,
            )
            step_envs, step_acts, step_ris = [], [], []
            for j, ri in enumerate(ready):
                e = roots[ri]
                assert e is not None
                if do_search and _should_search_combat(obs[j], search_mode):
                    cands, cand_lp = select_combat_candidates(obs[j], mask[j], logits[j], top_m, skip_prob)
                    if cands:
                        wseeds = [int(rng.integers(1, 1 << 62)) for _ in range(k_worlds)]
                        dec = CombatDecision(
                            cands=cands,
                            cand_lp=cand_lp,
                            scores=np.zeros((len(cands), k_worlds), dtype=np.float32),
                            remaining=len(cands) * k_worlds,
                        )
                        waiting[ri] = dec
                        st_fl = int(obs[j, G_FLOOR])
                        st_act = int(obs[j, G_ACT])
                        st_room = int(obs[j, G_ROOM])
                        for ci, act in enumerate(cands):
                            for wi, ws in enumerate(wseeds):
                                b = e.clone()
                                b.record = False
                                if can_reseed:
                                    b.reseed(ws)
                                b.step(int(act))
                                b_obs = b.observe()
                                task = CombatBranch(
                                    env=b, root_idx=ri, cand_idx=ci, world_idx=wi,
                                    start_floor=st_fl, start_act=st_act, start_room=st_room, steps=1,
                                )
                                if _is_branch_over(b, b_obs, task, max_rollout_steps):
                                    dec.scores[ci, wi] = combat_branch_score(
                                        b, b_obs, st_fl, st_act, st_room, hp_weight, potion_weight,
                                    )
                                    dec.remaining -= 1
                                else:
                                    active_branches.append(task)
                        if dec.remaining == 0:
                            _resolve_decision(ri)
                        continue
                step_envs.append(e)
                step_acts.append(int(acts[j]))
                step_ris.append(ri)

            if step_envs:
                if has_batch_cpp:
                    N.batch_step(step_envs, np.asarray(step_acts, dtype=np.int64), env_threads)
                else:
                    for e, a in zip(step_envs, step_acts):
                        e.step(a)
                for ri in step_ris:
                    _finish_root_if_done(ri)

        # 2) Step active combat search branches in big GPU batches (zero Python-side per-env observe!)
        if active_branches:
            bn = min(len(active_branches), rollout_batch)
            cur = active_branches[:bn]
            b_envs = [t.env for t in cur]
            if has_batch_cpp:
                obs_b, raw_mask_u8, prev_b = N.batch_observe(b_envs, env_threads)
                raw_mask_b = raw_mask_u8.view(np.bool_)
            else:
                obs_b = np.empty((bn, N.OBS_SIZE), dtype=np.float32)
                raw_mask_b = np.empty((bn, N.N_ACTIONS), dtype=np.bool_)
                prev_b = np.zeros((bn, N.N_ACTIONS, ACTION_PREVIEW_W), dtype=np.float32)
                for i, e in enumerate(b_envs):
                    obs_b[i] = e.observe()
                    raw_mask_b[i] = e.mask()
                    if obs_b[i, BATTLE_COL] != 0:
                        prev_b[i] = e.action_previews()

            # First settle any branches that already left combat on their previous step
            still_idx = []
            for i, task in enumerate(cur):
                if _is_branch_over(task.env, obs_b[i], task, max_rollout_steps):
                    dec = waiting[task.root_idx]
                    assert dec is not None
                    dec.scores[task.cand_idx, task.world_idx] = combat_branch_score(
                        task.env, obs_b[i], task.start_floor, task.start_act, task.start_room,
                        hp_weight, potion_weight,
                    )
                    dec.remaining -= 1
                    if dec.remaining == 0:
                        _resolve_decision(task.root_idx)
                else:
                    still_idx.append(i)

            survivors = []
            if still_idx:
                idx_np = np.asarray(still_idx, dtype=np.int64)
                mask_s = policy_action_mask(obs_b[idx_np], raw_mask_b[idx_np])
                obs_t = torch.as_tensor(obs_b[idx_np], device=device)
                mask_t = torch.as_tensor(mask_s, device=device)
                prev_t = torch.as_tensor(prev_b[idx_np], device=device)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    logits_t, _ = model(obs_t, mask_t, prev_t)
                b_acts = logits_t.float().masked_fill(~mask_t, -torch.inf).argmax(dim=1).cpu().numpy()
                s_tasks = [cur[i] for i in still_idx]
                s_envs = [t.env for t in s_tasks]
                total_branch_steps += len(s_tasks)
                if has_batch_cpp:
                    done_arr, floor_arr = N.batch_step(s_envs, b_acts, env_threads)
                else:
                    done_arr = np.empty(len(s_tasks), dtype=np.uint8)
                    floor_arr = np.empty(len(s_tasks), dtype=np.int32)
                    for i, (task, a) in enumerate(zip(s_tasks, b_acts)):
                        task.env.step(int(a))
                        done_arr[i] = 1 if task.env.done else 0
                        floor_arr[i] = task.env.floor

                for i, task in enumerate(s_tasks):
                    task.steps += 1
                    if bool(done_arr[i]) or int(floor_arr[i]) != task.start_floor or task.steps >= max_rollout_steps:
                        b_obs = task.env.observe()
                        dec = waiting[task.root_idx]
                        assert dec is not None
                        dec.scores[task.cand_idx, task.world_idx] = combat_branch_score(
                            task.env, b_obs, task.start_floor, task.start_act, task.start_room,
                            hp_weight, potion_weight,
                        )
                        dec.remaining -= 1
                        if dec.remaining == 0:
                            _resolve_decision(task.root_idx)
                    else:
                        survivors.append(task)
            active_branches = survivors + active_branches[bn:]

    elapsed = perf_counter() - t0
    stats = summarize_a20h(finished)
    stats['elapsed_sec'] = round(elapsed, 1)
    stats['decisions_searched'] = decisions_searched
    stats['decisions_changed'] = decisions_changed
    stats['branch_steps'] = total_branch_steps
    return finished, stats


def summarize_a20h(episodes: list[dict]) -> dict:
    n = len(episodes)
    floors = [e['floor'] for e in episodes]
    a1 = a2r = a2c = a3r = a3c = a4r = h_reach = h_win = 0
    ss_deaths = 0
    ss_hp_lost = []
    h_entry_hp = []
    h_turns = []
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
        if ep['act'] == 4 or (not ep.get('final_act', True) and ep['won']):
            a3c += 1
        if ep['act'] == 4:
            a4r += 1
            for r in path:
                if r['act'] == 4 and r.get('fought'):
                    if r.get('encounter') == 'Shield And Spear':
                        ss_hp_lost.append(r['hp_before'] - r['hp_after'])
                        if r.get('hp_after', 0) <= 0:
                            ss_deaths += 1
                    elif r.get('encounter') == 'The Heart':
                        h_reach += 1
                        h_entry_hp.append(r['hp_before'])
                        h_turns.append(r['turns'])
        if ep['won']:
            h_win += 1

    return {
        'episodes': n,
        'mean_floor': float(np.mean(floors)),
        'median_floor': float(np.median(floors)),
        'a1': a1 / n,
        'a2r': a2r / n,
        'a2c': a2c / n,
        'bwr': a2c / max(a2r, 1),
        'a3r': a3r / n,
        'a3c': a3c / n,
        'a4r': a4r / n,
        'a4_n': a4r,
        'ss_deaths': ss_deaths,
        'ss_hp_lost': float(np.mean(ss_hp_lost)) if ss_hp_lost else 0.0,
        'heart_reach': h_reach,
        'heart_entry_hp': float(np.mean(h_entry_hp)) if h_entry_hp else 0.0,
        'heart_turns': float(np.mean(h_turns)) if h_turns else 0.0,
        'heart_wins': h_win,
        'heart_win_rate': h_win / n,
        'heart_given_a4': h_win / max(a4r, 1),
    }


def _fmt_arm(label: str, s: dict) -> str:
    return (
        f"{label:22s} | fl={s['mean_floor']:5.2f} med={s['median_floor']:4.1f} | "
        f"a1={s['a1']*100:5.1f}% a2c={s['a2c']*100:5.1f}% (bwr={s['bwr']*100:4.1f}%) | "
        f"a3r={s['a3r']*100:5.1f}% a4r={s['a4r']*100:5.2f}% ({s['a4_n']:3d}) | "
        f"HEART={s['heart_win_rate']*100:5.2f}% ({s['heart_wins']:2d}, conv={s['heart_given_a4']*100:4.1f}%) | "
        f"S&S_dmg={s['ss_hp_lost']:4.1f} S&S_dead={s['ss_deaths']:2d} H_inHP={s['heart_entry_hp']:4.1f} | "
        f"{s['elapsed_sec']}s"
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--episodes', type=int, default=256)
    p.add_argument('--seed', type=int, default=200001)
    p.add_argument('--ascension', type=int, default=20)
    p.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--character', default='ironclad')
    p.add_argument('--stall-turns', type=int, default=20)
    p.add_argument('--search-mode', choices=('act4', 'act34_boss', 'all_boss', 'act234_boss_elite', 'all'),
                   default='act4', help='Which fights use K-world combat search')
    p.add_argument('--k-worlds', type=int, default=6, help='Paired reseeded worlds per candidate action')
    p.add_argument('--top-m', type=int, default=5, help='Max unique top-policy candidate actions to evaluate')
    p.add_argument('--skip-prob', type=float, default=0.95, help='Skip search when top-1 policy prob >= skip-prob')
    p.add_argument('--prior-coef', type=float, default=0.03, help='Tie-breaker weight on policy log-prob')
    p.add_argument('--hp-weight', type=float, default=1.5, help='Weight on remaining HP fraction when fight is won')
    p.add_argument('--potion-weight', type=float, default=0.15, help='Bonus per saved potion (0 on The Heart)')
    p.add_argument('--max-rollout-steps', type=int, default=120, help='Step cap per single-fight rollout')
    p.add_argument('--concurrent-roots', type=int, default=128)
    p.add_argument('--rollout-batch', type=int, default=2048)
    p.add_argument('--env-threads', type=int, default=16)
    p.add_argument('--reseed', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--compare-baseline', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--ema', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--device', default='auto')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = bool(args.bf16) and device.type == 'cuda'

    model, _, step = load_checkpoint(args.checkpoint, device, use_ema=args.ema)
    model.eval()
    print(
        f"Loaded {args.checkpoint} (step={step:,}) on {device} | A{args.ascension} final_act={args.final_act} "
        f"| mode={args.search_mode}, K={args.k_worlds}, top_m={args.top_m}, skip_p={args.skip_prob}, "
        f"reseed={args.reseed}, cpp_omp={hasattr(N, 'batch_observe')}",
        flush=True,
    )

    base_stats = None
    if args.compare_baseline:
        _, base_stats = run_eval_arm(
            model, device, use_bf16, args.episodes, args.seed, args.ascension, args.final_act,
            args.character, args.stall_turns, args.concurrent_roots, args.rollout_batch, args.env_threads,
            search_mode='none', k_worlds=0, top_m=1, skip_prob=1.0, prior_coef=0.0,
            hp_weight=args.hp_weight, potion_weight=args.potion_weight,
            max_rollout_steps=args.max_rollout_steps, reseed=False,
        )
        print(_fmt_arm("Baseline (Greedy)", base_stats), flush=True)

    _, search_stats = run_eval_arm(
        model, device, use_bf16, args.episodes, args.seed, args.ascension, args.final_act,
        args.character, args.stall_turns, args.concurrent_roots, args.rollout_batch, args.env_threads,
        search_mode=args.search_mode, k_worlds=args.k_worlds, top_m=args.top_m, skip_prob=args.skip_prob,
        prior_coef=args.prior_coef, hp_weight=args.hp_weight, potion_weight=args.potion_weight,
        max_rollout_steps=args.max_rollout_steps, reseed=args.reseed,
    )
    print(_fmt_arm(f"Search ({args.search_mode},K={args.k_worlds})", search_stats), flush=True)
    chg_pct = search_stats['decisions_changed'] / max(search_stats['decisions_searched'], 1) * 100.0
    print(
        f"Search stats: searched={search_stats['decisions_searched']:,} decisions, "
        f"changed={search_stats['decisions_changed']:,} ({chg_pct:.1f}%), "
        f"rollout_steps={search_stats['branch_steps']:,}",
        flush=True,
    )


if __name__ == '__main__':
    main()
