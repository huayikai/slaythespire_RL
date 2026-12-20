"""Paired Stage 11 A20H evaluation. Re-run the same command to resume completed blocks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from sts_rl import native, run_seed
from sts1_ppo.model import policy_action_mask
from sts1_ppo.train import load_checkpoint, read_checkpoint
from .train import make_env


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    tmp.replace(path)


def record(ep):
    path = [r for r in ep['path'] if r['fought']]
    bosses = [r for r in path if r['room'] == 'BOSS']
    ss = next((r for r in path if r['encounter'] == 'Shield And Spear'), None)
    heart = next((r for r in bosses if r['encounter'] == 'The Heart'), None)
    offers = ep['card_offers']
    return dict(
        a1=ep['act'] >= 2, a2=ep['act'] >= 3,
        a3_boss=any(r['act'] == 3 for r in bosses),
        a3_second=sum(r['act'] == 3 for r in bosses) >= 2,
        a4=ep['act'] == 4, heart=heart is not None,
        win=bool(ep['won'] and ep['act'] == 4), floor=int(ep['floor']),
        ss_loss=ss['hp_before'] - ss['hp_after'] if ss else None,
        heart_hp=heart['hp_before'] if heart else None,
        turns=heart['turns'] if heart else None,
        stalled=bool(ep.get('stalled')), truncated=bool(ep['truncated']),
        deck=len(ep['deck']), offered=len(offers), skipped=sum(not x['picked'] for x in offers),
    )


@torch.inference_mode()
def play(model, cfg, args, start, n):
    env = make_env(cfg, n, training=False)
    obs, info = env.reset(seed=args.seed + start)
    initial = [hashlib.sha256(row.tobytes()).hexdigest() for row in obs]
    results = [None] * n
    active = np.ones(n, dtype=bool)
    t = perf_counter()
    for k in range(cfg.max_episode_steps):
        mask = policy_action_mask(obs, info['mask']).astype(bool)
        count = mask.sum(1)
        if np.any(count[active] == 0):
            raise RuntimeError('No valid action in an active game')
        actions = mask.argmax(1)
        sel = active & (count > 1)
        if sel.any():
            m = torch.as_tensor(mask[sel], device=args.device)
            x = torch.as_tensor(obs[sel], device=args.device)
            preview = torch.as_tensor(env.action_previews()[sel], device=args.device)
            logits, _ = model(x, m, preview)
            actions[sel] = logits.float().masked_fill(~m, -torch.inf).argmax(1).cpu().numpy()
        obs, _, _, _, info = env.step(actions)
        for ep in info['episodes']:
            i = ep['slot']
            if not active[i]:
                continue
            if ep['seed'] != run_seed(args.seed + start, i) or ep.get('practice') or ep.get('start_thin') or ep.get('start_cards'):
                raise RuntimeError('Unexpected start or seed')
            results[i] = dict(seed=str(ep['seed']), initial=initial[i], **record(ep))
            active[i] = False
        if not active.any():
            return results
        if (k+1) % 250 == 0:
            print(f'  step {k+1}, completed {n-active.sum()}/{n}, {perf_counter()-t:.1f}s', flush=True)
    raise RuntimeError('Unfinished slots at cap')


def paired(rows, metric):
    n = len(rows)
    both = sum(x['40m'][metric] and x['150m'][metric] for x in rows)
    a = sum(x['40m'][metric] for x in rows)
    b = sum(x['150m'][metric] for x in rows)
    disc = a+b-2*both
    tail = sum(math.comb(disc, k) for k in range(min(a,b)-both+1))
    return dict(n=n, count_40m=a, count_150m=b, pct_40m=100*a/n, pct_150m=100*b/n,
                delta_pp=100*(b-a)/n, both=both, only_40m=a-both, only_150m=b-both,
                neither=n-a-b+both, mcnemar_exact_p=min(1., 2*tail / (1 << disc)))


def summarize(rows):
    stats = {k: paired(rows, k) for k in ('win','heart','a4','a3_second','a3_boss','a2','a1','truncated','stalled')}
    for arm in ('40m','150m'):
        group = [r[arm] for r in rows]
        def avg(key, cond=None):
            xs = [x[key] for x in group if x[key] is not None and (not cond or x[cond])]
            return mean(xs) if xs else None
        stats[arm] = dict(mean_floor=avg('floor'), deck=avg('deck'), deck_a4=avg('deck','a4'),
                          ss_loss=avg('ss_loss'), heart_hp=avg('heart_hp'),
                          win_given_heart=avg('win','heart'), win_given_a4=avg('win','a4'),
                          offers=sum(x['offered'] for x in group), skips=sum(x['skipped'] for x in group))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs_a20'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=2048)
    p.add_argument('--seed', type=int, default=6100011)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--env-threads', type=int, default=8)
    args = p.parse_args()
    if min(args.episodes, args.batch, args.threads, args.env_threads) < 1:
        p.error('Counts must be positive')
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith('cuda'):
        torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    models = {}
    meta = dict(seed=args.seed, n=args.episodes, batch=args.batch, device=args.device,
                dtype='float32', torch=torch.__version__, env=digest(native.__file__),
                script=digest(__file__), threads=args.threads, env_threads=args.env_threads)
    for label, suffix, expected in [('40m','',40108032), ('150m','_150m',150077440)]:
        path = args.root / ('kaiwu6L_a20h_stage11_act4_chain'+suffix) / 'latest.pt'
        if not read_checkpoint(path).get('ema'):
            raise ValueError(f'Missing EMA in {path}')
        model, cfg, step = load_checkpoint(path, torch.device(args.device), use_ema=True)
        if step != expected or (cfg.character, cfg.ascension, cfg.final_act, cfg.eval_stall_turns, cfg.max_episode_steps) != ('ironclad',20,True,20,5000):
            raise ValueError(f'Unexpected checkpoint or evaluation config in {path}')
        cfg.env_threads = args.env_threads
        model._use_packed = False
        models[label] = (model.eval(), cfg)
        meta[label] = dict(sha256=digest(path), step=step)
    manifest = args.out / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf8')) != meta:
            raise RuntimeError('Run settings changed. Use a new output directory.')
    else:
        save(manifest, meta)
    rows = []
    seen = set()
    t = perf_counter()
    for start in range(0, args.episodes, args.batch):
        n = min(args.batch, args.episodes-start)
        arms = {}
        for label, (model, cfg) in models.items():
            block = args.out / f'{start:05d}_{label}.json'
            if not block.exists():
                print(f'{label} | games {start+1}-{start+n} | {args.device} EMA FP32', flush=True)
                save(block, play(model, cfg, args, start, n))
            arms[label] = json.loads(block.read_text(encoding='utf8'))
            if len(arms[label]) != n:
                raise ValueError(f'Partial block {block}')
        for i,(x,y) in enumerate(zip(arms['40m'],arms['150m'])):
            seed = str(run_seed(args.seed+start, i))
            if seed in seen or not (seed == x['seed'] == y['seed']) or x['initial'] != y['initial']:
                raise RuntimeError(f'Pair mismatch at index {start+i}')
            seen.add(seed)
            rows.append(dict(seed=seed, **{'40m': x, '150m': y}))
        result = summarize(rows)
        result['complete'] = len(rows) == args.episodes
        save(args.out / 'summary.json', result)
        print(f'{len(rows)}/{args.episodes} pairs | {perf_counter()-t:.1f}s |', result['win'], flush=True)
    tmp = args.out / 'pairs.tmp'
    with tmp.open('w', encoding='utf8') as fp:
        for row in rows:
            fp.write(json.dumps(row, allow_nan=False)+'\n')
    tmp.replace(args.out / 'pairs.jsonl')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
