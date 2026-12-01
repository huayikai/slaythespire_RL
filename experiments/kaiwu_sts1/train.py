"""Independent Kaiwu-style STS1 training entry point."""

import argparse
from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sts_rl import native as N, run_seed

from sts1_ppo.train import Rollout, checkpoint, optimize, read_checkpoint, resolve_device, summarize, write_scalars

from .model import KaiwuPolicy
from .rewards import AlphaDefectEnv


MODEL = 'kaiwu_entity_attention'
LOCKED_CONFIG = ('seed', 'character', 'ascension', 'final_act', 'd_model', 'layers', 'heads',
                 'action_preview', 'practice_fraction', 'num_envs', 'max_episode_steps',
                 'gamma', 'gae_lambda', 'dual_gae', 'macro_gae_lambda')


def parse_args(argv):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--resume', type=Path)
    head, _ = pre.parse_known_args(argv)
    saved = read_checkpoint(head.resume) if head.resume else None
    p = argparse.ArgumentParser(description=__doc__, parents=[pre])
    p.add_argument('--out', required=True)
    p.add_argument('--total-steps', type=int, default=1_000_000)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--character', choices=[name.lower() for name in N.CHARACTERS], default='ironclad')
    p.add_argument('--ascension', type=int, choices=range(21), default=0)
    p.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--num-envs', type=int, default=32)
    p.add_argument('--env-threads', type=int, default=4)
    p.add_argument('--torch-threads', type=int, default=2)
    p.add_argument('--max-episode-steps', type=int, default=5000)
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--action-preview', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--practice-fraction', type=float, default=0.0)
    p.add_argument('--rollout-steps', type=int, default=256)
    p.add_argument('--minibatch', type=int, default=1024)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--lr', type=float, default=0.0003)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--dual-gae', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--macro-gae-lambda', type=float, default=0.95)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--target-kl', type=float, default=0.02)
    p.add_argument('--value-coef', type=float, default=0.5)
    p.add_argument('--entropy-coef', type=float, default=0.025)
    p.add_argument('--macro-entropy-coef', type=float, default=0.05)
    p.add_argument('--max-grad-norm', type=float, default=0.5)
    p.add_argument('--save-every', type=int, default=50)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--tensorboard', action=argparse.BooleanOptionalAction, default=True)
    if saved:
        if saved['config'].get('model') != MODEL or saved['format'] != 2:
            p.error('--resume needs a Kaiwu entity-attention checkpoint from this experiment')
        defaults = {key: value for key, value in saved['config'].items() if key not in ('resume', 'out')}
        p.set_defaults(**defaults)
    cfg = p.parse_args(argv)
    cfg.model = MODEL
    if saved:
        for key in LOCKED_CONFIG:
            if getattr(cfg, key) != saved['config'][key]:
                p.error(f'cannot change {key} when resuming')
        if cfg.total_steps <= saved['step']:
            p.error('--total-steps must exceed the saved step')
    positive = ('total_steps', 'num_envs', 'env_threads', 'torch_threads', 'max_episode_steps', 'd_model',
                'layers', 'heads', 'rollout_steps', 'minibatch', 'epochs', 'lr', 'clip', 'target_kl',
                'max_grad_norm', 'save_every', 'log_every')
    if any(not np.isfinite(getattr(cfg, key)) or getattr(cfg, key) <= 0 for key in positive):
        p.error('step counts, sizes, learning rate and clipping limits must be positive and finite')
    if cfg.d_model < 2 or cfg.d_model % cfg.heads:
        p.error('--d-model must be at least two and divisible by --heads')
    if not 0 <= cfg.practice_fraction < 1 or (cfg.practice_fraction and cfg.num_envs < 2):
        p.error('--practice-fraction requires [0, 1) and at least two environments when enabled')
    if any(not 0 <= value <= 1 for value in (cfg.gamma, cfg.gae_lambda, cfg.macro_gae_lambda)):
        p.error('discount and GAE coefficients must be in [0, 1]')
    if any(not np.isfinite(value) or value < 0 for value in (cfg.value_coef, cfg.entropy_coef, cfg.macro_entropy_coef)):
        p.error('value and entropy coefficients must be nonnegative and finite')
    cfg.resume = str(cfg.resume) if cfg.resume else None
    return cfg, saved


def main(argv=None):
    cfg, saved = parse_args(argv)
    device = resolve_device(cfg.device)
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    practice_slots = 0
    if cfg.practice_fraction:
        practice_slots = min(cfg.num_envs - 1, max(1, round(cfg.num_envs * cfg.practice_fraction)))
    model = KaiwuPolicy(cfg.d_model, cfg.layers, cfg.heads, cfg.action_preview, bool(practice_slots)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    step = update = episodes_total = 0
    recent = deque(maxlen=100)
    practice_recent = deque(maxlen=100)
    if saved:
        weights = saved['model'].copy()
        if saved['practice_value'] is not None:
            weights.update({f'practice_critic.{key}': value for key, value in saved['practice_value'].items()})
        model.load_state_dict(weights)
        optimizer.load_state_dict(saved['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = cfg.lr
        step, update, episodes_total = saved['step'], saved['update'], saved['episodes_total']
        recent.extend(saved['recent'])
        rng.bit_generator.state = saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device)

    env = AlphaDefectEnv(n=cfg.num_envs, ascension=cfg.ascension, threads=min(cfg.num_envs, cfg.env_threads),
                         max_steps=cfg.max_episode_steps, final_act=cfg.final_act, copy=False,
                         characters=cfg.character, practice_slots=practice_slots,
                         practice_boss_fraction=0.55 if practice_slots else None,
                         practice_act_weights=(0.181818, 0.309091, 0.509091, 0.0))
    obs, info = env.reset(seed=run_seed(cfg.seed, step) if saved else cfg.seed)
    mask = info['mask']
    batch = Rollout(cfg.rollout_steps, cfg.num_envs, cfg.action_preview, bool(practice_slots))
    out = Path(cfg.out)
    if cfg.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(cfg), indent=2), encoding='utf-8')
    print(f'{cfg.model} on {device}, {sum(p.numel() for p in model.parameters()):,} parameters', flush=True)
    board = SummaryWriter(str(out / 'tensorboard'), flush_secs=10) if cfg.tensorboard else nullcontext()
    with (out / 'metrics.jsonl').open('w', encoding='utf-8') as log, board as writer:
        while step < cfg.total_steps:
            start = perf_counter()
            obs, mask, last, episodes = batch.collect(env, model, obs, mask, device)
            sampled = perf_counter()
            stats = optimize(model, optimizer, batch, last, cfg, device, rng)
            step += batch.actions.size
            update += 1
            for ep in episodes:
                if ep.get('practice'):
                    practice_recent.append((bool(ep['won']), bool(ep['truncated'])))
                else:
                    episodes_total += 1
                    summary = {key: ep[key] for key in ('act', 'floor', 'won', 'final_act', 'truncated', 'return', 'length')}
                    summary['path'] = [room for room in ep['path'] if room['room'] == 'BOSS']
                    recent.append(summary)
            train_stats = summarize(recent)
            train_stats['episodes_total'] = episodes_total
            stats['learning_rate'] = optimizer.param_groups[0]['lr']
            speed = {'steps_per_second': batch.actions.size / (perf_counter() - start),
                     'rollout_steps_per_second': batch.actions.size / (sampled - start)}
            row = {'step': step, 'update': update, **speed, 'train': train_stats, **stats}
            if practice_slots:
                finished = [won for won, truncated in practice_recent if not truncated]
                row['practice'] = {'episodes': len(practice_recent), 'step_share': float(batch.practice.mean()),
                                   'win_rate': sum(finished) / len(finished) if finished else None}
            final = step >= cfg.total_steps
            if final or update % cfg.save_every == 0:
                checkpoint(out / 'latest.pt', model, optimizer, cfg, step, update, rng, device, recent, episodes_total)
            line = json.dumps(row, allow_nan=False)
            log.write(line + '\n')
            log.flush()
            if writer is not None:
                write_scalars(writer, 'train', train_stats, step)
                write_scalars(writer, 'ppo', stats, step)
                write_scalars(writer, 'speed', speed, step)
                if practice_slots:
                    write_scalars(writer, 'practice', row['practice'], step)
            if final or update == 1 or update % cfg.log_every == 0:
                print(line, flush=True)


if __name__ == '__main__':
    main()
