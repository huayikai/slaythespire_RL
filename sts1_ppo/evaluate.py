"""Evaluate a training checkpoint on a fixed set of greedy runs."""

import argparse
import json

import torch

from .train import evaluate, load_checkpoint, resolve_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint')
    p.add_argument('--device', default='auto')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--ascension', type=int, choices=range(21))
    p.add_argument('--ema', action=argparse.BooleanOptionalAction, default=True,
                   help='Use EMA weights when stored in the checkpoint')
    args = p.parse_args()
    if args.episodes <= 0:
        p.error('--episodes must be positive')
    device = resolve_device(args.device)
    model, cfg, step = load_checkpoint(args.checkpoint, device, use_ema=args.ema)
    torch.set_num_threads(cfg.torch_threads)
    if args.ascension is not None:
        cfg.ascension = args.ascension
    seed = cfg.eval_seed if args.seed is None else args.seed
    results = evaluate(model, cfg, args.episodes, seed, device)
    print(json.dumps({'step': step, 'ascension': cfg.ascension, 'seed': seed, 'model': cfg.model, **results}, indent=2))


if __name__ == '__main__':
    main()
