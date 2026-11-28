"""Synchronous clipped PPO using the batched C++ environment."""

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from sts_rl import StsVecEnv, RewardConfig, native as N
from .model import build_model, distribution, env_signature


def as_tensor(x, device):
    return torch.as_tensor(x, device=device)


def compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    next_values = np.where(terminated, 0.0, next_values)
    deltas = rewards + gamma * next_values - values
    keep = ~(terminated | truncated)
    advantages = np.empty_like(values)
    carry = np.zeros(values.shape[1], dtype=np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        carry = deltas[t] + gamma * lam * keep[t] * carry
        advantages[t] = carry
    return advantages, advantages + values


class Rollout:
    def __init__(self, steps, n):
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

    @torch.no_grad()
    def collect(self, env, model, obs, mask, device):
        episodes = []
        model.eval()
        for t in range(len(self.obs)):
            # copy=False lets native buffers be reused. Snapshot before env.step().
            self.obs[t] = obs
            self.masks[t] = mask
            mask_t = as_tensor(self.masks[t], device)
            logits, values = model(as_tensor(self.obs[t], device), mask_t)
            dist = distribution(logits, mask_t)
            action = dist.sample()
            self.actions[t] = action.cpu().numpy()
            self.logps[t] = dist.log_prob(action).cpu().numpy()
            self.values[t] = values.cpu().numpy()
            obs, reward, term, trunc, info = env.step(self.actions[t])
            self.rewards[t], self.term[t], self.trunc[t] = reward, term, trunc
            if trunc.any():
                final = as_tensor(info['final_obs'][trunc], device)
                self.trunc_values[t, trunc] = model.value(final).cpu().numpy()
            mask = info['mask']
            episodes.extend(info['episodes'])
        return obs, mask, model.value(as_tensor(obs, device)).cpu().numpy(), episodes

    def targets(self, last, gamma, lam):
        next_values = np.concatenate((self.values[1:], last[None]), axis=0)
        next_values[self.trunc] = self.trunc_values[self.trunc]
        return compute_gae(self.rewards, self.values, next_values, self.term, self.trunc, gamma, lam)


def optimize(model, optimizer, batch, last, cfg, device, rng):
    advantage, returns = batch.targets(last, cfg.gamma, cfg.gae_lambda)
    advantage = (advantage - advantage.mean()) / max(float(advantage.std()), 1e-8)
    total = batch.actions.size
    arrays = (batch.obs.reshape(total, N.OBS_SIZE), batch.masks.reshape(total, N.N_ACTIONS),
              batch.actions.ravel(), batch.logps.ravel(), advantage.ravel(), returns.ravel())
    sums = np.zeros(7, dtype=np.float64)
    samples = 0
    model.train()
    for _ in range(cfg.epochs):
        order = rng.permutation(total)
        for start in range(0, total, cfg.minibatch):
            idx = order[start:start + cfg.minibatch]
            obs, mask, action, old_logp, adv, target = (as_tensor(x[idx], device) for x in arrays)
            logits, value = model(obs, mask)
            dist = distribution(logits, mask)
            log_ratio = dist.log_prob(action) - old_logp
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)
            policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
            value_loss = F.mse_loss(value, target)
            entropy = dist.entropy().mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1.0 - log_ratio).mean()
                clipfrac = ((ratio - 1.0).abs() > cfg.clip).float().mean()
                metrics = torch.stack((loss, policy_loss, value_loss, entropy, kl, clipfrac, grad_norm))
            sums += metrics.cpu().numpy() * len(idx)
            samples += len(idx)
    names = ('total_loss', 'policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'grad_norm')
    stats = dict(zip(names, (sums / samples).tolist()))
    var = float(returns.var())
    stats['explained_variance'] = 1.0 - float((returns - batch.values).var()) / var if var > 1e-8 else None
    return stats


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
    for start in range(0, episodes, cfg.num_envs):
        n = min(cfg.num_envs, episodes - start)
        env = make_env(cfg, n)
        obs, info = env.reset(seed=seed + start)
        outcomes = [None] * n
        pending = n
        while pending:
            mask = as_tensor(info['mask'], device).bool()
            logits, _ = model(as_tensor(obs, device), mask)
            actions = logits.masked_fill(~mask, -torch.inf).argmax(dim=1).cpu().numpy()
            obs, _, _, _, info = env.step(actions)
            for ep in info['episodes']:
                slot = ep['slot']
                if outcomes[slot] is None:
                    outcomes[slot] = ep
                    pending -= 1
        result.extend(outcomes)
    return summarize(result)


def make_env(cfg, n):
    return StsVecEnv(n=n, ascension=cfg.ascension, threads=min(n, cfg.env_threads),
                     max_steps=cfg.max_episode_steps, reward=RewardConfig(**cfg.reward),
                     final_act=cfg.final_act, record=True, copy=False, characters=cfg.character)


def model_from_config(cfg):
    return build_model(cfg.model, cfg.d_model, cfg.layers, cfg.heads, cfg.content_prior)


def checkpoint(path, model, cfg, step):
    pending = path.with_suffix('.tmp')
    torch.save({'format': 1, 'env_signature': env_signature(), 'config': vars(cfg), 'step': step,
                'model': model.state_dict()}, pending)
    pending.replace(path)


def load_checkpoint(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['format'] != 1 or state['env_signature'] != env_signature():
        raise ValueError('Checkpoint format or native observation/action vocabulary differs')
    cfg = argparse.Namespace(**state['config'])
    model = model_from_config(cfg)
    model.load_state_dict(state['model'])
    return model.to(device), cfg, state['step']


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--model', choices=('entity', 'mlp'), default='entity')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--character', choices=('ironclad', 'silent', 'defect', 'watcher'), default='ironclad')
    p.add_argument('--ascension', type=int, choices=range(21), default=0, metavar='0..20')
    p.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--reward', default='{}', help='JSON mapping of RewardConfig overrides')
    p.add_argument('--num-envs', type=int, default=64)
    p.add_argument('--env-threads', type=int, default=4)
    p.add_argument('--torch-threads', type=int, default=2)
    p.add_argument('--rollout-steps', type=int, default=128)
    p.add_argument('--max-episode-steps', type=int, default=3000)
    p.add_argument('--total-steps', type=int, default=1_000_000)
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--content-prior', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--entropy-coef', type=float, default=0.01)
    p.add_argument('--value-coef', type=float, default=0.5)
    p.add_argument('--max-grad-norm', type=float, default=0.5)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--eval-every', type=int, default=50, help='Updates between evaluations; 0 evaluates only at end')
    p.add_argument('--eval-episodes', type=int, default=32, help='0 disables evaluation')
    p.add_argument('--eval-seed', type=int, default=200001)
    cfg = p.parse_args(argv)
    for name in ('num_envs', 'env_threads', 'torch_threads', 'rollout_steps', 'max_episode_steps',
                 'total_steps', 'd_model', 'layers', 'heads', 'epochs', 'minibatch', 'log_every', 'save_every'):
        if getattr(cfg, name) < 1:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if cfg.model == 'entity' and cfg.d_model % cfg.heads:
        p.error('--d-model must be divisible by --heads')
    if not (0 <= cfg.gamma <= 1 and 0 <= cfg.gae_lambda <= 1 and 0 < cfg.clip < 1):
        p.error('gamma and gae-lambda must be in [0, 1], and clip in (0, 1)')
    for name, minimum, inclusive in (('lr', 0, False), ('max_grad_norm', 0, False),
                                     ('entropy_coef', 0, True), ('value_coef', 0, True)):
        value = getattr(cfg, name)
        if not np.isfinite(value) or value < minimum or (not inclusive and value == minimum):
            p.error(f'Invalid --{name.replace("_", "-")}')
    if min(cfg.eval_episodes, cfg.eval_every) < 0 or (cfg.eval_episodes and cfg.seed == cfg.eval_seed):
        p.error('evaluation settings must be nonnegative and use a distinct seed')
    try:
        overrides = json.loads(cfg.reward)
        if not isinstance(overrides, dict) or any(type(v) not in (int, float) or not np.isfinite(v) for v in overrides.values()):
            raise ValueError('expected an object with finite numeric values')
        cfg.reward = RewardConfig(**overrides).to_dict()
    except (TypeError, ValueError) as exc:
        p.error(f'--reward: {exc}')
    return cfg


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
    cfg = parse_args(argv)
    from torch.utils.tensorboard import SummaryWriter

    device = resolve_device(cfg.device)
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = model_from_config(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(cfg), indent=2), encoding='utf-8')
    env = make_env(cfg, cfg.num_envs)
    obs, info = env.reset(seed=cfg.seed)
    mask = info['mask']
    batch = Rollout(cfg.rollout_steps, cfg.num_envs)
    recent = deque(maxlen=100)
    step = 0
    update = 0
    episodes_total = 0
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
            episodes_total += len(episodes)
            recent.extend(episodes)
            final = step >= cfg.total_steps
            elapsed = perf_counter() - start
            speed = {'steps_per_second': batch.actions.size / elapsed,
                     'rollout_steps_per_second': batch.actions.size / (sampled - start)}
            stats['learning_rate'] = optimizer.param_groups[0]['lr']
            train_stats = summarize(recent)
            train_stats['episodes_total'] = episodes_total
            row = {'step': step, 'update': update, **speed, 'train': train_stats, **stats}
            if final or update % cfg.save_every == 0:
                checkpoint(out / 'latest.pt', model, cfg, step)
            if cfg.eval_episodes and (final or (cfg.eval_every and update % cfg.eval_every == 0)):
                row['eval'] = evaluate(model, cfg, cfg.eval_episodes, cfg.eval_seed, device)
            line = json.dumps(row, allow_nan=False)
            log.write(line + '\n')
            log.flush()
            write_scalars(writer, 'ppo', stats, step)
            write_scalars(writer, 'speed', speed, step)
            write_scalars(writer, 'train', train_stats, step)
            if 'eval' in row:
                write_scalars(writer, 'eval', row['eval'], step)
            if update == 1 or final or update % cfg.log_every == 0 or 'eval' in row:
                print(line, flush=True)


if __name__ == '__main__':
    main()
