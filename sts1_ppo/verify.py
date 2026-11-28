"""Focused checks for action references, public features and PPO rollouts."""

import numpy as np
import torch

from sts_rl import StsVecEnv, native as N
from sts_rl.vec import random_actions
from .model import LAYOUT, EntityPolicy, distribution, public_map
from .train import Rollout, compute_gae, summarize


def check_action_references(model):
    d = model.no_reference.numel()
    no_ref = model.no_reference.detach()
    state = torch.zeros(2, d)
    enemy = torch.arange(11, 16).float()[None, :, None].expand(2, -1, d)
    hand = torch.arange(21, 31).float()[None, :, None].expand(2, -1, d)
    pots = torch.arange(41, 46).float()[None, :, None].expand(2, -1, d)
    choices = torch.arange(61, 61 + N.N_CHOICES).float()[None, :, None].expand(2, -1, d)
    needs_target = torch.zeros(2, 10, dtype=torch.bool)
    needs_target[:, 1] = True
    ids = torch.zeros(2, 5, dtype=torch.long)
    ids[:, 0] = N.POTION_NAMES.index('Fire Potion') + 1
    source, target = model.candidate_references(state, torch.tensor([True, False]),
                                               (enemy, hand, pots, choices, needs_target, ids))
    assert source.shape == target.shape == (2, N.N_ACTIONS, d)
    torch.testing.assert_close(target[0, N.ACT_PLAY], no_ref)
    torch.testing.assert_close(source[0, N.ACT_PLAY + 5], hand[0, 1])
    torch.testing.assert_close(target[0, N.ACT_PLAY + 5], enemy[0, 0])
    torch.testing.assert_close(target[0, N.ACT_PLAY + 7], enemy[0, 2])
    torch.testing.assert_close(source[0, N.ACT_POTION], pots[0, 0])
    torch.testing.assert_close(target[0, N.ACT_POTION], enemy[0, 0])
    torch.testing.assert_close(target[1, N.ACT_POTION], no_ref)
    torch.testing.assert_close(source[0, N.ACT_DISCARD + 2], pots[0, 2])
    torch.testing.assert_close(source[0, N.ACT_CHOOSE + 63], choices[0, 63])
    torch.testing.assert_close(source[0, N.ACT_END_TURN], no_ref)
    torch.testing.assert_close(target[0, N.ACT_CONFIRM], no_ref)


def check_gae():
    rewards = np.array([[1, 1], [2, 2], [3, 3]], dtype=np.float32)
    values = np.zeros_like(rewards)
    next_values = np.array([[0, 0], [10, 10], [7, 7]], dtype=np.float32)
    term = np.array([[0, 0], [0, 1], [0, 0]], dtype=np.bool_)
    trunc = np.array([[0, 0], [1, 0], [0, 0]], dtype=np.bool_)
    advantages, returns = compute_gae(rewards, values, next_values, term, trunc, 0.5, 1.0)
    np.testing.assert_allclose(advantages, [[4.5, 2], [7, 2], [6.5, 6.5]])
    np.testing.assert_array_equal(advantages, returns)


def check_episode_metrics():
    def episode(act, floor, won=False, final_act=True, truncated=False, boss_hp=None):
        path = [] if boss_hp is None else [{'room': 'BOSS', 'act': act, 'fought': True, 'hp_after': boss_hp}]
        return {'act': act, 'floor': floor, 'won': won, 'final_act': final_act, 'truncated': truncated,
                'path': path, 'return': 0, 'length': 40}

    stats = summarize([
        episode(1, 16, truncated=True, boss_hp=10),  # Boss down, still on the reward screen
        episode(2, 33, boss_hp=0),
        episode(3, 51, truncated=True, boss_hp=20),  # A20 first boss down, second required
        episode(3, 52, won=True),  # No keys with the Heart enabled
        episode(4, 54),
        episode(4, 55, won=True),
    ])
    assert stats['act1_clear_rate'] == 1.0
    assert stats['act2_clear_rate'] == 4 / 6
    assert stats['act3_clear_rate'] == 0.5
    assert stats['act2_boss_reach_rate'] == 5 / 6
    assert stats['heart_win_rate'] == stats['final_clear_rate'] == 1 / 6
    assert stats['max_floor'] == 55 and stats['median_floor'] == 51.5
    assert summarize([episode(3, 52, won=True, final_act=False)])['final_clear_rate'] == 1.0


def check_rollout(model):
    env = StsVecEnv(n=4, threads=1, max_steps=13, copy=False)
    obs, info = env.reset(seed=42)
    batch = Rollout(20, env.n)
    _, _, last, episodes = batch.collect(env, model, obs, info['mask'], torch.device('cpu'))
    assert any(ep['truncated'] for ep in episodes)
    assert batch.masks[np.arange(20)[:, None], np.arange(env.n), batch.actions].all()
    assert np.isfinite(last).all() and np.isfinite(batch.targets(last, 0.99, 0.95)[0]).all()
    obs = torch.from_numpy(batch.obs.reshape(-1, N.OBS_SIZE))
    mask = torch.from_numpy(batch.masks.reshape(-1, N.N_ACTIONS))
    model.train()
    with torch.no_grad():
        logits, _ = model(obs, mask)
    dist = distribution(logits, mask)
    torch.testing.assert_close(dist.log_prob(torch.from_numpy(batch.actions.ravel())),
                               torch.from_numpy(batch.logps.ravel()), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def check_public_and_rollouts(model):
    env = StsVecEnv(n=8, threads=1, ascension=20, max_steps=400, copy=False)
    obs, info = env.reset(seed=42)
    x = torch.from_numpy(obs.copy())
    start, _, _ = LAYOUT['map']
    _, edges = public_map(x)
    assert edges[:, -1].max() == 8
    assert edges[:, :-1].max() <= 7
    other = x.clone()
    other[:, 30] = 1000000
    other[:, start + 14 * 7 * 2 + 1:start + 15 * 7 * 2:2] = -2147483648
    mask = torch.from_numpy(info['mask'].copy()).bool()
    torch.testing.assert_close(model(x, mask), model(other, mask))
    rng = np.random.default_rng(381)
    seen = set()
    for _ in range(300):
        x = torch.from_numpy(obs)
        mask = torch.from_numpy(info['mask']).bool()
        logits, values = model(x, mask)
        assert torch.isfinite(logits).all() and torch.isfinite(values).all()
        seen.update(map(int, obs[:, 6]))
        obs, _, _, _, info = env.step(random_actions(info['mask'], rng))
    names = {N.SCREEN_NAMES[i] for i in seen}
    assert {'BATTLE', 'EVENT', 'MAP', 'REWARDS'}.issubset(names)
    return ', '.join(sorted(names))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = EntityPolicy(d=32, layers=1, heads=4).eval()
    check_action_references(model)
    check_gae()
    check_episode_metrics()
    check_rollout(model)
    model.eval()
    screens = check_public_and_rollouts(model)
    print(f'PASS: candidate references, GAE, episode metrics, rollout log probabilities, A20 observations ({screens})')


if __name__ == '__main__':
    main()
