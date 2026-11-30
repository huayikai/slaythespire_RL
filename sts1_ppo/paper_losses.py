"""Learner targets for AlphaDefect's value and combat readouts."""

import numpy as np
import torch
from torch.nn import functional as F

from sts_rl import native as N

from .model import BATTLE_COL, LAYOUT
from .paper_model import FUTURE_HORIZON


SMOKE_BOMB = N.POTION_NAMES.index('Smoke Bomb') + 1


def enemy_fraction(obs):
    offset, rows, width = LAYOUT['monsters']
    enemies = obs[..., offset:offset + rows * width].reshape(*obs.shape[:-1], rows, width)
    alive = (enemies[..., 0] > 0) & (enemies[..., 4] == 0)
    hp = (enemies[..., 1].clip(0, None) * alive).sum(-1)
    max_hp = (enemies[..., 2] * alive).sum(-1)
    return hp / np.maximum(max_hp, 1)


def record_combat_step(batch, t, obs, final_obs, won):
    prev = batch.obs[t]
    ended = batch.term[t] | batch.trunc[t]
    after = np.where(ended[:, None], final_obs, obs)
    battle = prev[:, BATTLE_COL] != 0
    left = battle & ((after[:, BATTLE_COL] == 0) | ended | (after[:, 3] != prev[:, 3]))
    lost = batch.term[t] & ~won.astype(bool)
    action = batch.actions[t]
    potion = (action >= N.ACT_POTION) & (action < N.ACT_DISCARD)
    slot = ((action - N.ACT_POTION) // 5).clip(0, 4)
    escaped = potion & (prev[np.arange(len(slot)), 17 + slot] == SMOKE_BOMB)
    result = np.where(left, np.where(lost, -1, 1), 0)
    batch.fight_result[t] = np.where(battle & (batch.trunc[t] | escaped), 2, result)
    batch.after_hp[t] = after[:, 0].clip(0, None)
    batch.after_enemy[t] = enemy_fraction(after)


def compute_labels(batch, last, with_future):
    steps, count = batch.actions.shape
    battle = batch.obs[..., BATTLE_COL].astype(bool)
    hp = batch.obs[..., 0]
    max_hp = batch.obs[..., 1].clip(1, None)
    aux = np.zeros((steps, count, 3), dtype=np.float32)
    future = np.zeros((steps, count, 6), dtype=np.float32) if with_future else None
    end = np.full(count, steps, dtype=np.int64)
    slots = np.arange(count)
    if with_future:
        before_enemy = enemy_fraction(batch.obs)
        values = np.concatenate((batch.values, last[None]), axis=0)
        reward = np.concatenate((np.zeros((1, count)), np.cumsum(batch.rewards, axis=0)), axis=0)
    for t in range(steps - 1, -1, -1):
        end[~battle[t]] = steps
        end[batch.fight_result[t] != 0] = t
        found = end < steps
        bound = np.minimum(end, steps - 1)
        outcome = batch.fight_result[bound, slots]
        valid = battle[t] & found & (np.abs(outcome) == 1)
        aux[t, :, 0] = valid
        aux[t, :, 1] = outcome == 1
        aux[t, :, 2] = np.clip((hp[t] - batch.after_hp[bound, slots]) / max_hp[t], -1, 1)
        if with_future:
            stop = np.minimum(end, t + FUTURE_HORIZON - 1)
            covered = stop < steps
            stop = np.minimum(stop, steps - 1)
            result = batch.fight_result[stop, slots]
            future[t, :, 0] = battle[t] & covered & (result != 2)
            boot = np.where(batch.term[stop, slots], 0, values[stop + 1, slots])
            future[t, :, 1] = reward[stop + 1, slots] - reward[t] + boot - batch.values[t]
            future[t, :, 2] = (batch.after_hp[stop, slots] - hp[t]) / max_hp[t]
            left = np.where(result == 1, 0, batch.after_enemy[stop, slots])
            left = np.where(result == -1, before_enemy[stop, slots], left)
            future[t, :, 3] = left - before_enemy[t]
            future[t, :, 4] = result == 1
            future[t, :, 5] = result == -1
    return aux, future


def paper_losses(model, output, action, target, aux, future):
    _, _, hl, outcome, readout, (row, candidate) = output
    # Gaussian mass per value bin, clipped to the published support.
    edges = model.hl_edges
    center = target.clamp(edges[0], edges[-1])
    sigma = 0.75 * (edges[1] - edges[0])
    cdf = torch.special.ndtr((edges - center[:, None]) / sigma)
    bins = cdf.diff(dim=1)
    bins = bins / bins.sum(1, keepdim=True).clamp_min(1e-8)
    hl_loss = -(F.log_softmax(hl, dim=1) * bins).sum(1).mean()
    win_loss = F.binary_cross_entropy_with_logits(outcome[:, 0], aux[:, 1], reduction='none')
    hp_loss = (outcome[:, 1] - aux[:, 2]).square()
    outcome_loss = ((win_loss + 4 * hp_loss) * aux[:, 0]).sum() / aux[:, 0].sum().clamp_min(1)
    future_loss = hl_loss.new_zeros(())
    if future is not None:
        chosen = candidate == action[row]
        labels = future[row[chosen]]
        valid = labels[:, :1]
        y = labels[:, 1:]
        count = valid.sum().clamp_min(1)
        with torch.no_grad():
            center = (y * valid).sum(0) / count
            std = (((y - center).square() * valid).sum(0) / count).sqrt().clamp_min(1e-3)
            model.future_target_std.add_(0.01 * (count > 16) * (std - model.future_target_std))
        error = ((readout[chosen] - y) / model.future_target_std).square().mean(1)
        future_loss = (error * valid[:, 0]).sum() / count
    return hl_loss, outcome_loss, future_loss
