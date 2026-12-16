"""Learner targets for AlphaDefect's value, fight-end centering, and combat readouts."""

import numpy as np
import torch
from torch.nn import functional as F

from sts_rl import native as N

from .model import BATTLE_COL, LAYOUT
from .paper_model import FUTURE_HORIZON


SMOKE_BOMB = N.POTION_NAMES.index('Smoke Bomb') + 1
ACT_COL = LAYOUT['global'][0] + 4
FLOOR_COL = LAYOUT['global'][0] + 3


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
    left = battle & ((after[:, BATTLE_COL] == 0) | ended | (after[:, FLOOR_COL] != prev[:, FLOOR_COL]))
    lost = batch.term[t] & ~won.astype(bool)
    action = batch.actions[t]
    potion = (action >= N.ACT_POTION) & (action < N.ACT_DISCARD)
    slot = ((action - N.ACT_POTION) // 5).clip(0, 4)
    escaped = potion & (prev[np.arange(len(slot)), 17 + slot] == SMOKE_BOMB)
    result = np.where(left, np.where(lost, -1, 1), 0)
    batch.fight_result[t] = np.where(battle & (batch.trunc[t] | escaped), 2, result)
    batch.after_hp[t] = after[:, 0].clip(0, None)
    batch.after_enemy[t] = enemy_fraction(after)


def outcome_labels(obs, result, after_hp):
    valid = (obs[..., BATTLE_COL] != 0) & (np.abs(result) == 1)
    won = np.broadcast_to(result == 1, valid.shape)
    hp_loss = (obs[..., 0] - after_hp) / obs[..., 1].clip(1, None)
    return np.stack((valid, won, hp_loss.clip(-1, 1)), axis=-1)


def fight_end_center(obs, advantages, returns, term, trunc, combat_cut, gamma_lam, practice=None, min_n=16):
    """Per-act mean centering of fight-end advantages (AlphaDefect combat_fight_center).

    Removes systematic offset between combat_value and macro_value at fight end without adding variance.
    """
    steps, count = advantages.shape
    battle = obs[..., BATTLE_COL].astype(bool)
    acts = obs[..., ACT_COL].astype(np.int32)
    spans = []
    for slot in range(count):
        t = 0
        while t < steps:
            if not battle[t, slot] or (practice is not None and practice[t, slot]):
                t += 1
                continue
            start = t
            while t + 1 < steps and battle[t + 1, slot] and not (
                term[t, slot] or trunc[t, slot] or combat_cut[t, slot]
                or (practice is not None and practice[t + 1, slot])
            ):
                t += 1
            last = t
            # Center only WON fights that transition to out-of-combat inside this rollout
            # (never deaths where next value is exact 0.0, and never rollout-clipped fights).
            won_inside = (last + 1 < steps and not battle[last + 1, slot]) and not term[last, slot]
            if won_inside and not trunc[last, slot]:
                spans.append((slot, start, last, int(acts[start, slot])))
            t = last + 1
    by_act = {}
    for slot, start, last, act in spans:
        by_act.setdefault(act, []).append(float(advantages[last, slot]))
    means = {act: float(np.mean(vals)) for act, vals in by_act.items() if len(vals) >= min_n}
    for slot, start, last, act in spans:
        mean = means.get(act)
        if mean is None:
            continue
        weights = (gamma_lam ** np.arange(last - start, -1, -1, dtype=np.float32)) * mean
        # Center policy advantages ONLY; NEVER subtract from `returns` (value targets),
        # otherwise combat_value decouples from macro_value and drifts deeply negative!
        advantages[start:last + 1, slot] -= weights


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
        aux[t] = outcome_labels(batch.obs[t], np.where(found, outcome, 0), batch.after_hp[bound, slots])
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


def combat_outcome_loss(prediction, labels):
    pred = prediction.float()
    win_loss = F.binary_cross_entropy_with_logits(pred[:, 0], labels[:, 1], reduction='none')
    hp_loss = (pred[:, 1] - labels[:, 2]).square()
    valid = labels[:, 0]
    return ((win_loss + 4 * hp_loss) * valid).sum() / valid.sum().clamp_min(1)


def paper_losses(model, output, action, target, aux, future):
    _, _, _, hl, outcome, readout, (row, candidate) = output
    edges = model.hl_edges
    center = target.float().clamp(edges[0], edges[-1])
    sigma = 0.75 * (edges[1] - edges[0])
    cdf = torch.special.ndtr((edges - center[:, None]) / sigma)
    bins = cdf.diff(dim=1)
    bins = bins / bins.sum(1, keepdim=True).clamp_min(1e-8)
    hl_loss = -(F.log_softmax(hl.float(), dim=1) * bins).sum(1).mean()
    outcome_loss = combat_outcome_loss(outcome, aux)
    future_loss = hl_loss.new_zeros(())
    if future is not None and readout is not None:
        chosen = candidate == action[row]
        labels = future[row[chosen]]
        valid = labels[:, :1]
        y = labels[:, 1:]
        count = valid.sum().clamp_min(1)
        with torch.no_grad():
            center_y = (y * valid).sum(0) / count
            floor = y.new_tensor([1e-2, 1e-2, 1e-2, 5e-2, 5e-2])
            std = (((y - center_y).square() * valid).sum(0) / count).sqrt().clamp_min(floor)
            model.future_target_std.add_(0.01 * (count > 16).float() * (std - model.future_target_std))
        error = ((readout[chosen].float() - y) / model.future_target_std).square().mean(1)
        future_loss = (error * valid[:, 0]).sum() / count
    return hl_loss, outcome_loss, future_loss
