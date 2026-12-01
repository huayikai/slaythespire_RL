"""Published AlphaDefect Ironclad reward settings mapped to STS1 transitions."""

import numpy as np
from sts_rl import RewardConfig, StsVecEnv, native as N
from sts_rl.rewards import G_ACT, G_ASCENSION, G_FLOOR, G_HP, G_IN_BATTLE, G_MAX_HP, G_POTIONS, G_ROOM, ROOM_BOSS

from sts1_ppo.model import SCREEN, SCREEN_COL


def milestones(before, after, won, require_heart):
    floor_change = np.maximum(after[:, G_FLOOR] - before[:, G_FLOOR], 0)
    old_act, act = before[:, G_ACT], after[:, G_ACT]
    double_boss = ((old_act == 3) & (before[:, G_ASCENSION] == 20)
                   & (before[:, G_IN_BATTLE] != 0) & (before[:, G_ROOM] == ROOM_BOSS))
    handoff = (double_boss & (act == 3) & (after[:, G_IN_BATTLE] != 0)
               & (after[:, G_ROOM] == ROOM_BOSS) & (floor_change > 0))
    second_win = double_boss & (won | (act == 4))
    clear = won & ((act == 4) if require_heart else True)
    return (0.02 * floor_change + 0.10 * ((old_act < 2) & (act >= 2))
            + 0.50 * ((old_act < 3) & (act >= 3)) + 1.50 * handoff
            + 2.0 * second_win + 2.0 * clear)


def settle_discards(pending, before, after, actions, full_run, ended):
    pending += full_run & (actions >= N.ACT_DISCARD) & (actions < N.ACT_END_TURN)
    before_count = np.count_nonzero(before[:, G_POTIONS], axis=1)
    after_count = np.count_nonzero(after[:, G_POTIONS], axis=1)
    pending -= np.minimum(pending, np.maximum(after_count - before_count, 0))
    # Settle across rollout boundaries on the step that leaves the room or ends the run.
    settled = full_run & (ended | (after[:, SCREEN_COL] == SCREEN['MAP']))
    penalty = 0.10 * np.where(settled, pending, 0)
    pending[settled] = 0
    return penalty


class AlphaDefectEnv(StsVecEnv):
    def __init__(self, *, final_act=False, **kwargs):
        super().__init__(reward=RewardConfig(win=0.0, heart=0.0, floor=0.0),
                         practice_boss_damage_coef=0.5, practice_hp_loss_coef=0.0,
                         final_act=final_act, **kwargs)
        self.require_heart = final_act
        self.pending_discards = np.zeros(self.n, dtype=np.int32)
        self.practice_start_hp = np.zeros(self.n, dtype=np.float32)
        self.practice_start_max = np.ones(self.n, dtype=np.float32)
        self.alpha_returns = np.zeros(self.n, dtype=np.float64)

    def reset(self, seed=0):
        self.pending_discards.fill(0)
        self.alpha_returns.fill(0)
        return super().reset(seed=seed)

    def step(self, actions):
        before = self.native.obs[:, :G_POTIONS.stop].copy()
        practice = self.practice_mask() if self.practice_slots else np.zeros(self.n, dtype=bool)
        obs, reward, term, trunc, info = super().step(actions)
        ended = term | trunc
        won = ended & self.native.won.astype(bool)
        after = obs[:, :G_POTIONS.stop].copy()
        after[ended] = info['final_obs'][ended, :G_POTIONS.stop]

        full_run = ~practice
        base = milestones(before, after, won, self.require_heart)
        penalty = settle_discards(self.pending_discards, before, after, np.asarray(actions), full_run, ended)
        reward[full_run] = (base - penalty)[full_run]

        finished = practice & term
        reward[finished] += ((after[finished, G_HP] - self.practice_start_hp[finished])
                             / self.practice_start_max[finished])
        reward[finished & won & (before[:, G_ROOM] == ROOM_BOSS)] += 0.5
        if self.practice_slots and ended.any():
            starts = ended & self.practice_mask()
            self.practice_start_hp[starts] = obs[starts, G_HP]
            self.practice_start_max[starts] = np.maximum(obs[starts, G_MAX_HP], 1)

        self.alpha_returns += reward
        for episode in info['episodes']:
            episode['return'] = float(self.alpha_returns[episode['slot']])
        self.alpha_returns[ended] = 0
        return obs, reward, term, trunc, info
