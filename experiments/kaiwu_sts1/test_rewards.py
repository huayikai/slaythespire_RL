import unittest

import numpy as np
from sts_rl import native as N
from sts_rl.rewards import G_ACT, G_ASCENSION, G_FLOOR, G_IN_BATTLE, G_POTIONS, G_ROOM, ROOM_BOSS

from sts1_ppo.model import SCREEN, SCREEN_COL

from .rewards import milestones, settle_discards


class AlphaDefectRewardTests(unittest.TestCase):
    def test_stage_transitions_and_optional_heart(self):
        before = np.zeros((8, G_POTIONS.stop), dtype=np.float32)
        before[:, G_ACT] = [1, 2, 3, 3, 3, 3, 4, 3]
        before[:, G_ASCENSION] = [0, 0, 20, 0, 20, 20, 20, 20]
        before[2:, G_IN_BATTLE] = 1
        before[2:, G_ROOM] = ROOM_BOSS
        after = before.copy()
        after[:, G_ACT] = [2, 3, 3, 3, 3, 4, 4, 3]
        after[:6, G_FLOOR] = 1
        after[3:7, G_IN_BATTLE] = 0
        won = np.array([False, False, False, True, True, False, True, False])

        expected = [0.12, 0.52, 1.52, 2.02, 4.02, 2.02, 2.0, 0.0]
        np.testing.assert_allclose(milestones(before, after, won, False), expected)
        expected[3:5] = [0.02, 2.02]
        np.testing.assert_allclose(milestones(before, after, won, True), expected)

    def test_replaced_potion_and_unreplaced_discard(self):
        before = np.zeros((2, G_POTIONS.stop), dtype=np.float32)
        before[:, SCREEN_COL] = SCREEN['REWARDS']
        before[:, G_POTIONS.start] = 1
        after = before.copy()
        after[:, G_POTIONS.start] = 0
        pending = np.zeros(2, dtype=np.int32)
        full_run, ended = np.ones(2, dtype=bool), np.zeros(2, dtype=bool)

        result = settle_discards(pending, before, after, np.full(2, N.ACT_DISCARD), full_run, ended)
        np.testing.assert_array_equal(result, [0.0, 0.0])
        np.testing.assert_array_equal(pending, [1, 1])

        before = after.copy()
        after[:, SCREEN_COL] = SCREEN['MAP']
        after[0, G_POTIONS.start] = 2
        result = settle_discards(pending, before, after, np.full(2, N.ACT_CHOOSE), full_run, ended)
        np.testing.assert_allclose(result, [0.0, 0.1])
        np.testing.assert_array_equal(pending, [0, 0])


if __name__ == '__main__':
    unittest.main()
