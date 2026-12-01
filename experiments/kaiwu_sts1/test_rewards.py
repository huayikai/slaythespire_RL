import unittest

import numpy as np
import torch
from sts_rl import RewardConfig, native as N
from sts_rl.rewards import G_POTIONS, ROOM_BOSS
from sts_rl.vec import random_actions

from sts1_ppo.model import policy_action_mask

from .model import KaiwuPolicy, ROOM_ELITE, ROOM_MONSTER, ROOM_REST, map_route_dp
from .rewards import AlphaDefectEnv


class KaiwuTests(unittest.TestCase):
    def test_alpha_milestone_rewards_no_potion_penalty(self):
        reward = RewardConfig.alphadefect(act1_boss=0.5, heart=2.0)
        b = np.zeros((7, N.OBS_SIZE), dtype=np.float32)
        b[:, :9] = [60, 80, 75, 16, 1, 0, 0, 1, ROOM_BOSS]
        b[0, 7:9] = [0, 0]       # floor climb
        b[1, 4] = 1              # Act 1 boss win
        b[2, 4] = 2              # Act 2 boss win
        b[3, 4] = 3              # A0 Act 3 boss win (no Act 4)
        b[4, 4:6] = [3, 20]      # A20 Act 3 first boss handoff
        b[5, 4:6] = [3, 20]      # A20 Act 3 second boss win
        b[6, 4] = 4              # Act 4 Heart win
        a = b.copy()
        a[0, 3] += 1
        a[1:, 7] = 0
        a[4, 3] += 1
        a[4, 7] = 1
        won = np.array([False, False, False, True, False, True, True])
        lost = np.zeros(7, dtype=bool)
        acts = np.full(7, N.ACT_END_TURN, dtype=int)
        np.testing.assert_allclose(reward.compute(b, a, won, lost, acts),
                                   [0.02, 0.5, 0.5, 3.5, 1.52, 4.0, 2.0])
        # Discarding a potion incurs zero penalty.
        disc_b = b[:1].copy()
        disc_b[0, G_POTIONS.start] = 1
        disc_a = disc_b.copy()
        disc_a[0, G_POTIONS.start] = 0
        np.testing.assert_allclose(
            reward.compute(disc_b, disc_a, np.zeros(1, bool), np.zeros(1, bool), np.array([N.ACT_DISCARD])),
            [0.0],
        )

    def test_map_route_dp_follows_real_edges_only(self):
        rooms = torch.zeros(1, 15, 7, dtype=torch.long)
        edges = torch.zeros(1, 15, 7, dtype=torch.long)
        # Disconnected sibling at (14, 4) is an ELITE; (14, 3) is REST; (13, 3) only connects straight (bit 1 -> col 3).
        rooms[0, 14, 3] = ROOM_REST
        rooms[0, 14, 4] = ROOM_ELITE
        rooms[0, 13, 3] = ROOM_MONSTER
        edges[0, 13, 3] = 2  # bit 1 = straight only (to col 3, NOT col 4)
        rooms[0, 12, 2] = ROOM_MONSTER
        edges[0, 12, 2] = 4  # bit 2 = right (to col 3)

        dp = map_route_dp(rooms, edges, torch.tensor([[4, 14]]))
        # (13, 3) can reach REST at distance 1, and CANNOT reach the ELITE / burning elite at (14, 4).
        self.assertEqual(float(dp[0, 13, 3, 0]), 0.0)  # min_elites
        self.assertEqual(float(dp[0, 13, 3, 1]), 0.0)  # max_elites
        self.assertEqual(float(dp[0, 13, 3, 2]), 1.0)  # min_rests
        self.assertEqual(float(dp[0, 13, 3, 6]), 0.0)  # can_reach_burning_elite
        self.assertEqual(float(dp[0, 13, 3, 7]), 1.0)  # dist_to_rest
        # (12, 2) reaches (13, 3) -> (14, 3) rest at distance 2.
        self.assertEqual(float(dp[0, 12, 2, 2]), 1.0)
        self.assertEqual(float(dp[0, 12, 2, 7]), 2.0)

    def test_kaiwu_policy_forward_packed_parity_and_gradients(self):
        torch.manual_seed(7)
        env = AlphaDefectEnv(n=4, threads=2, copy=False, practice_slots=2)
        obs, info = env.reset(seed=42)
        rng = np.random.default_rng(11)
        for _ in range(20):
            obs, _, _, _, info = env.step(random_actions(info['mask'], rng))
        x = torch.from_numpy(obs.copy())
        m = torch.from_numpy(policy_action_mask(obs, info['mask'])).bool()
        pv = torch.from_numpy(env.action_previews().copy())
        prac = torch.from_numpy(env.practice_mask().copy())

        model = KaiwuPolicy(d=64, layers=2, heads=4, action_preview=True, practice=True, score_heads=8).eval()
        with torch.no_grad():
            model._use_packed = True
            packed = model(x, m, pv, prac)
            model._use_packed = False
            padded = model(x, m, pv, prac)
            model._use_packed = True
            torch.testing.assert_close(packed[0], padded[0], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(packed[1], padded[1], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(model.value(x, prac), packed[1], atol=1e-5, rtol=1e-5)

        model.train()
        logits, value = model(x, m, pv, prac)
        loss = logits.square().mean() + value.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.combat_film.weight.grad)
        self.assertIsNotNone(model.combat_gate.weight.grad)


if __name__ == '__main__':
    unittest.main()
