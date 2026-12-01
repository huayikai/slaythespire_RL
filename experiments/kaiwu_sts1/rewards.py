"""AlphaDefect milestone environment wrapper for kaiwu_sts1 (no potion discard penalty)."""

from sts_rl import RewardConfig, StsVecEnv


class AlphaDefectEnv(StsVecEnv):
    """StsVecEnv configured with AlphaDefect Ironclad milestone and combat-practice rewards."""

    def __init__(self, *, final_act=False, act1_boss_reward=0.5, loop_cut=True, stall_turns=8, **kwargs):
        kwargs.setdefault('practice_boss_damage_coef', 0.5)
        kwargs.setdefault('practice_boss_win_bonus', 0.5)
        kwargs.setdefault('practice_net_hp_coef', 1.0)
        kwargs.setdefault('practice_hp_loss_coef', 0.0)
        super().__init__(
            reward=RewardConfig.alphadefect(act1_boss=act1_boss_reward, heart=2.0),
            final_act=final_act,
            loop_cut=loop_cut,
            stall_turns=stall_turns,
            **kwargs,
        )
