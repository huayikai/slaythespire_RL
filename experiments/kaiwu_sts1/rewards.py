"""AlphaDefect milestone environment wrapper for kaiwu_sts1 (no potion discard penalty)."""

from dataclasses import replace

from sts_rl import RewardConfig, StsVecEnv


class AlphaDefectEnv(StsVecEnv):
    """StsVecEnv configured with AlphaDefect Ironclad milestone and combat-practice rewards."""

    def __init__(self, *, final_act=False, floor_reward=0.02, elite_reward=0.0, act1_boss_reward=0.5, act2_boss_reward=0.5,
                 act3_boss_reward=1.5, act3_boss2_reward=2.0, win_reward=2.0,
                 key_reward=0.0, act4_reward=0.0, heart_reward=2.0, loop_cut=True, stall_turns=8, **kwargs):
        kwargs.setdefault('practice_boss_damage_coef', 0.5)
        kwargs.setdefault('practice_boss_win_bonus', 0.5)
        kwargs.setdefault('practice_net_hp_coef', 1.0)
        kwargs.setdefault('practice_hp_loss_coef', 0.0)
        reward = replace(
            RewardConfig.alphadefect(act1_boss=act1_boss_reward, heart=heart_reward),
            floor=floor_reward,
            elite=elite_reward,
            act2_boss=act2_boss_reward,
            act3_boss=act3_boss_reward,
            act3_boss2=act3_boss2_reward,
            win=win_reward,
            key=key_reward,
            act4=act4_reward,
        )
        super().__init__(
            reward=reward,
            final_act=final_act,
            loop_cut=loop_cut,
            stall_turns=stall_turns,
            **kwargs,
        )
