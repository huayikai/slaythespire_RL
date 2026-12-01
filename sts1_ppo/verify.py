"""Focused checks for action references, public features and PPO rollouts."""

import numpy as np
import torch

from sts_rl import RewardConfig, StsVecEnv, native as N
from sts_rl.rewards import G_POTIONS, ROOM_BOSS, ROOM_ELITE, SMOKE_BOMB
from sts_rl.vec import random_actions
from .card_effects import CARD_EFFECT_NAMES
from .model import BATTLE_COL, LAYOUT, EntityPolicy, distribution, policy_action_mask, public_map, scaled
from .train import Rollout, compute_dual_gae, compute_gae, summarize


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


def check_card_effects(model):
    facts_width = len(N.CARD_FACT_NAMES)
    columns = {name: i for i, name in enumerate(N.CARD_FACT_NAMES)}
    columns.update({name: facts_width + i for i, name in enumerate(CARD_EFFECT_NAMES)})
    facts = model.card_facts
    fission = N.CARD_IDS.index('Fission') + 1
    darkness = N.CARD_IDS.index('Darkness') + 1
    barrage = N.CARD_IDS.index('Barrage') + 1
    compile_driver = N.CARD_IDS.index('Compile Driver') + 1
    assert not facts[:, 0].any()
    assert facts[:, barrage, columns['orb_count_payoff']].gt(0).all()
    assert facts[:, compile_driver, columns['orb_variety_payoff']].gt(0).all()
    assert facts[:, fission, columns['evoke_orb']].gt(0).tolist() == [False, True]
    assert facts[:, fission, columns['remove_orbs_without_evoking']].gt(0).tolist() == [True, False]
    assert facts[:, darkness, columns['dark_passive_trigger']].gt(0).tolist() == [False, True]

    for card, effect, expected in (
        ('Hyperbeam', 'self_Focus', [-3.0, -3.0]),
        ('Reprogram', 'self_Focus', [-1.0, -2.0]),
        ('Biased Cognition', 'self_Focus', [4.0, 5.0]),
        ('Biased Cognition', 'focus_change_per_turn', [-1.0, -1.0]),
        ('Capacitor', 'orb_slots', [2.0, 3.0]),
        ('Catalyst', 'poison_multiplier', [2.0, 3.0]),
        ('Bane', 'poison_multiplier', [0.0, 0.0]),
        ('Night Terror', 'next_turn_hand_copies', [3.0, 3.0]),
        ('Loop', 'orb_passive_triggers_at_turn_start', [1.0, 2.0]),
    ):
        row = N.CARD_IDS.index(card) + 1
        torch.testing.assert_close(facts[:, row, columns[effect]], scaled(torch.tensor(expected)))

    model.cards(torch.tensor([fission, compile_driver]), torch.tensor([1, 0])).sum().backward()
    grad = model.card_prior.weight.grad
    assert grad[:, columns['evoke_orb']].ne(0).all()
    assert grad[:, columns['orb_variety_payoff']].ne(0).all()
    model.zero_grad(set_to_none=True)


@torch.no_grad()
def check_pending_nightmares(model):
    env = StsVecEnv(n=1, threads=1)
    obs, _ = env.reset(seed=42)
    obs = torch.from_numpy(obs.copy()).expand(3, -1).clone()
    start = LAYOUT['class'][0] + N.CLASS_RETAIN + LAYOUT['hand'][1] + 1
    entry = torch.tensor([N.CARD_IDS.index('Limit Break') + 1, 1, 3])
    obs[1:, start:start + 3] = entry
    obs[2, start + 3:start + 6] = entry
    player_tokens = []
    hook = model.encoder.register_forward_pre_hook(lambda _, args: player_tokens.append(args[0][:, 1]))
    try:
        model.encode(obs)
    finally:
        hook.remove()
    empty, one, two = player_tokens[0]
    assert not torch.allclose(one, empty)
    torch.testing.assert_close(two - empty, 2 * (one - empty))


def check_dual_gae():
    rewards = np.repeat(np.arange(1, 6, dtype=np.float32)[:, None], 3, axis=1)
    values = rewards * 10
    next_values = values + 10
    term = np.zeros_like(values, dtype=bool)
    trunc = term.copy()
    battle = np.ones_like(term)
    combat_cut = term.copy()
    term[2, 2] = True
    trunc[1, 1] = True
    next_values[1, 1] = 7
    battle[[0, 3]] = False
    combat_cut[2] = True

    advantages, returns = compute_dual_gae(rewards, values, next_values, term, trunc, battle,
                                           combat_cut, gamma=0.5, lam=0.5, macro_lam=0.5)
    # The three slots exercise a mid-fight rollout boundary, a time limit, and a true terminal.
    expected = [[50.5, 0, -4], [-4.75, -14.5, -9.75], [-7, -7, -27], [29, 29, 29], [-15, -15, -15]]
    np.testing.assert_allclose(advantages, expected)
    np.testing.assert_allclose(returns, values + expected)


@torch.no_grad()
def check_action_previews(model):
    env = StsVecEnv(n=4, threads=2, copy=False)
    obs, info = env.reset(seed=42)
    assert not env.action_previews().any()
    preview_model = EntityPolicy(d=32, layers=1, heads=4, action_preview=True).eval()
    weights = model.state_dict()
    weights['preview_projection.weight'] = preview_model.preview_projection.weight.detach()
    preview_model.load_state_dict(weights)
    rng = np.random.default_rng(123)
    checked = set()
    player_start = LAYOUT['player'][0]
    enemy_start, _, enemy_width = LAYOUT['monsters']
    for _ in range(40):
        preview = env.action_previews()
        mask = info['mask'].astype(bool)
        assert not preview[~mask].any()
        for slot in np.flatnonzero(mask[:, N.ACT_END_TURN]):
            battle = env.env(int(slot))
            np.testing.assert_array_equal(battle.action_previews(), preview[slot])
            monsters = obs[slot, enemy_start:enemy_start + 5 * enemy_width].reshape(5, enemy_width)
            alive = (monsters[:, 0] != 0) & (monsters[:, 4] == 0)
            if preview[slot, N.ACT_END_TURN, 0]:
                visible_damage = np.sum(monsters[alive, 8] * monsters[alive, 9])
                incoming = max(0, visible_damage - obs[slot, player_start + 2])
                assert preview[slot, N.ACT_END_TURN, 4] == incoming
                if incoming > 0:
                    checked.add('incoming')
            # Check actual state deltas on independent copies of first-fight decisions.
            if obs[slot, 3] != 1:
                continue
            for action in np.flatnonzero(preview[slot, :N.ACT_POTION, 0]):
                _, hp_loss, depleted, block, _ = preview[slot, action]
                branch = battle.clone()
                assert branch.step(int(action))
                after = branch.observe()
                if block > 0 and after[7]:
                    assert after[player_start + 2] - obs[slot, player_start + 2] == block
                    checked.add('block')
                if hp_loss > 0:
                    hp_index = enemy_start + (action % 5) * enemy_width + 1
                    assert obs[slot, hp_index] - after[hp_index] == hp_loss
                    assert bool(depleted) == (after[hp_index] == 0)
                    checked.add('hit')
        if {'block', 'hit', 'incoming'} <= checked:
            x, m = torch.from_numpy(obs), torch.from_numpy(mask)
            torch.testing.assert_close(model(x, m), preview_model(x, m, torch.from_numpy(preview)), atol=0, rtol=0)
            return
        obs, _, _, _, info = env.step(random_actions(mask, rng))
    raise AssertionError(f'Missing preview cases: {checked}')


def check_progress_reward():
    before = np.zeros((8, N.OBS_SIZE), dtype=np.float32)
    before[:, :9] = [60, 80, 75, 8, 1, 0, 0, 0, 0]
    before[2:5, 7:9] = [1, ROOM_ELITE]
    before[2:5, 4] = 2
    before[3, G_POTIONS.start] = SMOKE_BOMB
    before[4:8, 7:9] = [1, ROOM_BOSS]
    before[4:7, 4] = 3
    before[5, 5] = 20
    before[7, 4] = 4
    after = before.copy()
    after[0, 2] += 20
    after[1, 2] -= 60
    after[1, 3] += 1
    after[2:, 7] = 0
    after[4, 0] = 0
    after[5, 3] += 1
    after[5, 7] = 1
    after[6, 4] = 4
    actions = np.full(8, N.ACT_END_TURN, dtype=int)
    actions[3] = N.ACT_POTION
    won = np.zeros(8, dtype=bool)
    lost = won.copy()
    lost[4] = True
    won[7] = True
    reward = RewardConfig(floor=0, gold_earned=0.0001, progress_score=0.002)
    np.testing.assert_allclose(reward.compute(before, after, won, lost, actions),
                               [0.002, 0.01, 0.04, 0, 0, 0.31, 1.30, 1.0])
    damage = before[:4].copy()
    damage[:, 0] += [-10, -15, -8, 5]
    penalty = RewardConfig(floor=0, combat_hp_loss=0.002)
    np.testing.assert_allclose(penalty.compute(before[:4], damage, won[:4], lost[:4]),
                               [0, 0, -0.016, 0])
    # Legacy configs continue to work with observations containing just the original columns.
    np.testing.assert_allclose(RewardConfig().compute(before[:, :16], after[:, :16], won, lost),
                               [0, 0.01, 0, 0, 0, 0.01, 1.0, 1.0])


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
    before_boss = episode(1, 10)
    boss_lost = episode(1, 16, boss_hp=0)
    boss_won = episode(1, 16, truncated=True, boss_hp=10)
    assert summarize([before_boss])['act1_boss_win_rate'] is None
    assert summarize([boss_lost])['act1_boss_win_rate'] == 0.0
    assert summarize([before_boss, boss_lost, boss_won])['act1_boss_win_rate'] == 0.5


def check_combat_selection_mask():
    obs = np.zeros((4, N.OBS_SIZE), dtype=np.float32)
    raw = np.zeros((4, N.N_ACTIONS), dtype=np.uint8)
    obs[[0, 1, 3], BATTLE_COL] = 1
    first, second, confirm = N.ACT_CHOOSE, N.ACT_CHOOSE + 1, N.ACT_CONFIRM
    obs[:3, LAYOUT['choices'][0] + 3] = 1  # Selected in combat, ordinary option data outside combat.
    raw[:, first] = 1
    raw[0, confirm] = 1
    raw[1, second] = 1

    masked = policy_action_mask(obs, raw)
    assert [np.flatnonzero(row).tolist() for row in masked] == [[confirm], [second], [first], [first]]
    assert raw[:, first].all()
    np.testing.assert_array_equal(policy_action_mask(obs[0], raw[0]), masked[0])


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


@torch.no_grad()
def check_paper_information_boundary():
    from .paper_model import AlphaDefectPolicy

    model = AlphaDefectPolicy(d=32, layers=1, heads=4).eval()
    env = StsVecEnv(n=2, threads=1)
    env.native.enable_critic_training()
    obs, info = env.reset(seed=42)
    obs, mask = torch.from_numpy(obs), torch.from_numpy(info['mask']).bool()
    hidden = torch.from_numpy(env.native.critic_inputs())
    altered = hidden.clone()
    altered[:, :4] = torch.tensor([N.CARD_IDS.index('Bash') + 1, 0, N.CARD_IDS.index('Anger') + 1, 1])
    draw, moves, encounters, events, _ = N.CRITIC_INPUT_LAYOUT
    assert hidden[:, draw + moves:draw + moves + encounters].count_nonzero() > 6
    altered[:, draw] = 1
    altered[:, draw + moves:draw + moves + encounters + events] = 0
    model.priv_move_out.weight.copy_(torch.eye(32))
    model.future_content[-1].weight.copy_(torch.eye(32))
    left, left_value = model(obs, mask, privileged=hidden)
    right, right_value = model(obs, mask, privileged=altered)
    public, public_value = model(obs, mask)
    torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch.testing.assert_close(left, public, rtol=0, atol=0)
    assert not torch.allclose(left_value, right_value)
    assert torch.isfinite(public_value).all()
    out = model(obs, torch.zeros_like(mask), privileged=hidden)
    assert all(torch.isfinite(x).all() for x in out)

    battle_obs = obs[:1].repeat(2, 1)
    monster_start, _, monster_width = LAYOUT['monsters']
    battle_obs[:, monster_start:monster_start + 2 * monster_width:monster_width] = torch.tensor([1, 2])
    swapped = hidden[:1].repeat(2, 1)
    swapped[:, draw:draw + 2] = torch.tensor([[1, 2], [2, 1]])
    inputs = model._value_input(torch.zeros(2, 32), battle_obs, swapped)
    assert not torch.allclose(inputs[0], inputs[1])


def check_delayed_outcomes():
    from .paper_losses import compute_labels, outcome_minibatches

    batch = Rollout(128, 3, action_preview=True, combat_practice=True, paper=True)
    batch.obs.fill(0)
    batch.obs[..., BATTLE_COL] = 1
    batch.obs[..., :2] = [40, 80]
    batch.fight_result.fill(0)
    batch.after_hp.fill(40)
    batch.masks.fill(True)
    batch.previews.fill(7)
    batch.practice[:] = [False, True, True]
    batch.privileged.fill(11)
    assert batch.pending_outcomes.advance(batch) == []
    aux, _ = compute_labels(batch, None, with_future=False)
    assert not aux[..., 0].any()

    batch.obs[..., :2] = [35, 80]
    batch.obs[20:, :, BATTLE_COL] = 0
    batch.fight_result[19] = [1, -1, 2]
    batch.after_hp[19] = [32, 0, 17]
    batch.previews.fill(0)
    batch.privileged.fill(0)
    resolved = batch.pending_outcomes.advance(batch)
    packed = list(outcome_minibatches(resolved, 100))
    assert [len(rows[0]) for rows in packed] == [100, 100, 56]
    obs, _, previews, practice, privileged, labels = map(np.concatenate, zip(*packed))
    assert (obs[:, 0] == 40).all() and (previews == 7).all() and (privileged == 11).all()
    assert not practice[:128].any() and practice[128:].all()
    expected = np.repeat([[1, 1, 0.1], [1, 0, 0.5]], 128, axis=0)
    np.testing.assert_allclose(labels, expected)
    aux, _ = compute_labels(batch, None, with_future=False)
    assert aux[..., 0].sum() == 40
    assert batch.pending_outcomes.advance(batch) == []


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = EntityPolicy(d=32, layers=1, heads=4).eval()
    check_action_references(model)
    check_card_effects(model)
    check_pending_nightmares(model)
    check_gae()
    check_dual_gae()
    check_episode_metrics()
    check_progress_reward()
    check_combat_selection_mask()
    check_rollout(model)
    model.eval()
    if getattr(N, 'ACTION_PREVIEW_VERSION', None) == 1:
        check_action_previews(model)
    screens = check_public_and_rollouts(model)
    check_paper_information_boundary()
    check_delayed_outcomes()
    print(f'PASS: candidate references, card effects, single and dual GAE, rewards, episode metrics, rollout log probabilities, A20 observations ({screens})')
    print('PASS: AlphaDefect critic input isolation, move ownership and cross-rollout fight labels')


if __name__ == '__main__':
    main()
