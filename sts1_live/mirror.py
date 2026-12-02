"""Track an original-game run with the training simulator and translate policy actions."""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from sts1_ppo.model import policy_action_mask
from sts1_ppo.train import load_checkpoint
from sts_rl import describe_action, native
from sts_rl.seeds import seed_string
from verify.env_replay import (
    ACT_CHOOSE, ACT_CONFIRM, ACT_END, CMAdapter, EnvSide, MAX_DEPTH_BATTLE,
    MAX_DEPTH_OUT, SHOP_REMOVE, STOP_ERRORS, core_fp, forced, search,
)
from verify.lightspeed_adapter import CARD_SELECT, MAP, MULTI_TASKS, REWARDS, SHOP
from verify.replay import SimStop, diff

PICK_TASKS = (*MULTI_TASKS, 'SCRY')


@dataclass(frozen=True)
class Advice:
    action: int
    label: str
    probability: float


class Policy:
    def __init__(self, path):
        try:
            self.model, self.config, self.step = load_checkpoint(path, torch.device('cpu'), use_ema=True)
        except Exception as exc:
            raise ValueError('无法加载检查点，请确认它来自当前版本的训练环境。') from exc
        self.model.eval()
        self.preview = getattr(self.config, 'action_preview', False)
        if self.preview and not hasattr(native.Env, 'action_previews'):
            raise ValueError('这个检查点需要支持动作预估的原生扩展，请重新构建环境。')
        self.character = {'silent': 'THE_SILENT'}.get(
            self.config.character.lower(), self.config.character.upper())
        self.ascension = self.config.ascension
        self.final_act = self.config.final_act

    @torch.inference_mode()
    def advise(self, env, count=3):
        obs = env.observe()
        mask = torch.from_numpy(policy_action_mask(obs, env.mask())).bool()[None]
        if not mask.any():
            raise SimStop('当前状态没有合法的模型动作。')
        preview = torch.from_numpy(env.action_previews())[None] if self.preview else None
        logits, _ = self.model(torch.from_numpy(obs)[None], mask, preview)
        legal = torch.where(mask[0])[0]
        scores = logits[0, legal].softmax(dim=0)
        order = scores.argsort(descending=True, stable=True)[:count]
        return [Advice(int(a), describe_action(obs, int(a)), float(p))
                for p, a in zip(scores[order], legal[order])]


@dataclass(frozen=True)
class Move:
    action: int | None
    commands: tuple[str, ...]


def choice_list(raw):
    return (raw.get('game_state') or {}).get('choice_list') or []


def is_available(raw, command):
    parts = command.split()
    if parts[0] not in raw.get('available_commands', []):
        return False
    if parts[0] == 'choose':
        return int(parts[1]) < len(choice_list(raw))
    return True


def state_key(raw):
    return raw.get('in_game'), raw.get('game_state'), raw.get('available_commands')


def game_commands(raw):
    """Enumerate user actions at the previous stable CommunicationMod decision."""
    verbs = raw.get('available_commands', [])
    gs = raw['game_state']
    combat = gs.get('combat_state') or {}
    monsters = [i for i, m in enumerate(combat.get('monsters', []))
                if not m.get('is_gone') and m.get('current_hp', 0) > 0]
    for verb in ('proceed', 'confirm', 'skip', 'end', 'leave'):
        if verb in verbs:
            yield verb
    if 'choose' in verbs:
        for i, _ in enumerate(choice_list(raw)):
            yield f'choose {i}'
    if 'play' in verbs:
        for i, card in enumerate(combat.get('hand', []), 1):
            if card['has_target']:
                for target in monsters:
                    yield f'play {i} {target}'
            else:
                yield f'play {i}'
    if 'potion' in verbs:
        for i, potion in enumerate(gs.get('potions', [])):
            if potion['id'] == 'Potion Slot':
                continue
            if potion.get('can_discard'):
                yield f'potion discard {i}'
            if potion.get('can_use'):
                if potion.get('requires_target'):
                    for target in monsters:
                        yield f'potion use {i} {target}'
                else:
                    yield f'potion use {i}'


class Mirror:
    def __init__(self, policy, seed):
        self.seed = seed
        self.seed_text = seed_string(seed)
        self.asc = policy.ascension
        self.character = policy.character
        self.env = native.Env()
        self.env.reset(seed, self.asc, policy.final_act, self.character)
        signed = seed - (1 << 64) if seed >= (1 << 63) else seed
        self.replay = EnvSide(signed, self.asc, policy.final_act, self.character)
        self.cm = CMAdapter(sections=('run', 'combat'))
        try:
            self.cm.reset({'seed': self.seed_text, 'ascension': self.asc, 'character': self.character,
                           'final_act': policy.final_act, 'playtime': 'frozen_0'})
            self.cm.step(self.start_command)
        except BaseException:
            self.close()
            raise
        self.raw = None

    @property
    def start_command(self):
        return f'start {self.character} {self.asc} {self.seed_text}'

    def close(self):
        self.replay.close()
        self.cm.close()

    @contextmanager
    def trial(self):
        replay = self.replay
        keys = ('st', 'multi_sel', 'match_first', 'obs', 'mask', 'done')
        saved = [getattr(replay, key) for key in keys]
        replay._call({'op': 'push'})
        try:
            yield
        finally:
            replay._call({'op': 'pop'})
            for key, value in zip(keys, saved):
                setattr(replay, key, value)

    def is_view(self, raw):
        """A map opened during combat or a deck/pile inspection does not spend a model action."""
        game = raw['game_state']
        old = self.raw['game_state']
        if (game['floor'], game['room_type'], game['room_phase']) != (
                old['floor'], old['room_type'], old['room_phase']):
            return False
        if game.get('screen_name') in ('MASTER_DECK_VIEW', 'DRAW_PILE', 'DISCARD_PILE', 'EXHAUST_VIEW', 'SETTINGS'):
            return True
        return game.get('screen_type') == 'MAP' and game['room_phase'] == 'COMBAT'

    def map_position_matches(self, raw):
        previous = (self.raw or {}).get('game_state') or {}
        current = raw['game_state']
        if previous.get('screen_type') != 'MAP' or current['floor'] == previous['floor']:
            return True
        pos = raw.get('sts_policy_map')
        if not pos or not 0 <= pos['y'] < 15:
            return True
        return (pos['x'], pos['y']) == (self.cm.st['map_x'], self.cm.st['map_y'])

    def observe(self, raw, snapshot=None):
        if snapshot is None:
            snapshot = self.cm._snapshot()
        changes = diff(self.cm.project(raw), self.cm.project(snapshot))
        if changes:
            path, actual, model = changes[0]
            raise SimStop(f'游戏与模拟器在字段 {path} 上不一致。游戏值为 {actual!r}，模拟器值为 {model!r}。')
        gs = raw.get('game_state') or {}
        recorder_seed = (raw.get('recorder') or {}).get('seed')
        if gs.get('class') != self.character or gs.get('ascension_level') != self.asc:
            raise SimStop('当前角色或进阶等级与模型配置不一致。')
        if recorder_seed is not None and int(recorder_seed) % (1 << 64) != self.seed:
            raise SimStop('游戏种子已改变，请重新开始追踪对局。')
        if raw.get('recorder', {}).get('basemod_fixes_enabled'):
            raise SimStop('当前 BaseMod 设置与模拟器配置不一致。')
        if not self.map_position_matches(raw):
            raise SimStop('游戏和模拟器进入了不同的地图节点。')
        self.raw = raw

    def route(self, action):
        pre = self.replay.st
        task = pre['battle']['select_task'] if pre['in_battle'] else None
        selecting = pre['in_battle'] and pre['battle']['input_state'] == 2
        picks = self.replay.multi_sel
        with self.trial():
            self.replay.step(action)
            st = self.replay.st
            if selecting and task in PICK_TASKS:
                existing = self.cm.pile_sel if task == 'SCRY' else self.cm.hand_sel
                if ACT_CHOOSE <= action < ACT_CONFIRM:
                    if action - ACT_CHOOSE in existing:
                        raise SimStop('请先在游戏中撤销当前选择。')
                    return Move(action, ())
                if action == ACT_CONFIRM:
                    if picks[:len(existing)] != existing:
                        raise SimStop('游戏中的选项与模型已选的动作不一致。')
                    remaining = picks[len(existing):]
                    if task == 'SCRY':
                        commands = [f'choose {i}' for i in remaining]
                    else:
                        hand = [i for i in range(len(pre['battle']['hand'])) if i not in existing]
                        commands = []
                        for i in remaining:
                            commands.append(f'choose {hand.index(i)}')
                            hand.remove(i)
                    return Move(action, (*commands, 'confirm'))
            if (not pre['in_battle'] and pre['screen'] == CARD_SELECT and not st['in_battle']
                    and st['screen'] == CARD_SELECT and len(st['info']['cards']) == len(pre['info']['cards']) - 1
                    and st['info']['count'] == pre['info']['count']):
                rest = [i for i in range(len(self.cm.st['info']['cards'])) if i not in self.cm.grid_sel]
                return Move(action, (f'choose {rest[action - ACT_CHOOSE]}',))
            if not pre['in_battle'] and pre['screen'] == SHOP and action == ACT_CHOOSE + SHOP_REMOVE:
                # Buying the removal opens the grid. The cost is applied on the subsequent card pick.
                return Move(action, ('choose 0',) if self.cm.shop_open else ('choose 0', 'choose 0'))
            depth = MAX_DEPTH_BATTLE if pre['in_battle'] and st['in_battle'] else MAX_DEPTH_OUT
            path = search(self.cm, action, core_fp(st), self.replay.pending(), depth)
            if path is None:
                raise SimStop(f'无法在当前游戏界面执行模型动作 {action}。')
            return Move(action, tuple(path))

    def apply_action(self, action):
        if action is None:
            return
        if not self.env.step(action):
            raise SimStop(f'训练环境拒绝了动作 {action}。')
        self.replay.step(action, obs=True)
        if not np.array_equal(self.env.mask(), self.replay.mask):
            raise SimStop('原生扩展与回放程序的合法动作列表不一致。')
        obs = self.env.observe()
        mismatch = np.flatnonzero(obs != np.asarray(self.replay.obs, dtype=obs.dtype))
        match_game = self.replay.st.get('cur_event') == 'Match and Keep'
        choice_start, rows, width = native.OBS_LAYOUT['choices']
        if any(not (match_game and choice_start <= i < choice_start + rows * width) for i in mismatch):
            raise SimStop('原生扩展与回放程序的游戏观测不一致。')

    def apply_command(self, command, raw):
        self.observe(raw, self.cm.step(command))

    def waiting_page(self):
        """Return an original-game navigation command with no policy decision."""
        opts = choice_list(self.raw)
        g = self.raw['game_state']
        if len(opts) == 1 and g.get('floor') == 0 and opts[0].lower() == 'talk':
            return 'choose 0'
        if g.get('screen_type') != 'MAP' and self.cm.st['screen'] == MAP:
            for command in forced(self.cm) or []:
                if is_available(self.raw, command):
                    return command
        return None

    def _manual_result_matches(self, command, raw, snapshot, old_core):
        if self.cm.project(raw) != self.cm.project(snapshot) or not self.map_position_matches(raw):
            return False
        keys = (raw.get('recorder') or {}).get('keys') or {}
        # The projected deck and HP can also match a choice that took a key, such as Recall.
        for name, held in zip(('ruby', 'emerald', 'sapphire'), self.cm.st['keys']):
            if name in keys and keys[name] != held:
                return False
        prior = self.raw['game_state']
        current = raw['game_state']
        screen = current.get('screen_type')
        if screen == 'REST' and self.cm.st['screen'] == CARD_SELECT:
            return False  # Smith opens the card grid, even when HP and deck are unchanged.
        if screen == 'EVENT' and self.cm.st['screen'] == CARD_SELECT:
            options = choice_list(raw)
            # An event's final Leave dialog and an open card selection can have the same deck and HP.
            if len(options) == 1 and options[0].strip().casefold() in ('leave', '离开'):
                return False
        if (prior.get('screen_type') in ('EVENT', 'REST') and screen == 'GRID'
                and self.cm.st['screen'] != CARD_SELECT
                and not (self.cm.st['in_battle'] or self.cm.pandora_hide)):
            return False
        if screen == 'CARD_REWARD' and self.cm.card_screen is None:
            return False
        if screen == 'COMBAT_REWARD' and (self.cm.st['screen'] != REWARDS or self.cm.card_screen is not None):
            return False
        if screen == 'MAP' and (self.cm.st['in_battle'] or self.cm.st['screen'] != MAP):
            return False
        if command.startswith('play '):
            index = int(command.split()[1]) - 1
            prior_hand = (prior.get('combat_state') or {}).get('hand') or []
            current_hand = (current.get('combat_state') or {}).get('hand') or []
            if index < len(prior_hand) and prior_hand[index].get('uuid'):
                played = prior_hand[index]['uuid']
                limbo = (current.get('combat_state') or {}).get('limbo') or []
                if any(card.get('uuid') == played for card in limbo):
                    return True
                if any(card.get('uuid') == played for card in current_hand):
                    return False
        if core_fp(self.cm.st) != old_core:
            return True
        if not command.startswith('choose ') or prior.get('screen_type') != screen:
            return True
        opts = choice_list(self.raw)
        if (len(opts) == 1 or self.cm.hand_sel or self.cm.grid_sel or self.cm.pile_sel
                or self.cm.match_first is not None):
            return True
        return choice_list(raw) != opts

    def manual_command(self, raw):
        """Recover an unambiguous human move from its observed game-state transition."""
        old_core = core_fp(self.cm.st)
        found = {}
        before = self.cm.fingerprint()
        for command in game_commands(self.raw):
            self.cm.save()
            try:
                snapshot = self.cm.step(command)
                after = self.cm.fingerprint()
                if before != after and self._manual_result_matches(command, raw, snapshot, old_core):
                    found[after] = command
            except STOP_ERRORS:
                pass
            finally:
                self.cm.restore()
        if len(found) != 1:
            game = raw['game_state']
            detail = f'floor={game.get("floor")}, screen={game.get("screen_type")}, candidates={list(found.values())}'
            message = f'第 {game.get("floor")} 层的手动操作无法唯一识别，匹配到 {len(found)} 种可能结果。'
            raise SimStop(message) from RuntimeError(detail)
        return next(iter(found.values()))

    def manual_move(self, command):
        """Map a human command to an environment action or a navigation-only step."""
        battle = self.replay.st['battle'] if self.replay.st['in_battle'] else None
        if battle and battle['input_state'] == 2 and battle['select_task'] in PICK_TASKS:
            if command == 'confirm' and self.env.is_valid(ACT_CONFIRM):
                return Move(ACT_CONFIRM, (command,))
            if command.startswith('choose '):
                index = int(command.split()[1])
                if battle['select_task'] != 'SCRY':
                    remaining = [i for i in range(len(battle['hand'])) if i not in self.cm.hand_sel]
                    index = remaining[index]
                action = ACT_CHOOSE + index
                if self.env.is_valid(action):
                    return Move(action, (command,))
        self.cm.save()
        try:
            self.cm.step(command)
            goal = (core_fp(self.cm.st), self.cm.pending())
        finally:
            self.cm.restore()
        current = (core_fp(self.replay.st), self.replay.pending())
        if goal == current and command == self.waiting_page():
            return None
        valid = np.flatnonzero(self.env.mask())
        if command.startswith('play '):
            hand = int(command.split()[1]) - 1
            valid = [a for a in valid if a < 50 and a // 5 == hand]
        elif command == 'end':
            valid = [a for a in valid if a == ACT_END]
        best = None
        for action in map(int, valid):
            try:
                move = self.route(action)
            except STOP_ERRORS:
                continue
            if move.commands and move.commands[0] == command:
                if len(move.commands) == 1:
                    return move
                with self.trial():
                    self.replay.step(action)
                    if (core_fp(self.replay.st), self.replay.pending()) == goal:
                        return move
                # This may be the first UI step for several actions. Wait for the next human decision.
                best = Move(None, (command,))
        return best if best is not None else (None if goal == current else False)

