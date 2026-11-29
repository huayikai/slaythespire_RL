"""Simplified Chinese labels for the policy viewer."""

import json
import re
from zipfile import ZipFile

from sts_rl import native as N
from verify.lightspeed_adapter import monster_id


CHARACTERS = {'IRONCLAD': '铁甲战士', 'THE_SILENT': '静默猎手', 'DEFECT': '故障机器人', 'WATCHER': '观者'}
ROOMS = {
    'SHOP': '商店', 'REST': '休息处', 'EVENT': '事件', 'ELITE': '精英战',
    'MONSTER': '普通战斗', 'TREASURE': '宝箱', 'BOSS': '首领战', 'BOSS_TREASURE': '首领奖励',
}
NEOW_REWARDS = (
    '选择一张牌加入牌组', '获得一张随机稀有牌', '移除一张牌', '升级一张牌', '变化一张牌',
    '选择一张无色牌', '获得三瓶药水', '获得一个随机普通遗物', '最大生命值增加 10%',
    '获得涅奥的悲恸', '获得 100 金币', '选择一张稀有无色牌', '移除两张牌',
    '获得一个随机稀有遗物', '选择一张稀有牌', '获得 250 金币', '变化两张牌',
    '最大生命值增加 20%', '获得一个随机首领遗物',
)
NEOW_COSTS = ('', '', '最大生命值减少 10%', '失去全部金币', '获得一张诅咒',
              '受到相当于最大生命值 30% 的伤害', '失去初始遗物')
REST_OPTIONS = ('休息', '锻造', '回忆', '举重', '删牌', '挖掘', '离开')
COMMANDS = {
    'start': '开始新局', 'play': '打出手牌', 'end': '结束回合', 'proceed': '继续',
    'confirm': '确认选择', 'skip': '跳过', 'leave': '离开', 'potion': '操作药水',
}
BUTTONS = {
    'talk': '交谈', 'leave': '离开', 'proceed': '继续', 'open': '打开',
    'continue': '继续', 'confirm': '确认', 'fight': '战斗', 'skip': '跳过',
    'rest': '休息', 'smith': '锻造', 'recall': '回忆', 'lift': '举重', 'toke': '删牌', 'dig': '挖掘',
    'shop': '进入商店', 'card': '查看卡牌奖励', 'gold': '领取金币',
}


def normalize(text):
    text = re.sub(r'#[a-z]|\bNL\b', '', text, flags=re.IGNORECASE)
    return re.sub(r'[^\w]', '', text.casefold()).replace('_', '')


def row(obs, block, i=0):
    offset, _, width = N.OBS_LAYOUT[block]
    start = offset + i * width
    return obs[start:start + width]


class Chinese:
    def __init__(self, game_jar):
        self.names = {}
        self.options = dict(BUTTONS)
        with ZipFile(game_jar) as archive:
            for category in ('cards', 'monsters', 'relics', 'potions', 'events'):
                english = self.read(archive, 'eng', category)
                chinese = self.read(archive, 'zhs', category)
                names = self.names[category] = {}
                for key, data in chinese.items():
                    original = english.get(key, {})
                    if 'NAME' in data:
                        for alias in (key, original.get('NAME', '')):
                            if alias:
                                names[normalize(alias)] = data['NAME']
                    if category == 'events':
                        for a, b in zip(original.get('OPTIONS', []), data.get('OPTIONS', [])):
                            k = normalize(a)
                            if k and b and k not in self.options:
                                self.options[k] = re.sub(r'#[a-z]|\bNL\b', '', b).strip()

    @staticmethod
    def read(archive, language, category):
        name = f'localization/{language}/{category}.json'
        return json.loads(archive.read(name).decode('utf-8-sig'))

    def name(self, category, key, fallback):
        return self.names[category].get(normalize(key), fallback)

    def card(self, number, upgraded):
        label = self.name('cards', N.CARD_IDS[number - 1], '卡牌') if number else '卡牌'
        return label + ('+' if upgraded else '')

    def command(self, command, choices=()):
        parts = command.split()
        if parts[0] == 'choose':
            index = int(parts[1])
            if index < len(choices):
                text = choices[index]
                label = text if re.search(r'[\u4e00-\u9fff]', text) else self.options.get(normalize(text))
                if label:
                    return label
            return f'选择界面上的第 {index + 1} 项'
        return COMMANDS.get(parts[0], '继续操作')

    def action(self, obs, action, choices=(), command=None, enemy_order=()):
        if action == N.ACT_END_TURN:
            return '结束回合'
        if action == N.ACT_CONFIRM:
            return '确认选择'
        if action < N.ACT_POTION:
            hand, target = divmod(action, 5)
            card = row(obs, 'hand', hand)
            label = f'打出第 {hand + 1} 张手牌「{self.card(int(card[0]), card[1])}」'
            return label + self.target(obs, target, enemy_order) if card[4] else label
        if action < N.ACT_END_TURN:
            discard = action >= N.ACT_DISCARD
            slot, target = ((action - N.ACT_DISCARD, 0) if discard
                            else divmod(action - N.ACT_POTION, 5))
            number = int(row(obs, 'global')[17 + slot])
            potion = self.name('potions', N.POTION_NAMES[number - 1], f'第 {slot + 1} 格药水')
            label = f'{"丢弃" if discard else "使用"}「{potion}」'
            if not discard and number and N.POTION_FACTS[number - 1, N.POTION_FACT_NAMES.index('targeted')]:
                label += self.target(obs, target, enemy_order)
            return label
        index = action - N.ACT_CHOOSE
        kind, a, b, price, *_ = map(int, row(obs, 'choices', index))
        kind = N.CHOICE_KINDS[kind]
        if kind in ('CARD', 'RELIC', 'POTION'):
            if kind == 'CARD':
                name = self.card(a, b)
            elif kind == 'RELIC':
                name = self.name('relics', N.RELIC_NAMES[a - 1], '遗物')
            else:
                name = self.name('potions', N.POTION_NAMES[a - 1], '药水')
            in_shop = int(row(obs, 'global')[6]) == N.SCREEN_NAMES.index('SHOP')
            return f'购买「{name}」，{price} 金币' if in_shop else f'选择「{name}」'
        if kind == 'MAP_NODE':
            return '前往首领战' if ROOMS.get(N.ROOM_NAMES[b - 1]) == '首领战' else (
                f'地图第 {a + 1} 列 · {ROOMS.get(N.ROOM_NAMES[b - 1], "房间")}')
        if kind == 'NEOW_OPTION':
            reward = NEOW_REWARDS[a - 1] if 0 < a <= len(NEOW_REWARDS) else '接受涅奥的祝福'
            cost = NEOW_COSTS[b - 1] if 0 < b <= len(NEOW_COSTS) else ''
            return f'第 {index + 1} 项 · {reward}' + (f'（代价：{cost}）' if cost else '')
        if kind == 'REST_OPTION':
            return REST_OPTIONS[a] if 0 <= a < len(REST_OPTIONS) else '选择休息处选项'
        if kind == 'EVENT_OPTION':
            if command:
                return self.command(command, choices)
            return f'选择第 {index + 1} 个事件选项'
        labels = {
            'GOLD': f'领取 {a} 金币', 'SINGING_BOWL': '歌唱碗：最大生命值 +2',
            'KEY': '领取绿宝石钥匙' if a == 1 else '领取蓝宝石钥匙', 'SKIP': '跳过或离开',
            'CARD_REMOVE': f'移除一张牌，{price} 金币', 'OPEN_CHEST': '打开宝箱',
            'MATCH_CARD': f'翻开第 {index + 1} 张牌',
        }
        return labels.get(kind, f'选择第 {index + 1} 项')

    def target(self, obs, target, enemy_order):
        number = int(row(obs, 'monsters', target)[0])
        name = self.name('monsters', monster_id(N.MONSTER_NAMES[number - 1]), '敌人') if number else '敌人'
        index = enemy_order.index(target) if target in enemy_order else target
        return f' → {name}（第 {index + 1} 位）'

