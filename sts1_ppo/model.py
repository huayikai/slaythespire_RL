"""Entity encoding and action scoring over the public STS1 observation."""

import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sts_rl import native as N

from .card_effects import card_features


LAYOUT = N.OBS_LAYOUT
CHOICE = dict(zip(N.CHOICE_KINDS, range(len(N.CHOICE_KINDS))))
SCREEN = dict(zip(N.SCREEN_NAMES, range(len(N.SCREEN_NAMES))))
BATTLE_COL = LAYOUT['global'][0] + 7
SCREEN_COL = LAYOUT['global'][0] + 6
ACTION_PREVIEW_W = 11

# Relics with genuine downsides, deck/hand/pool/route trade-offs, or special choice semantics:
# the policy keeps full freedom (including SKIP) whenever any of these appear on REWARDS.
TRADEOFF_RELIC_NAMES = frozenset({
    # Act 2 Cursed Tome books & event trade-off / negative relics
    'Necronomicon', 'Enchiridion', 'Nilrys Codex',
    'Mark Of The Bloom', 'Gremlin Visage', 'Nloths Hungry Face',
    'Spirit Poop', 'Mutagenic Strength', 'Warped Tongs',
    # Deck / hand / exhaust / ?-room / pool-altering relics
    'Dead Branch', 'Bottled Flame', 'Bottled Lightning', 'Bottled Tornado',
    'Juzu Bracelet', 'Tiny Chest', 'Ninja Scroll', 'Strange Spoon',
    'Brimstone', 'Prismatic Shard', 'Runic Capacitor',
    # Boss relics (handled on BOSS_RELIC screen; never auto-forced if seen on REWARDS)
    'Astrolabe', 'Black Blood', 'Black Star', 'Busted Crown', 'Calling Bell',
    'Coffee Dripper', 'Cursed Key', 'Ectoplasm', 'Empty Cage', 'Frozen Core',
    'Fusion Hammer', 'Holy Water', 'Hovering Kite', 'Inserter', 'Mark Of Pain',
    'Nuclear Battery', 'Pandoras Box', 'Philosophers Stone', 'Ring Of The Serpent',
    'Runic Cube', 'Runic Dome', 'Runic Pyramid', 'Sacred Bark', 'Slavers Collar',
    'Snecko Eye', 'Sozu', 'Tiny House', 'Velvet Choker', 'Violet Lotus', 'Wrist Blade',
    # Edge / sentinel entries
    'Neows Lament', 'Circlet', 'Red Circlet', 'Invalid',
})
CURSED_KEY_ID = N.RELIC_NAMES.index('Cursed Key') + 1
DREAM_CATCHER_ID = N.RELIC_NAMES.index('Dream Catcher') + 1
MARK_OF_THE_BLOOM_ID = N.RELIC_NAMES.index('Mark Of The Bloom') + 1
SOZU_ID = N.RELIC_NAMES.index('Sozu') + 1
SECRET_PORTAL_EVENT_ID = N.EVENT_NAMES.index('Secret Portal') + 1
# Block campfire Rest when HP is already >= 85% of max HP (or Mark Of The Bloom is held)
# and another productive campfire option (Smith/Recall/Lift/Toke/Dig) is available,
# unless Dream Catcher makes resting yield a card reward.
REST_HIGH_HP_RATIO = 0.85
_NO_DOWNSIDE_RELIC = np.array(
    [False] + [name not in TRADEOFF_RELIC_NAMES for name in N.RELIC_NAMES],
    dtype=np.bool_,
)


def env_signature():
    if N.OBS_VERSION != 5 or N.N_ACTIONS != 146:
        raise RuntimeError("Rebuild slaythespire_env for OBS_VERSION=5 and N_ACTIONS=146")
    vocab = [N.CARD_IDS, N.MONSTER_NAMES, N.POTION_NAMES, N.RELIC_NAMES, N.ROOM_NAMES,
             N.EVENT_NAMES, N.ENCOUNTER_NAMES, N.INTENT_NAMES, N.SCREEN_NAMES, N.CHOICE_KINDS,
             N.PLAYER_STATUS_NAMES, N.MONSTER_STATUS_NAMES, N.CHARACTERS, N.STANCE_NAMES, N.ORB_NAMES,
             N.CRITIC_MOVE_NAMES]
    schema = [N.OBS_VERSION, N.N_ACTIONS, LAYOUT, vocab]
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def block(obs, name):
    start, rows, width = LAYOUT[name]
    return obs[:, start:start + rows * width].reshape(-1, rows, width)


def _apply_act3_emerald_route_mask(obs, mask, choices, kinds):
    """In Act 3 of a Heart run, mask out map nodes that can no longer reach the Burning Elite."""
    g0 = LAYOUT['global'][0]
    act = obs[..., g0 + 4]
    emerald = obs[..., g0 + 13]
    bx = obs[..., g0 + 24]
    by = obs[..., g0 + 25]
    cur_y = obs[..., g0 + 11]
    screen = obs[..., SCREEN_COL]
    need = np.asarray(
        (screen == SCREEN['MAP'])
        & (act == 3)
        & (emerald <= 0)
        & (bx >= 0) & (bx < 7)
        & (by >= 0) & (by < 15)
        & (cur_y < by)
    )
    if not np.any(need):
        return
    m0 = LAYOUT['map'][0]
    for idx in np.ndindex(need.shape):
        if not need[idx]:
            continue
        bxi = int(bx[idx])
        byi = int(by[idx])
        next_y = int(cur_y[idx]) + 1
        if next_y < 0 or next_y > byi:
            continue
        edges = obs[idx + (slice(m0, m0 + 15 * 7 * 2),)].reshape(15, 7, 2)[:, :, 1].astype(np.int64)
        reach = np.zeros(7, dtype=np.bool_)
        reach[bxi] = True
        for r in range(byi - 1, next_y - 1, -1):
            e = edges[r]
            left = ((e & 1) != 0) & np.concatenate(([False], reach[:-1]))
            mid = ((e & 2) != 0) & reach
            right = ((e & 4) != 0) & np.concatenate((reach[1:], [False]))
            reach = left | mid | right
        c7 = choices[idx + (slice(0, 7),)]
        k7 = kinds[idx + (slice(0, 7),)]
        keep = c7 & (k7 == CHOICE['MAP_NODE']) & reach
        if keep.any():
            mask[idx + (slice(N.ACT_CHOOSE, N.ACT_CHOOSE + 7),)] = keep


def policy_action_mask(obs, legal):
    """Build combat selections by adding cards, prioritize free pickups, restrict potion discards,
    and enforce Act 3 last-chance Heart keys when --final-act is active."""
    start, rows, width = LAYOUT['choices']
    g0 = LAYOUT['global'][0]
    picked = obs[..., start + 3:start + rows * width:width] == 1
    in_battle = obs[..., BATTLE_COL:BATTLE_COL + 1] != 0
    mask = legal.copy()
    # Re-picking a selected card toggles it off in the simulator. Every ordered
    # selection is reachable by adding only, and the native mask governs confirm.
    mask[..., N.ACT_CHOOSE:N.ACT_CONFIRM] &= ~(in_battle & picked)

    # Free out-of-combat pickups (AlphaDefect #68/#162): claim strictly positive rewards
    # before deciding cards/potions/skip, without changing the native C++ action space.
    screen = obs[..., SCREEN_COL]
    act = obs[..., g0 + 4]
    cur_y = obs[..., g0 + 11]
    has_ruby = obs[..., g0 + 12] > 0
    has_emerald = obs[..., g0 + 13] > 0
    has_sapphire = obs[..., g0 + 14] > 0
    is_heart_run = (obs[..., g0 + 24] >= 0) | has_ruby | has_emerald | has_sapphire
    choices = mask[..., N.ACT_CHOOSE:N.ACT_CONFIRM]
    kinds = obs[..., start:start + rows * width:width].astype(np.int64)
    cids = np.clip(obs[..., start + 1:start + rows * width:width].astype(np.int64), 0, len(N.RELIC_NAMES))

    # 1) TREASURE room: always open free chest unless player holds Cursed Key
    #    (except Act 3 guaranteed Floor 43 chest when Sapphire Key is still missing in a Heart run).
    r_start, r_rows, r_width = LAYOUT['relics']
    relic_ids = obs[..., r_start:r_start + r_rows * r_width:r_width]
    has_cursed_key = (relic_ids == CURSED_KEY_ID).any(axis=-1)
    must_open_act3_chest = is_heart_run & (act == 3) & (cur_y == 8) & (~has_sapphire)
    open_chest = choices & (kinds == CHOICE['OPEN_CHEST'])
    force_chest = (screen == SCREEN['TREASURE']) & ((~has_cursed_key) | must_open_act3_chest) & open_chest.any(axis=-1)
    if np.any(force_chest):
        forced = np.zeros_like(mask)
        forced[..., N.ACT_CHOOSE:N.ACT_CONFIRM] = open_chest
        mask = np.where(force_chest[..., None], forced, mask)
        choices = mask[..., N.ACT_CHOOSE:N.ACT_CONFIRM]

    # 2) REWARDS screen: prioritize GOLD, free Emerald Key (cid==1), and no-downside RELICs.
    #    When Sapphire Key (cid==2) is present, keep Relic vs Key unconstrained in Acts 1-2,
    #    and enforce Sapphire Key in Act 3 once free gold/emerald are claimed.
    free_emerald = choices & (kinds == CHOICE['KEY']) & (cids == 1)
    sapphire_choice = choices & (kinds == CHOICE['KEY']) & (cids == 2)
    has_sapphire_choice = sapphire_choice.any(axis=-1)
    free_gold = choices & (kinds == CHOICE['GOLD'])
    free_relic = choices & (kinds == CHOICE['RELIC']) & _NO_DOWNSIDE_RELIC[cids] & (~has_sapphire_choice[..., None])
    free_pickup = free_gold | free_emerald | free_relic
    force_reward = (screen == SCREEN['REWARDS']) & free_pickup.any(axis=-1)
    if np.any(force_reward):
        forced = np.zeros_like(mask)
        forced[..., N.ACT_CHOOSE:N.ACT_CONFIRM] = free_pickup
        mask = np.where(force_reward[..., None], forced, mask)
        choices = mask[..., N.ACT_CHOOSE:N.ACT_CONFIRM]

    force_act3_sapphire = (
        (screen == SCREEN['REWARDS'])
        & (~force_reward)
        & (act == 3)
        & (~has_sapphire)
        & has_sapphire_choice
    )
    if np.any(force_act3_sapphire):
        forced = np.zeros_like(mask)
        forced[..., N.ACT_CHOOSE:N.ACT_CONFIRM] = sapphire_choice
        mask = np.where(force_act3_sapphire[..., None], forced, mask)
        choices = mask[..., N.ACT_CHOOSE:N.ACT_CONFIRM]

    # 3) REST screen:
    #    a) In Act 3 final campfire (row 14, Floor 49), enforce Recall (cid==2) if Ruby Key is missing.
    #    b) Otherwise disallow wasteful resting when HP is already abundant (>= REST_HIGH_HP_RATIO)
    #       or Mark Of The Bloom prevents healing, if another productive campfire option is legal.
    is_rest_screen = screen == SCREEN['REST']
    if np.any(is_rest_screen):
        is_rest_opt = choices & (kinds == CHOICE['REST_OPTION'])
        recall_opt = is_rest_opt & (cids == 2)
        force_act3_ruby = is_rest_screen & (act == 3) & (cur_y == 14) & (~has_ruby) & recall_opt.any(axis=-1)
        if np.any(force_act3_ruby):
            forced = np.zeros_like(mask)
            forced[..., N.ACT_CHOOSE:N.ACT_CONFIRM] = recall_opt
            mask = np.where(force_act3_ruby[..., None], forced, mask)
            choices = mask[..., N.ACT_CHOOSE:N.ACT_CONFIRM]
            is_rest_opt = choices & (kinds == CHOICE['REST_OPTION'])
        rest_heal = is_rest_opt & (cids == 0)
        other_productive = is_rest_opt & (cids >= 1) & (cids <= 5)
        hp = obs[..., g0]
        max_hp = np.maximum(obs[..., g0 + 1], 1.0)
        has_dream_catcher = (relic_ids == DREAM_CATCHER_ID).any(axis=-1)
        has_bloom = (relic_ids == MARK_OF_THE_BLOOM_ID).any(axis=-1)
        block_rest = (
            is_rest_screen
            & (~force_act3_ruby)
            & (~has_dream_catcher)
            & ((hp >= max_hp * REST_HIGH_HP_RATIO) | has_bloom)
            & rest_heal.any(axis=-1)
            & other_productive.any(axis=-1)
        )
        if np.any(block_rest):
            mask[..., N.ACT_CHOOSE:N.ACT_CONFIRM] = np.where(
                block_rest[..., None], choices & (~rest_heal), choices
            )
            choices = mask[..., N.ACT_CHOOSE:N.ACT_CONFIRM]

    # 3c) Act 3 Heart routing: enforce paths that can still reach the Burning Elite when Emerald Key
    #     is missing, and prevent Secret Portal from skipping directly to Boss while missing keys.
    _apply_act3_emerald_route_mask(obs, mask, choices, kinds)
    missing_any_key = ~(has_ruby & has_emerald & has_sapphire)
    block_portal = (
        (screen == SCREEN['EVENT'])
        & is_heart_run
        & missing_any_key
        & (obs[..., g0 + 9] == SECRET_PORTAL_EVENT_ID)
        & mask[..., N.ACT_CHOOSE]
        & mask[..., N.ACT_CHOOSE + 1]
    )
    if np.any(block_portal):
        mask[..., N.ACT_CHOOSE] = np.where(block_portal, False, mask[..., N.ACT_CHOOSE])

    # 4) Potion discard (AlphaDefect RunSession.cs): disallow discarding potions in combat and
    #    out of combat unless potion slots are full, Sozu is not held, and a new potion is
    #    obtainable on the current screen (unclaimed REWARDS potion or affordable SHOP potion).
    discards = mask[..., N.ACT_DISCARD:N.ACT_END_TURN]
    if np.any(discards):
        pot_cap = obs[..., g0 + 16]
        pot_count = (obs[..., g0 + 17:g0 + 22] > 0).sum(axis=-1)
        potions_full = (pot_cap > 0) & (pot_count >= pot_cap)
        has_sozu = (relic_ids == SOZU_ID).any(axis=-1)
        is_potion_choice = kinds == CHOICE['POTION']
        reward_has_potion = (screen == SCREEN['REWARDS']) & is_potion_choice.any(axis=-1)
        gold = obs[..., g0 + 2]
        cprices = obs[..., start + 3:start + rows * width:width]
        shop_has_potion = (
            (screen == SCREEN['SHOP'])
            & (is_potion_choice & (cprices >= 0) & (cprices <= gold[..., None])).any(axis=-1)
        )
        allow_discard = (~in_battle[..., 0]) & potions_full & (~has_sozu) & (reward_has_potion | shop_has_potion)
        other_valid = (
            mask[..., :N.ACT_DISCARD].any(axis=-1)
            | mask[..., N.ACT_END_TURN:].any(axis=-1)
        )
        block_discard = discards.any(axis=-1) & (~allow_discard) & other_valid
        if np.any(block_discard):
            mask[..., N.ACT_DISCARD:N.ACT_END_TURN] = np.where(block_discard[..., None], False, discards)
    return mask


def public_map(obs):
    nodes = block(obs, 'map').reshape(-1, 15, 7, 2).long()
    rooms = nodes[..., 0]
    # Regular rows use three local edge bits. Row 14 points to the boss,
    # whose fixed center column can produce an out-of-range shift in Env::observe.
    regular = nodes[:, :14, :, 1].bitwise_and(7)
    boss_edge = torch.where(rooms[:, 14:15] > 0, 8, 0)
    return rooms, torch.cat((regular, boss_edge), dim=1)


def scaled(x):
    return x.sign() * torch.log1p(x.abs()) / 4


def mlp(ins, hidden, out):
    return nn.Sequential(nn.Linear(ins, hidden), nn.GELU(), nn.Linear(hidden, out))


def masked_mean(x, valid):
    return (x * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(1, keepdim=True).clamp_min(1)


def distribution(logits, mask):
    # Call only on actionable observations. Value-only calls can use terminal frames.
    return torch.distributions.Categorical(logits=logits.float().masked_fill(~mask.bool(), -torch.inf),
                                           validate_args=False)


class FlatPolicy(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        env_signature()
        self.encoder = mlp(N.OBS_SIZE - 1, hidden, hidden)
        self.actor = nn.Linear(hidden, N.N_ACTIONS)
        self.critic = nn.Linear(hidden, 1)
        self.practice_critic = None

    def encode(self, obs):
        # Column 30 is unnecessary and can contain a debug-only RNG counter.
        start, rows, width = LAYOUT['map']
        rooms, edges = public_map(obs)
        map_numbers = torch.stack((rooms, edges), dim=-1).flatten(1)
        clean = torch.cat((obs[:, :30], obs[:, 31:start], map_numbers, obs[:, start + rows * width:]), dim=1)
        return self.encoder(scaled(clean))

    def forward(self, obs, mask, previews=None, practice=None):
        x = self.encode(obs)
        return self.actor(x), self.value_heads(x, practice)

    def value_heads(self, state, practice):
        value = self.critic(state).squeeze(-1)
        if practice is not None:
            value = torch.where(practice, self.practice_critic(state).squeeze(-1), value)
        return value

    def value(self, obs, practice=None):
        return self.value_heads(self.encode(obs), practice)


class EntityPolicy(nn.Module):
    """Shared attention encoder, two candidate heads and two scalar value heads."""

    def __init__(self, d=128, layers=2, heads=4, content_prior=True, action_preview=False,
                 practice_mode_embedding=False):
        super().__init__()
        env_signature()
        if action_preview and (getattr(N, 'ACTION_PREVIEW_VERSION', None) != 2
                               or getattr(N, 'ACTION_PREVIEW_W', None) != ACTION_PREVIEW_W):
            raise RuntimeError('--action-preview requires rebuilding the updated slaythespire_env (ACTION_PREVIEW_VERSION=2)')
        self.card_id = nn.Embedding(len(N.CARD_NAMES) + 1, d, padding_idx=0)
        self.upgrade = nn.Embedding(2, d)
        self.monster_id = nn.Embedding(len(N.MONSTER_NAMES) + 1, d, padding_idx=0)
        self.intent = nn.Embedding(len(N.INTENT_NAMES) + 1, d, padding_idx=0)
        self.monster_prev_move = nn.Embedding(len(N.CRITIC_MOVE_NAMES), d, padding_idx=0)
        self.potion_id = nn.Embedding(len(N.POTION_NAMES) + 1, d, padding_idx=0)
        self.relic_id = nn.Embedding(len(N.RELIC_NAMES) + 1, d, padding_idx=0)
        self.event_id = nn.Embedding(len(N.EVENT_NAMES) + 1, d, padding_idx=0)
        self.boss_id = nn.Embedding(len(N.ENCOUNTER_NAMES) + 1, d, padding_idx=0)
        self.room_id = nn.Embedding(len(N.ROOM_NAMES) + 1, d, padding_idx=0)
        self.character = nn.Embedding(len(N.CHARACTERS) + 1, d, padding_idx=0)
        self.screen = nn.Embedding(len(N.SCREEN_NAMES), d)
        self.stance = nn.Embedding(len(N.STANCE_NAMES), d)
        self.orb_id = nn.Embedding(len(N.ORB_NAMES) + 1, d, padding_idx=0)
        self.orb_numbers = nn.Linear(3, d)
        self.choice_kind = nn.Embedding(len(CHOICE), d, padding_idx=0)
        self.action_kind = nn.Embedding(6, d)
        self.type_embedding = nn.Parameter(torch.zeros(13, d))
        self.global_numbers = nn.Linear(20, d)
        self.player_numbers = nn.Linear(LAYOUT['player'][2] + 2 + LAYOUT['class'][2] - N.CLASS_DEFECT, d)
        self.monster_numbers = nn.Linear(LAYOUT['monsters'][2] - 3, d)
        self.hand_numbers = nn.Linear(LAYOUT['hand'][2] - 1, d)
        self.pile_card_numbers = nn.Linear(1, d, bias=False)
        self.relic_counter = nn.Linear(1, d)
        self.choice_numbers = nn.Linear(10, d)
        self.map_edges = nn.Embedding(9, d)
        self.map_row = nn.Linear(7 * d + 1, d)
        self.pool_item = mlp(d, d, d)
        self.pool_count = nn.Linear(1, d, bias=False)
        layer = nn.TransformerEncoderLayer(d, heads, d * 2, dropout=0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.combat_actor = mlp(4 * d, 2 * d, 1)
        self.macro_actor = mlp(4 * d, 2 * d, 1)
        self.combat_value = mlp(d, d, 1)
        self.macro_value = mlp(d, d, 1)
        self.practice_critic = None
        self.no_reference = nn.Parameter(torch.zeros(d))
        self.content_prior = content_prior
        # Same enum-based target rule as Env::isValid / potionRequiresTarget.
        target_names = {'Fear Potion', 'Fire Potion', 'Poison Potion', 'Weak Potion'}
        if not target_names.issubset(N.POTION_NAMES):
            raise RuntimeError('Unexpected STS1 potion table')
        self.register_buffer('potion_targeted', torch.tensor([False] + [name in target_names for name in N.POTION_NAMES]))
        if content_prior:
            self._add_content('card', card_features(N.CARD_IDS, N.CARD_FACT_NAMES, N.CARD_FACTS))
            self._add_content('potion', N.POTION_FACTS)
            self._add_content('relic', N.RELIC_FACTS)
        self.preview_projection = None
        if action_preview:
            self.preview_projection = nn.Linear(ACTION_PREVIEW_W, d, bias=False)
            nn.init.zeros_(self.preview_projection.weight)
        self.mode_embedding = None
        if practice_mode_embedding:
            # Keep full-run mode at zero and preserve the initial policy in both modes.
            self.mode_embedding = nn.Embedding(2, d, padding_idx=0, _weight=torch.zeros(2, d))

    def _add_content(self, name, facts):
        facts = torch.from_numpy(np.array(facts, dtype=np.float32, copy=True))
        padding = torch.zeros_like(facts[..., :1, :])
        self.register_buffer(f'{name}_facts', scaled(torch.cat((padding, facts), dim=-2)))
        proj = nn.Linear(facts.shape[-1], self.card_id.embedding_dim, bias=False)
        nn.init.zeros_(proj.weight)
        setattr(self, f'{name}_prior', proj)
        if not hasattr(self, '_content_cache'):
            self._content_cache = {}

    def _project_content(self, name):
        """Project the static lookup table once per forward (and cache under no_grad)."""
        proj = getattr(self, f'{name}_prior')
        facts = getattr(self, f'{name}_facts')
        w = proj.weight
        if torch.is_grad_enabled():
            return proj(facts.to(w.dtype))
        key = (w.data_ptr(), w._version, w.dtype, w.device)
        cached = self._content_cache.get(name)
        if cached is None or cached[0] != key:
            table = proj(facts.to(w.dtype))
            self._content_cache[name] = (key, table)
            return table
        return cached[1]

    def cards(self, ids, up):
        x = self.card_id(ids) + self.upgrade(up)
        if self.content_prior:
            table = self._project_content('card')
            flat_ids = torch.where(ids.ne(0), up * table.size(1) + ids, 0)
            x = x + F.embedding(flat_ids, table.reshape(-1, table.size(-1)).to(x.dtype), padding_idx=0)
        return x

    def potions(self, ids):
        x = self.potion_id(ids)
        if self.content_prior:
            x = x + F.embedding(ids, self._project_content('potion').to(x.dtype), padding_idx=0)
        return x

    def relics(self, ids):
        x = self.relic_id(ids)
        if self.content_prior:
            x = x + F.embedding(ids, self._project_content('relic').to(x.dtype), padding_idx=0)
        return x

    def _pool_mean(self, x, valid):
        row, col = valid.nonzero(as_tuple=True)
        vx = x[row, col]
        vx = vx + self.pool_item(vx).to(vx.dtype)
        summed = x.new_zeros(x.size(0), x.size(2)).index_add(0, row, vx)
        return summed / valid.sum(1, keepdim=True).clamp_min(1).to(x.dtype)

    def pool(self, x, valid, kind):
        mean = self._pool_mean(x, valid)
        count = valid.sum(1, keepdim=True).float().log1p()
        return mean + self.pool_count(count) + self.type_embedding[kind]

    def choice_encoding(self, q, screen, battle, g, nodes, pos):
        kinds = q[..., 0].long()
        card = kinds == CHOICE['CARD']
        matching = kinds == CHOICE['MATCH_CARD']
        relic = kinds == CHOICE['RELIC']
        potion = kinds == CHOICE['POTION']
        map_pick = kinds == CHOICE['MAP_NODE']
        ids = q[..., 1].long()
        row = (g[:, 11].long() + 1).clamp(0, 14)
        col = torch.where(map_pick, ids, 0).clamp(0, 6)
        map_vec = nodes.flatten(1, 2).gather(1, (row[:, None] * 7 + col).unsqueeze(-1).expand(-1, -1, nodes.size(-1)))
        map_vec = map_vec * (map_pick & (g[:, 11:12] < 14)).unsqueeze(-1)
        content = self.cards(torch.where(card | matching, ids, 0).clamp_min(0), (card & (q[..., 2] > 0)).long())
        content = content * (card | matching).unsqueeze(-1)
        content = content + self.relics(torch.where(relic, ids, 0)) + self.potions(torch.where(potion, ids, 0))
        content = content + self.room_id(torch.where(map_pick, q[..., 2].long(), 0)) + map_vec
        offer = q[..., N.CHOICE_EVENT:]
        offered_card = offer[..., 3].long()
        content = content + self.cards(offered_card, offer[..., 4].long()) * offered_card.ne(0).unsqueeze(-1)
        content = content + self.potions(offer[..., 5].long()) + self.relics(offer[..., 6].long())
        # Choice columns vary by screen: e.g. price in shop, picked flag in a combat grid.
        amount = torch.where(card | matching | relic | potion, 0.0, q[..., 1])
        detail = torch.where(map_pick, 0.0, q[..., 2])
        price = torch.where((screen == SCREEN['SHOP'])[:, None], q[..., 3], 0.0)
        other = q[..., 3] - price
        ordered = battle[:, None] | (screen == SCREEN['CARD_SELECT'])[:, None] | matching | (kinds == 0)
        nums = torch.stack((amount, detail, price, other, q[..., 4], q[..., 5], pos * ordered), dim=-1)
        nums = torch.cat((nums, offer[..., :3]), dim=-1)
        valid = (kinds != 0) | (q[..., 5] > 0)
        return self.choice_kind(kinds) + content + self.choice_numbers(scaled(nums)), valid

    def creature_embeddings(self, player, extra, cls, monsters):
        player_x = self.player_numbers(scaled(torch.cat((player, extra), dim=1)))
        enemy = (self.monster_id(monsters[..., 0].long())
                 + self.intent(monsters[..., 7].long())
                 + self.monster_prev_move(monsters[..., 10].long()))
        enemy = enemy + self.monster_numbers(
            scaled(torch.cat((monsters[..., 1:7], monsters[..., 8:10], monsters[..., 11:]), dim=-1)))
        return player_x + self.stance(cls[:, 1].long()), enemy

    def map_records(self, nodes, map_valid, screen):
        row_pos = torch.arange(15, device=nodes.device).expand(nodes.size(0), 15).unsqueeze(-1) / 14
        rows = self.map_row(torch.cat((nodes.flatten(2), row_pos), dim=-1))
        return rows, map_valid.any(dim=2) & (screen == SCREEN['MAP'])[:, None]

    def records(self, obs, practice):
        g = block(obs, 'global')[:, 0]
        cls = block(obs, 'class')[:, 0]
        battle = g[:, 7].bool()
        screen = g[:, 6].long()
        screen_emb = self.screen(screen)
        glob = torch.cat((g[:, :6], g[:, 10:15], g[:, 16:17], g[:, 22:30]), dim=1)
        glob = self.global_numbers(scaled(glob)) + screen_emb + self.character(cls[:, 0].long())
        glob = glob + self.event_id(g[:, 9].long()) + self.boss_id(g[:, 15].long()) + self.room_id(g[:, 8].long())
        if self.mode_embedding is not None and practice is not None:
            glob = glob + self.mode_embedding(practice.long())
        player = block(obs, 'player')[:, 0]
        monsters = block(obs, 'monsters')
        cls_tail = cls[:, N.CLASS_RETAIN + LAYOUT['hand'][1]:]
        extra = torch.cat((cls[:, 2:3], cls_tail[:, :1], cls[:, N.CLASS_DEFECT:]), dim=1)
        player, enemy = self.creature_embeddings(player, extra, cls, monsters)
        # Each pending selection adds copies at turn start, even for identical cards.
        nightmares = cls_tail[:, 1:13].reshape(-1, 4, 3)
        pending_copies = self.cards(nightmares[..., 0].long(), nightmares[..., 1].long())
        player = player + (pending_copies * scaled(nightmares[..., 2:3])).sum(dim=1)
        monster_ids = monsters[..., 0].long()
        hand = block(obs, 'hand')
        hand_ids = hand[..., 0].long()
        retain = cls[:, N.CLASS_RETAIN:N.CLASS_RETAIN + hand.size(1)]
        hand_x = self.cards(hand_ids, hand[..., 1].long())
        hand_x = hand_x + self.hand_numbers(scaled(torch.cat((hand[..., 2:], retain.unsqueeze(-1)), dim=-1)))
        potion_ids = g[:, 17:22].long()
        pots = self.potions(potion_ids)
        orbs = cls[:, N.CLASS_ORBS:N.CLASS_ORBS + N.MAX_ORBS * N.ORB_W].reshape(-1, N.MAX_ORBS, N.ORB_W)
        orb_pos = torch.arange(N.MAX_ORBS, device=obs.device).expand_as(orbs[..., 0])
        orb_x = self.orb_id(orbs[..., 0].long()) + self.orb_numbers(scaled(torch.cat((orbs[..., 1:], orb_pos[..., None]), dim=-1)))
        rooms, edges = public_map(obs)
        map_valid = rooms > 0
        nodes = self.room_id(rooms) + self.map_edges(edges)
        nodes = nodes * map_valid.unsqueeze(-1)
        rows, route_valid = self.map_records(nodes, map_valid, screen)
        q = block(obs, 'choices')
        qpos = torch.arange(q.size(1), device=obs.device).expand_as(q[..., 0])
        choices, choice_valid = self.choice_encoding(q, screen, battle, g, nodes, qpos)
        piles = []
        for i, name in enumerate(('draw', 'discard', 'exhaust', 'deck')):
            pile = block(obs, name)
            cards = self.cards(pile[..., 0].long(), pile[..., 1].long())
            cards = cards + self.pile_card_numbers(scaled(pile[..., 2:3]))
            piles.append(self.pool(cards, pile[..., 0] > 0, 7 + i))
        relic = block(obs, 'relics')
        relic_x = self.relics(relic[..., 0].long()) + self.relic_counter(scaled(relic[..., 1:2]))
        piles.append(self.pool(relic_x, relic[..., 0] > 0, 11))
        core = (glob[:, None], player[:, None], enemy, hand_x, pots, orb_x, rows)
        core = [x + self.type_embedding[i] for i, x in enumerate(core)]
        valid = torch.cat((torch.ones_like(battle[:, None]), battle[:, None], monster_ids != 0,
                           hand_ids != 0, potion_ids != 0, orb_pos < cls[:, 2:3],
                           route_valid), dim=1)
        return core, valid, piles, choices, choice_valid, battle, screen_emb, hand[..., 4].bool(), potion_ids

    def encode(self, obs, practice=None):
        core, valid, piles, choices, choice_valid, battle, screen_emb, hand_targets, potion_ids = self.records(obs, practice)
        piles.append(self.pool(choices, choice_valid, 12))
        valid = torch.cat((valid, valid.new_ones(valid.size(0), len(piles))), dim=1)
        tokens = torch.cat((*core, torch.stack(piles, dim=1)), dim=1)
        ctx = self.encoder(tokens, src_key_padding_mask=~valid)
        state = masked_mean(ctx, valid) + screen_emb
        offset = [x.size(1) for x in core]
        _, _, enemy_ctx, hand_ctx, pot_ctx, _, _, _ = ctx.split(offset + [len(piles)], dim=1)
        return state, battle, (enemy_ctx, hand_ctx, pot_ctx, choices, hand_targets, potion_ids)

    def value_heads(self, state, battle, practice=None):
        value = torch.where(battle, self.combat_value(state).squeeze(-1), self.macro_value(state).squeeze(-1))
        if practice is not None:
            value = torch.where(practice, self.practice_critic(state).squeeze(-1), value)
        return value

    def value(self, obs, practice=None):
        state, battle, _ = self.encode(obs, practice)
        return self.value_heads(state, battle, practice)

    def candidate_references(self, state, battle, entities):
        enemy, hand, pots, choices, hand_targets, pot_ids = entities
        # Candidate ordering is the native action ordering. The second reference is the target.
        targets = enemy.size(1)
        none = self.no_reference.expand_as(state)[:, None]
        all_targets = enemy[:, None].expand(-1, hand.size(1), -1, -1)
        card_targets = torch.where(hand_targets[:, :, None, None], all_targets, none[:, :, None])
        targeted_potion = self.potion_targeted[pot_ids] & battle[:, None]
        pot_targets = torch.where(targeted_potion[:, :, None, None], enemy[:, None], none[:, :, None])
        source = torch.cat((hand.repeat_interleave(targets, dim=1), pots.repeat_interleave(targets, dim=1),
                            pots, none, choices, none), dim=1)
        target = torch.cat((card_targets.flatten(1, 2), pot_targets.flatten(1, 2),
                            none.expand(-1, pots.size(1) + choices.size(1) + 2, -1)), dim=1)
        return source, target

    def forward(self, obs, mask, previews=None, practice=None):
        state, battle, entities = self.encode(obs, practice)
        source, target = self.candidate_references(state, battle, entities)
        sizes = (N.ACT_POTION, N.ACT_DISCARD - N.ACT_POTION, N.ACT_END_TURN - N.ACT_DISCARD,
                 1, N.N_CHOICES, 1)
        kind = torch.cat([self.action_kind.weight[i:i + 1].expand(n, -1) for i, n in enumerate(sizes)])
        row, action = mask.nonzero(as_tuple=True)
        action_features = kind[action]
        if self.preview_projection is not None:
            action_features = action_features + self.preview_projection(scaled(previews[row, action]))
        x = torch.cat((source[row, action], target[row, action], action_features, state[row]), dim=-1)
        score = torch.where(battle[row], self.combat_actor(x).squeeze(-1), self.macro_actor(x).squeeze(-1))
        logits = state.new_zeros(mask.shape).index_put((row, action), score)
        return logits, self.value_heads(state, battle, practice)


def build_model(model, d, layers, heads, content_prior, action_preview=False, practice_mode_embedding=False,
                character='ironclad', recycle=False, future_head=True, hl_detach=False):
    if model == 'mlp':
        return FlatPolicy(hidden=2 * d)
    if model == 'entity':
        return EntityPolicy(d=d, layers=layers, heads=heads, content_prior=content_prior,
                            action_preview=action_preview, practice_mode_embedding=practice_mode_embedding)
    if model == 'alphadefect':
        from .paper_model import AlphaDefectPolicy
        return AlphaDefectPolicy(d, layers, heads, content_prior, action_preview, character,
                                 recycle=recycle, future_head=future_head, hl_detach=hl_detach)
    raise ValueError(f'Unknown model {model!r}')
