"""Entity attention, map CNN and candidate query scoring for STS1."""

import torch
from torch import nn
from sts_rl import native as N

from sts1_ppo.model import EntityPolicy, LAYOUT, SCREEN, masked_mean, mlp, scaled
from sts1_ppo.paper_model import AlphaDefectPolicy


class KaiwuPolicy(EntityPolicy):
    creature_embeddings = AlphaDefectPolicy.creature_embeddings
    pool = AlphaDefectPolicy.pool

    def __init__(self, d=128, layers=2, heads=4, action_preview=False, practice=False):
        super().__init__(d, layers, heads, action_preview=action_preview, practice_mode_embedding=practice)
        self.player_numbers = nn.Linear(N.N_PLAYER_BASE + 2 + LAYOUT['class'][2] - N.CLASS_DEFECT, d)
        self.monster_numbers = nn.Linear(N.MONSTER_BASE - 4, d)
        self.player_power_id = nn.Embedding(LAYOUT['player'][2] - N.N_PLAYER_BASE, d)
        self.monster_power_id = nn.Embedding(LAYOUT['monsters'][2] - N.MONSTER_BASE, d)
        self.power_amount = nn.Linear(1, d)
        self.bind_power = mlp(d, 2 * d, d)
        self.bind_move = mlp(d, d, d)
        self.intent_numbers = nn.Linear(2, d)
        self.pool_item = mlp(d, 2 * d, d)
        del self.pool_count
        self.pool_count = nn.Parameter(torch.zeros(5, d))
        for mixer in (self.bind_power, self.bind_move, self.pool_item):
            nn.init.zeros_(mixer[-1].weight)
            nn.init.zeros_(mixer[-1].bias)

        self.map_row = nn.Linear(2, d)
        self.map_cnn = nn.Sequential(
            nn.Conv2d(d, d // 2, 3, padding=1), nn.ReLU(),
            nn.Conv2d(d // 2, d, 3, padding=1), nn.ReLU(),
        )
        self.combat_actor = mlp(d, d, d)
        self.macro_actor = mlp(d, d, d)
        self.candidate = mlp(3 * d, 2 * d, d)
        self.logit_scale = d ** -0.5
        if practice:
            self.practice_critic = mlp(d, d, 1)
        self.register_buffer('action_kinds', torch.tensor([
            kind for kind, count in enumerate((N.ACT_POTION, N.ACT_DISCARD - N.ACT_POTION,
                                              N.ACT_END_TURN - N.ACT_DISCARD, 1, N.N_CHOICES, 1))
            for _ in range(count)
        ]), persistent=False)

    def map_records(self, nodes, map_valid, screen):
        positions = map_valid & (screen == SCREEN['MAP'])[:, None, None]
        maps = positions.any(dim=(1, 2)).nonzero(as_tuple=True)[0]
        if maps.numel():
            rows, cols = torch.meshgrid(torch.arange(15, device=nodes.device),
                                        torch.arange(7, device=nodes.device), indexing='ij')
            coordinates = self.map_row(torch.stack((rows / 14, cols / 6), dim=-1))
            grid = nodes[maps]
            neighbors = self.map_cnn(grid.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            nodes = nodes.index_copy(0, maps, grid + neighbors + coordinates)
        return nodes.flatten(1, 2), positions.flatten(1)

    def encode(self, obs, practice=None):
        core, valid, piles, choices, choice_valid, battle, screen, targets, potion_ids = self.records(obs, practice)
        tokens = torch.cat((*core, choices + self.type_embedding[12], torch.stack(piles, dim=1)), dim=1)
        valid = torch.cat((valid, choice_valid, valid.new_ones((len(obs), len(piles)))), dim=1)
        keep = valid.any(0)
        context = self.encoder(tokens[:, keep], src_key_padding_mask=~valid[:, keep])
        state = masked_mean(context, valid[:, keep]) + screen

        # Restore the native slots before gathering candidate sources and targets.
        slots = context.new_zeros(tokens.shape)
        slots[:, keep] = context
        sizes = [part.size(1) for part in core] + [choices.size(1), len(piles)]
        _, _, enemy, hand, potions, _, _, choices, _ = slots.split(sizes, dim=1)
        return state, battle, (enemy, hand, potions, choices, targets, potion_ids)

    def forward(self, obs, mask, previews=None, practice=None):
        state, battle, entities = self.encode(obs, practice)
        enemy, hand, potions, choices, hand_targets, potion_ids = entities
        row, action = mask.nonzero(as_tuple=True)
        kind = self.action_kinds[action]
        play, drink, discard, choose = (kind == i for i in (0, 1, 2, 4))
        hand_slot = (action // enemy.size(1)).clamp_max(hand.size(1) - 1)
        drink_slot = (action - N.ACT_POTION) // enemy.size(1)
        potion_slot = torch.where(drink, drink_slot, action - N.ACT_DISCARD).clamp(0, potions.size(1) - 1)
        choice_slot = (action - N.ACT_CHOOSE).clamp(0, choices.size(1) - 1)

        source = torch.where(play[:, None], hand[row, hand_slot], self.no_reference)
        source = torch.where((drink | discard)[:, None], potions[row, potion_slot], source)
        source = torch.where(choose[:, None], choices[row, choice_slot], source)
        targeted = ((play & hand_targets[row, hand_slot])
                    | (drink & battle[row] & self.potion_targeted[potion_ids[row, potion_slot]]))
        target = torch.where(targeted[:, None], enemy[row, action % enemy.size(1)], self.no_reference)
        action_features = self.action_kind(kind)
        if self.preview_projection is not None:
            action_features = action_features + self.preview_projection(scaled(previews[row, action]))
        keys = self.candidate(torch.cat((source, target, action_features), dim=-1))
        query = torch.where(battle[:, None], self.combat_actor(state), self.macro_actor(state))
        scores = (query[row] * keys).sum(dim=-1) * self.logit_scale
        logits = state.new_zeros(mask.shape).index_put((row, action), scores)
        return logits, self.value_heads(state, battle, practice)
