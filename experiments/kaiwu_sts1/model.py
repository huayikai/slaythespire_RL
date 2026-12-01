"""Section attention, map CNN and candidate query scoring for STS1."""

import torch
from torch import nn
from sts_rl import native as N

from sts1_ppo.model import EntityPolicy, SCREEN, masked_mean, mlp, scaled


class KaiwuPolicy(EntityPolicy):
    def __init__(self, d=128, layers=2, heads=4, action_preview=False, practice=False):
        super().__init__(d, layers, heads, action_preview=action_preview, practice_mode_embedding=practice)
        # The parent supplies the STS1 public entity embeddings and the value heads.
        del self.map_row
        self.map_cnn = nn.Sequential(
            nn.Conv2d(d, d // 2, 3, padding=1), nn.ReLU(),
            nn.Conv2d(d // 2, d, 3, padding=1), nn.ReLU(),
        )
        self.fusion = mlp(27 * d, 4 * d, d)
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
        rows = positions.any(dim=(1, 2)).nonzero(as_tuple=True)[0]
        result = nodes.new_zeros((len(nodes), nodes.size(-1)))
        if rows.numel():
            encoded = self.map_cnn(nodes[rows].permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
            result = result.index_copy(0, rows, masked_mean(encoded, positions[rows].flatten(1)))
        return result[:, None], positions.any(dim=(1, 2))[:, None]

    def encode(self, obs, practice=None):
        core, valid, piles, choices, choice_valid, battle, _, targets, potion_ids = self.records(obs, practice)
        sections = valid.split([part.size(1) for part in core], dim=1)
        visible = torch.stack([part.any(1) for part in sections], dim=1)
        always = valid.new_ones((len(obs), len(piles)))
        section_mask = torch.cat((visible, always, choice_valid.any(1, keepdim=True)), dim=1)
        groups = [masked_mean(part, mask) for part, mask in zip(core, sections)]
        groups.extend(piles)
        groups.append(masked_mean(choices + self.type_embedding[12], choice_valid))
        tokens = torch.stack(groups, dim=1)
        context = self.encoder(tokens, src_key_padding_mask=~section_mask)
        context = context.masked_fill(~section_mask.unsqueeze(-1), 0)
        state = self.fusion(torch.cat((tokens.flatten(1), context.flatten(1),
                                       masked_mean(context, section_mask)), dim=1))
        enemy = core[2] + context[:, 2:3]
        hand = core[3] + context[:, 3:4]
        potions = core[4] + context[:, 4:5]
        return state, battle, (enemy, hand, potions, choices + context[:, 12:13], targets, potion_ids)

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
