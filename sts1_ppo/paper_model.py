"""AlphaDefect Figure 3 and Appendix B network on STS1 observation records."""

import torch
from torch import nn
from torch.nn import functional as F

from sts_rl import native as N

from .model import CHOICE, LAYOUT, SCREEN, EntityPolicy, block, masked_mean, mlp, scaled


HL_BINS = 128
FUTURE_HORIZON = 12
RELIC_LOOKAHEAD = 5


class AlphaDefectPolicy(EntityPolicy):
    def __init__(self, d=256, layers=6, heads=4, content_prior=True, action_preview=False, character='ironclad',
                 recycle=False, future_head=True, hl_detach=False):
        super().__init__(d, layers, heads, content_prior, action_preview)
        if getattr(N, 'CRITIC_INPUT_VERSION', None) != 3:
            raise RuntimeError('Rebuild slaythespire_env for AlphaDefect critic input version 3')
        self.heads = heads
        self.hl_detach = hl_detach
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.pool_item = mlp(d, 2 * d, d)
        nn.init.zeros_(self.pool_item[-1].weight)
        nn.init.zeros_(self.pool_item[-1].bias)
        self.pool_count = nn.Parameter(torch.zeros(5, d))
        self.map_row = nn.Linear(2, d)
        self.decision_mode = nn.Embedding(2, d)
        self.decision_task = nn.Linear(3, d)

        self.player_numbers = nn.Linear(N.N_PLAYER_BASE + 2 + LAYOUT['class'][2] - N.CLASS_DEFECT, d)
        # Monsters base: [1..6] stats + [11] publicMiscInfo = 7 numeric features (id/intent/dmg/hits/prev_move separate).
        self.monster_numbers = nn.Linear(N.MONSTER_BASE - 5, d)
        self.player_power_id = nn.Embedding(LAYOUT['player'][2] - N.N_PLAYER_BASE, d)
        self.monster_power_id = nn.Embedding(LAYOUT['monsters'][2] - N.MONSTER_BASE, d)
        self.power_amount = nn.Linear(1, d)
        self.bind_power = mlp(d, 2 * d, d)
        self.bind_move = mlp(d, d, d)
        for bind in (self.bind_power, self.bind_move):
            nn.init.zeros_(bind[-1].weight)
            nn.init.zeros_(bind[-1].bias)
        self.intent_numbers = nn.Linear(2, d)

        self.candidate_id = nn.Embedding(4096, d, padding_idx=0)
        self.candidate_numbers = nn.Linear(4, d)
        self.choice_action_kind = nn.Embedding(len(CHOICE), d, padding_idx=0)
        self.combat_value = mlp(2 * d, 2 * d, 1)
        self.macro_value = mlp(2 * d, 2 * d, 1)
        self.combat_hl = mlp(2 * d, 2 * d, HL_BINS)
        self.macro_hl = mlp(2 * d, 2 * d, HL_BINS)
        for head in (self.combat_hl, self.macro_hl):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        edges = torch.linspace(-2.5, 8.0, HL_BINS + 1)
        self.register_buffer('hl_edges', edges)
        self.register_buffer('hl_centers', 0.5 * (edges[:-1] + edges[1:]))
        self.register_buffer('hl_beta', torch.zeros(()))
        self.combat_outcome = mlp(2 * d, 2 * d, 2)
        self.priv_draw = nn.Linear(d, d)
        self.priv_move = nn.Embedding(len(N.CRITIC_MOVE_NAMES), d, padding_idx=0)
        self.priv_move_slot = nn.Embedding(N.CRITIC_INPUT_LAYOUT[1], d)
        self.priv_move_out = nn.Linear(d, d, bias=False)

        # Compact upcoming future content: 6 normal + 4 elite + 2 boss encounters + front 5 of each of 5 relic pools.
        self.relic_pool_w = len(N.RELIC_NAMES)
        self.future_enc_offset = 0
        self.future_relic_offset = len(N.ENCOUNTER_NAMES)
        n_future_slots = 12 + 5 * RELIC_LOOKAHEAD
        self.future_content_id = nn.Embedding(self.future_relic_offset + self.relic_pool_w + 1, 64, padding_idx=0)
        self.future_content_slot = nn.Embedding(n_future_slots, 32)
        self.register_buffer('future_slots', torch.arange(n_future_slots), persistent=False)
        self.future_content = mlp(96, d, d)
        nn.init.zeros_(self.priv_move_out.weight)
        nn.init.zeros_(self.future_content[-1].weight)
        nn.init.zeros_(self.future_content[-1].bias)

        self.future_readout = None
        self.future_score = None
        if future_head:
            self.future_readout = mlp(4 * d, d // 2, 5)
            self.future_score = mlp(5, 32, 1)
            self.register_buffer('future_target_std', torch.ones(5))
            nn.init.zeros_(self.future_score[-1].weight)
            nn.init.zeros_(self.future_score[-1].bias)
        self.recycle = bool(recycle)
        if self.recycle:
            self.recycle_source = nn.Linear(6, d)
            self.recycle_target = nn.Linear(6, d)
            self.recycle_candidate = nn.Linear(6, d)
            self.recycle_pool = nn.Linear(4, d)
            for layer_rcy in (self.recycle_source, self.recycle_target, self.recycle_candidate, self.recycle_pool):
                nn.init.zeros_(layer_rcy.weight)
                nn.init.zeros_(layer_rcy.bias)
        self._use_packed = hasattr(torch.nested, 'nested_tensor_from_jagged')

    def future_head_params(self):
        if self.future_readout is None:
            return []
        return list(self.future_readout.parameters()) + list(self.future_score.parameters())

    def own_clip_groups(self):
        """Auxiliary head parameter groups clipped independently from policy/trunk (AlphaDefect head_own_clip)."""
        groups = [
            list(self.combat_hl.parameters()) + list(self.macro_hl.parameters()),
            list(self.combat_outcome.parameters()),
        ]
        fh = self.future_head_params()
        if fh:
            groups.append(fh)
        return groups

    def pool(self, x, valid, kind):
        mean = self._pool_mean(x, valid)
        count = valid.sum(1, keepdim=True).float().log1p()
        return mean + self.type_embedding[kind] + count.to(mean.dtype) * self.pool_count[kind - 7]

    def creature_embeddings(self, player, extra, cls, monsters):
        p = player[..., N.N_PLAYER_BASE:]
        m = monsters[..., N.MONSTER_BASE:]
        d = self.player_power_id.embedding_dim
        amounts = torch.cat((p, m.flatten(1)), dim=1)
        present = amounts.nonzero(as_tuple=True)
        row, stat = present
        is_player = stat < p.size(1)
        mob_stat = (stat - p.size(1)).clamp_min(0)
        power = torch.where(is_player[:, None], self.player_power_id(stat.clamp_max(p.size(1) - 1)),
                            self.monster_power_id(mob_stat % m.size(2)))
        power = power + self.power_amount(scaled(amounts[present].unsqueeze(-1)))
        owner = torch.where(is_player, 0, 1 + mob_stat // m.size(2))
        dest = row * (m.size(1) + 1) + owner
        attached = power.new_zeros(player.size(0) * (m.size(1) + 1), d)
        attached = attached.index_add(0, dest, power + self.bind_power(power).to(power.dtype)).reshape(player.size(0), -1, d)
        player_x = self.player_numbers(scaled(torch.cat((player[..., :N.N_PLAYER_BASE], extra), dim=1)))
        player_x = player_x + self.stance(cls[:, 1].long()) + attached[:, 0]
        mob_nums = torch.cat((monsters[..., 1:7], monsters[..., 11:12]), dim=-1)
        enemy = (self.monster_id(monsters[..., 0].long())
                 + self.monster_numbers(scaled(mob_nums))
                 + self.monster_prev_move(monsters[..., 10].long()))
        move = self.intent(monsters[..., 7].long()) + self.intent_numbers(scaled(monsters[..., 8:10]))
        # Residual connection preserves current enemy intent/damage from step 0 while bind_move learns refinements.
        return player_x, enemy + attached[:, 1:] + move + self.bind_move(move).to(move.dtype)

    def map_records(self, nodes, map_valid, screen):
        rows, cols = torch.meshgrid(torch.arange(15, device=nodes.device),
                                    torch.arange(7, device=nodes.device), indexing='ij')
        position = torch.stack((rows / 14, cols / 6), dim=-1)
        valid = map_valid & (screen == SCREEN['MAP'])[:, None, None]
        return (nodes + self.map_row(position)).flatten(1, 2), valid.flatten(1)

    def _public_records(self, obs, practice):
        core, valid, pools, choices, choice_valid, battle, screen, targets, potion_ids = self.records(obs, None)
        offsets = [0]
        for part in core:
            offsets.append(offsets[-1] + part.size(1))
        tokens = torch.cat((*core, choices + self.type_embedding[12], torch.stack(pools, dim=1)), dim=1)
        valid = torch.cat((valid, choice_valid, valid.new_ones(valid.size(0), 5)), dim=1)
        mode = torch.zeros_like(battle, dtype=torch.long) if practice is None else practice.long()
        decision = screen + self.decision_mode(mode) + self.decision_task(scaled(block(obs, 'global')[:, 0, 26:29]))
        return tokens, valid, battle, decision, offsets, targets, potion_ids

    def _attend_packed(self, tokens, valid, decision):
        """Variable-length packed self-attention over valid tokens only (AlphaDefect _attend_packed)."""
        B, W, d = tokens.shape
        lengths = valid.sum(1)
        offsets = torch.zeros(B + 1, dtype=torch.long, device=tokens.device)
        offsets[1:] = torch.cumsum(lengths, 0)
        rows, cols = valid.nonzero(as_tuple=True)
        x = tokens[rows, cols]
        H = self.heads
        dh = d // H
        T = x.size(0)
        for layer in self.encoder.layers:
            h = layer.norm1(x)
            qkv = F.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).view(T, 3, H, dh).permute(1, 0, 2, 3).contiguous()
            q, k, v = (torch.nested.nested_tensor_from_jagged(qkv[j], offsets).transpose(1, 2) for j in range(3))
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).values().reshape(T, d)
            x = x + layer.self_attn.out_proj(o)
            x = x + layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
        x = self.encoder.norm(x)
        state = x.new_zeros(B, d).index_add(0, rows, x) / lengths[:, None].clamp_min(1).to(x.dtype)
        state = state + decision.to(state.dtype)
        full = x.new_zeros(B, W, d)
        full[rows, cols] = x
        return full, state

    def _context(self, tokens, valid, decision):
        if self._use_packed:
            try:
                return self._attend_packed(tokens, valid, decision)
            except RuntimeError:
                self._use_packed = False
        # Fallback: strip columns padded in the entire batch, then restore reference indices.
        keep = valid.any(0)
        ctx = self.encoder(tokens[:, keep], src_key_padding_mask=~valid[:, keep])
        state = masked_mean(ctx, valid[:, keep]) + decision.to(ctx.dtype)
        full = ctx.new_zeros(tokens.shape)
        full[:, keep] = ctx
        return full, state

    def _candidate_records(self, obs, mask, records, previews):
        _, _, battle, _, offsets, hand_targets, potion_ids = records
        row, action = mask.nonzero(as_tuple=True)
        hand = block(obs, 'hand')
        choices = block(obs, 'choices')
        h = (action // 5).clamp_max(hand.size(1) - 1)
        p_attack = ((action - N.ACT_POTION) // 5).clamp(0, potion_ids.size(1) - 1)
        p_discard = (action - N.ACT_DISCARD).clamp(0, potion_ids.size(1) - 1)
        qidx = (action - N.ACT_CHOOSE).clamp(0, N.N_CHOICES - 1)
        play, drink = action < N.ACT_POTION, (action >= N.ACT_POTION) & (action < N.ACT_DISCARD)
        discard = (action >= N.ACT_DISCARD) & (action < N.ACT_END_TURN)
        choose = (action >= N.ACT_CHOOSE) & (action < N.ACT_CONFIRM)
        potion_slot = torch.where(drink, p_attack, p_discard)
        pot = potion_ids[row, potion_slot]
        source = torch.where(play, offsets[3] + h, -1)
        source = torch.where(drink | discard, offsets[4] + potion_slot, source)
        source = torch.where(choose, offsets[7] + qidx, source)
        has_target = (play & hand_targets[row, h]) | (drink & battle[row] & self.potion_targeted[pot])
        target = torch.where(has_target, offsets[2] + action % 5, -1)

        q = choices[row, qidx]
        k, cid = q[:, 0].long(), q[:, 1].long()
        card = (k == CHOICE['CARD']) | (k == CHOICE['MATCH_CARD'])
        relic, potion = k == CHOICE['RELIC'], k == CHOICE['POTION']
        relic_offset, pot_offset = len(N.CARD_IDS) + 1, len(N.CARD_IDS) + len(N.RELIC_NAMES) + 1
        option_id = torch.where(card, cid, 0)
        option_id = torch.where(relic, cid + relic_offset, option_id)
        option_id = torch.where(potion, cid + pot_offset, option_id)
        identifier = torch.where(choose, option_id, 0)
        identifier = torch.where(play, hand[row, h, 0].long(), identifier)
        identifier = torch.where(drink | discard, pot + pot_offset, identifier)
        kind = torch.where(play, 0, torch.where(drink, 1, torch.where(discard, 2,
                           torch.where(choose, 4, torch.where(action == N.ACT_CONFIRM, 5, 3)))))
        decision_type = self.action_kind(kind) + self.choice_action_kind(torch.where(choose, k, 0))
        option = torch.cat((q[:, 3:4], q[:, N.CHOICE_EVENT:N.CHOICE_EVENT + 3]), dim=1)
        play_features = torch.cat((hand[row, h, 2:3], hand[row, h, 6:7], hand[row, h, 1:2],
                                   hand[row, h, 4:5]), dim=1)
        numbers = torch.where(choose[:, None], option, torch.zeros_like(option))
        numbers = torch.where(play[:, None], play_features, numbers)
        embedding = decision_type + self.candidate_id(identifier) + self.candidate_numbers(scaled(numbers))
        if self.preview_projection is not None and previews is not None:
            embedding = embedding + self.preview_projection(scaled(previews[row, action]))
        return row, action, source, target, embedding

    def _score(self, tokens, valid, decision, battle, mask, candidates, recycle=None):
        row, action, a, b, act = candidates
        if recycle is not None:
            fc, fs = recycle
            n, width, d = tokens.shape
            additions = tokens.new_zeros(n * width, d)
            for indices, project in ((a, self.recycle_source), (b, self.recycle_target)):
                ids = row * width + indices.clamp_min(0)
                additions = additions.index_add(0, ids, project(fc).to(tokens.dtype) * indices.ge(0).unsqueeze(1))
            tokens = tokens + additions.reshape_as(tokens)
            tokens = torch.cat((tokens[:, :-5], tokens[:, -5:] + self.recycle_pool(fs).to(tokens.dtype)[:, None]), dim=1)
            act = act + self.recycle_candidate(fc).to(act.dtype)
        ctx, state = self._context(tokens, valid, decision)
        ha, hb = (torch.where(ref[:, None] >= 0, ctx[row, ref.clamp_min(0)], self.no_reference.to(ctx.dtype)) for ref in (a, b))
        z = torch.cat((ha, hb, act.to(ctx.dtype), state[row]), dim=1)
        combat = battle[row]
        scores = torch.where(combat, self.combat_actor(z).squeeze(-1), self.macro_actor(z).squeeze(-1))
        future = None
        if self.future_readout is not None:
            future = self.future_readout(z)
            correction = self.future_score(future.detach()).squeeze(-1).to(scores.dtype)
            scores = scores + torch.where(combat, correction, torch.zeros_like(correction))
        return state.new_zeros(mask.shape, dtype=scores.dtype).index_put((row, action), scores), state, future

    @staticmethod
    def _policy_feedback(logits, mask, candidates):
        row, action = candidates[:2]
        safe = mask.clone()
        safe[:, 0] |= ~mask.any(1)
        scores = logits.float().masked_fill(~safe, -torch.inf)
        lp = F.log_softmax(scores, dim=1)
        p = lp.exp()
        entropy = -(p * lp.masked_fill(~safe, 0)).sum(1)
        a, b = p.topk(2, dim=1).values.unbind(1)
        state = torch.stack((entropy, a, a - b, safe.sum(1).float().log() / 3), dim=1)
        pc = p[row, action]
        features = torch.stack((pc, lp[row, action].clamp_min(-20) / 8,
                                (scores[row, action] - scores.amax(1)[row]).clamp_min(-20) / 8,
                                (pc >= a[row] - 1e-6).float(), entropy[row], a[row]), dim=1)
        return features, state

    def _value_input(self, state, obs, privileged):
        if privileged is None:
            summary = self.priv_draw(torch.zeros_like(state))
        else:
            draw, moves, encounters, _events, relics = privileged.split(N.CRITIC_INPUT_LAYOUT, dim=1)
            draw = draw.reshape(draw.size(0), -1, 2).long()
            ids, upgrades = draw.unbind(-1)
            present = ids.ne(0)
            rank = torch.arange(ids.size(1), device=ids.device)
            weights = (-4 * rank / present.sum(1, keepdim=True).clamp_min(1)).exp() * present
            pooled = (self.cards(ids, upgrades) * weights[..., None].to(state.dtype)).sum(1)
            summary = self.priv_draw(pooled / weights.sum(1, keepdim=True).clamp_min(1).to(state.dtype))
            moves = moves.long()
            move = self.priv_move(moves)
            slots = self.priv_move_slot.weight
            owners = self.monster_id(block(obs, 'monsters')[..., 0].long())
            move_records = move + slots + move * (owners + slots).tanh()
            summary = summary + self.priv_move_out(masked_mean(move_records, moves.ne(0)))

            # Focus privileged future_content on immediate upcoming encounters & front relics of each pool.
            up_enc = torch.cat((encounters[:, :6], encounters[:, 16:20], encounters[:, 26:28]), dim=1)
            relic_pools = relics.reshape(relics.size(0), 5, self.relic_pool_w)[:, :, :RELIC_LOOKAHEAD].reshape(relics.size(0), -1)
            fut_ids = torch.cat((up_enc, relic_pools), dim=1)
            row, slot = fut_ids.nonzero(as_tuple=True)
            is_relic = slot >= 12
            offset = torch.where(is_relic, self.future_relic_offset, self.future_enc_offset)
            content = self.future_content(torch.cat((
                self.future_content_id(fut_ids[row, slot].long() + offset),
                self.future_content_slot(self.future_slots[slot]),
            ), dim=1))
            totals = content.new_zeros(state.shape).index_add(0, row, content)
            summary = summary + (totals / fut_ids.ne(0).sum(1, keepdim=True).clamp_min(1).to(totals.dtype)).to(summary.dtype)
        return torch.cat((state, summary.to(state.dtype)), dim=1)

    def _value(self, value_input, battle, practice):
        value = torch.where(battle, self.combat_value(value_input).squeeze(-1),
                            self.macro_value(value_input).squeeze(-1))
        if self.practice_critic is not None and practice is not None:
            value = torch.where(practice, self.practice_critic(value_input).squeeze(-1), value)
        return value

    def forward(self, obs, mask, previews=None, practice=None, privileged=None, training_heads=False):
        mask = mask.bool()
        records = self._public_records(obs, practice)
        tokens, valid, battle, decision = records[:4]
        candidates = self._candidate_records(obs, mask, records, previews)
        feedback = None
        if self.recycle:
            with torch.no_grad():
                first, _, _ = self._score(tokens, valid, decision, battle, mask, candidates)
                feedback = self._policy_feedback(first, mask, candidates)
        logits, state, future = self._score(tokens, valid, decision, battle, mask, candidates, feedback)
        value_input = self._value_input(state, obs, privileged)
        value = self._value(value_input, battle, practice)
        if training_heads:
            hl_in = value_input.detach() if self.hl_detach else value_input
            hl = torch.where(battle[:, None], self.combat_hl(hl_in), self.macro_hl(hl_in))
            v_scalar = value
            if float(self.hl_beta) > 0:
                v_hl = hl.float().softmax(-1) @ self.hl_centers
                value = value + self.hl_beta.to(value.dtype) * (v_hl.to(value.dtype) - value)
            return logits, value, v_scalar, hl, self.combat_outcome(value_input), future, candidates[:2]
        return logits, value

    def value(self, obs, practice=None, *, mask=None, previews=None, privileged=None):
        """Fast value-only forward: skips candidate scoring and recycle."""
        tokens, valid, battle, decision = self._public_records(obs, practice)[:4]
        _, state = self._context(tokens, valid, decision)
        value_input = self._value_input(state, obs, privileged)
        return self._value(value_input, battle, practice)
