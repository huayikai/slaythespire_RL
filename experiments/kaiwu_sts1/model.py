"""Entity attention, reverse-row DAG map encoder, and FiLM multi-head query-key scoring for STS1."""

import torch
from torch import nn
from torch.nn import functional as F
from sts_rl import native as N

from sts1_ppo.model import CHOICE, EntityPolicy, LAYOUT, SCREEN, block, masked_mean, mlp, public_map, scaled
from sts1_ppo.paper_model import AlphaDefectPolicy, HL_BINS, RELIC_LOOKAHEAD


ROOM_MONSTER = N.ROOM_NAMES.index('MONSTER') + 1
ROOM_EVENT = N.ROOM_NAMES.index('EVENT') + 1
ROOM_ELITE = N.ROOM_NAMES.index('ELITE') + 1
ROOM_REST = N.ROOM_NAMES.index('REST') + 1
ROOM_SHOP = N.ROOM_NAMES.index('SHOP') + 1
MAP_DP_DIM = 8


def map_route_dp(rooms: torch.Tensor, edges: torch.Tensor, burning_xy: torch.Tensor) -> torch.Tensor:
    """Exact 14-step reverse DP along real map edges (row 14 -> row 0).

    Returns per-node lookahead statistics [B, 15, 7, 8]:
      0: min reachable elites       1: max reachable elites
      2: min reachable rests        3: max reachable rests
      4: max reachable shops        5: max reachable events
      6: can reach burning elite    7: min steps to next rest (16 if none)
    """
    B = rooms.size(0)
    dev = rooms.device
    valid = rooms > 0
    is_elite = (rooms == ROOM_ELITE).float()
    is_rest = (rooms == ROOM_REST).float()
    is_shop = (rooms == ROOM_SHOP).float()
    is_event = (rooms == ROOM_EVENT).float()

    # Mark burning elite node if present in this act (burning_xy = [x, y], -1 if none).
    rows = torch.arange(15, device=dev)[None, :, None]
    cols = torch.arange(7, device=dev)[None, None, :]
    bx = burning_xy[:, 0].long()[:, None, None]
    by = burning_xy[:, 1].long()[:, None, None]
    is_burning = ((bx >= 0) & (by >= 0) & (rows == by) & (cols == bx)).float()

    min_e = torch.zeros(B, 15, 7, device=dev)
    max_e = torch.zeros(B, 15, 7, device=dev)
    min_r = torch.zeros(B, 15, 7, device=dev)
    max_r = torch.zeros(B, 15, 7, device=dev)
    max_s = torch.zeros(B, 15, 7, device=dev)
    max_v = torch.zeros(B, 15, 7, device=dev)
    can_b = torch.zeros(B, 15, 7, device=dev)
    dist_r = torch.full((B, 15, 7), 16.0, device=dev)

    # Row 14 base case (right before Act boss).
    min_e[:, 14] = is_elite[:, 14]
    max_e[:, 14] = is_elite[:, 14]
    min_r[:, 14] = is_rest[:, 14]
    max_r[:, 14] = is_rest[:, 14]
    max_s[:, 14] = is_shop[:, 14]
    max_v[:, 14] = is_event[:, 14]
    can_b[:, 14] = is_burning[:, 14]
    dist_r[:, 14] = torch.where(is_rest[:, 14] > 0, 0.0, 16.0)

    def shift3(row_vals: torch.Tensor, pad_val: float) -> torch.Tensor:
        pad = row_vals.new_full((B, 1), pad_val)
        left = torch.cat((pad, row_vals[:, :-1]), dim=1)
        right = torch.cat((row_vals[:, 1:], pad), dim=1)
        return torch.stack((left, row_vals, right), dim=-1)

    for r in range(13, -1, -1):
        e = edges[:, r]
        v_next = valid[:, r + 1]
        v3 = shift3(v_next.float(), 0.0) > 0.5
        edge_mask = torch.stack(((e & 1) != 0, (e & 2) != 0, (e & 4) != 0), dim=-1) & v3
        has_child = edge_mask.any(dim=-1)

        def agg_min(arr: torch.Tensor) -> torch.Tensor:
            c = shift3(arr[:, r + 1], 1e4).masked_fill(~edge_mask, 1e4).amin(dim=-1)
            return torch.where(has_child, c, torch.zeros_like(c))

        def agg_max(arr: torch.Tensor) -> torch.Tensor:
            c = shift3(arr[:, r + 1], -1e4).masked_fill(~edge_mask, -1e4).amax(dim=-1)
            return torch.where(has_child, c, torch.zeros_like(c))

        min_e[:, r] = is_elite[:, r] + agg_min(min_e)
        max_e[:, r] = is_elite[:, r] + agg_max(max_e)
        min_r[:, r] = is_rest[:, r] + agg_min(min_r)
        max_r[:, r] = is_rest[:, r] + agg_max(max_r)
        max_s[:, r] = is_shop[:, r] + agg_max(max_s)
        max_v[:, r] = is_event[:, r] + agg_max(max_v)
        can_b[:, r] = torch.maximum(is_burning[:, r], agg_max(can_b))
        next_dr = shift3(dist_r[:, r + 1], 16.0).masked_fill(~edge_mask, 16.0).amin(dim=-1)
        dist_r[:, r] = torch.where(is_rest[:, r] > 0, 0.0, torch.where(has_child, (next_dr + 1.0).clamp_max(16.0), 16.0))

    stats = torch.stack((min_e, max_e, min_r, max_r, max_s, max_v, can_b, dist_r), dim=-1)
    return stats * valid.unsqueeze(-1)


class KaiwuPolicy(EntityPolicy):
    creature_embeddings = AlphaDefectPolicy.creature_embeddings
    pool = AlphaDefectPolicy.pool
    _attend_packed = AlphaDefectPolicy._attend_packed
    _context = AlphaDefectPolicy._context
    _value_input = AlphaDefectPolicy._value_input
    _value = AlphaDefectPolicy._value

    def __init__(self, d=256, layers=4, heads=4, action_preview=True, practice=False, score_heads=8,
                 paper_heads=False, future_head=False, hl_detach=False,
                 action_cross_attn=False, deck_pma=False, pma_seeds=4,
                 relic_tokens=False, pma_multi_token=False):
        super().__init__(d, layers, heads, action_preview=action_preview, practice_mode_embedding=practice)
        self.d = d
        self.heads = heads
        self.score_heads = score_heads if d % score_heads == 0 else heads
        self.score_dk = d // self.score_heads
        self.score_scale = self.score_dk ** -0.5
        self.paper_heads = bool(paper_heads)
        self.hl_detach = bool(hl_detach)
        self.action_cross_attn = bool(action_cross_attn)
        self.deck_pma = bool(deck_pma)
        self.pma_seeds_n = int(pma_seeds)
        self.relic_tokens = bool(relic_tokens)
        self.pma_multi_token = bool(pma_multi_token and self.deck_pma)

        # Match AlphaDefect's 4*d FFN width in Pre-LN Transformer.
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)

        self.player_numbers = nn.Linear(N.N_PLAYER_BASE + 2 + LAYOUT['class'][2] - N.CLASS_DEFECT, d)
        # Monster base [1..6] + [11] publicMiscInfo = 7 features (matches AlphaDefectPolicy.creature_embeddings).
        self.monster_numbers = nn.Linear(N.MONSTER_BASE - 5, d)
        self.player_power_id = nn.Embedding(LAYOUT['player'][2] - N.N_PLAYER_BASE, d)
        self.monster_power_id = nn.Embedding(LAYOUT['monsters'][2] - N.MONSTER_BASE, d)
        self.power_amount = nn.Linear(1, d)
        self.bind_power = mlp(d, 2 * d, d)
        self.bind_move = mlp(d, d, d)
        self.intent_numbers = nn.Linear(2, d)
        self.pool_item = mlp(d, 2 * d, d)
        del self.pool_count
        self.pool_count = nn.Parameter(torch.zeros(5, d))
        self.decision_task = nn.Linear(3, d)
        self.choice_action_kind = nn.Embedding(len(CHOICE), d, padding_idx=0)

        # Reverse-row DAG map encoder (14-step Mean+Max message passing + exact DP route summary).
        self.map_row = nn.Linear(2, d)
        self.map_route_proj = nn.Linear(MAP_DP_DIM, d)
        self.map_dag = mlp(3 * d, 2 * d, d)
        self.map_boss_summary = nn.Linear(d, d)

        # FiLM-modulated multi-head Query-Key candidate scoring (Option A).
        self.combat_actor = mlp(d, d, d)
        self.macro_actor = mlp(d, d, d)
        self.candidate = mlp(3 * d, 2 * d, d)
        self.combat_film = nn.Linear(d, 2 * d)
        self.macro_film = nn.Linear(d, 2 * d)
        self.combat_gate = nn.Linear(d, self.score_heads)
        self.macro_gate = nn.Linear(d, self.score_heads)

        for mixer in (self.bind_power, self.bind_move, self.pool_item, self.map_dag):
            nn.init.zeros_(mixer[-1].weight)
            nn.init.zeros_(mixer[-1].bias)
        for film in (self.combat_film, self.macro_film):
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)
        for gate in (self.combat_gate, self.macro_gate):
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, 1.0 / self.score_heads)

        # Innovation B: Multi-Query Set-Attention Pooling (PMA) over draw/discard/exhaust/deck/relics.
        if self.deck_pma:
            k_seeds = self.pma_seeds_n
            self.pma_seeds = nn.Parameter(torch.randn(5, k_seeds, d) * (d ** -0.5))
            self.pma_key = nn.Linear(d, d, bias=False)
            self.pma_val = nn.Linear(d, d, bias=False)
            self.pma_norm = nn.LayerNorm(d)
            self.pma_out = mlp(k_seeds * d, d, d)
            nn.init.zeros_(self.pma_out[-1].weight)
            nn.init.zeros_(self.pma_out[-1].bias)
            if self.pma_multi_token:
                self.pma_token_proj = mlp(d, d, d)
                self.pma_seed_pos = nn.Parameter(torch.zeros(4, k_seeds, d))
                nn.init.zeros_(self.pma_token_proj[-1].weight)
                nn.init.zeros_(self.pma_token_proj[-1].bias)

        # Individual relic tokens fed directly into Transformer & Action Cross-Attention.
        if self.relic_tokens:
            self.relic_token_proj = mlp(d, d, d)
            nn.init.zeros_(self.relic_token_proj[-1].weight)
            nn.init.zeros_(self.relic_token_proj[-1].bias)

        # Innovation A: Action-to-Entity Cross-Attention letting each legal action query all board tokens.
        if self.action_cross_attn:
            self.xattn_q_norm = nn.LayerNorm(d)
            self.xattn_kv_norm = nn.LayerNorm(d)
            self.xattn_q = nn.Linear(d, d, bias=False)
            self.xattn_kv = nn.Linear(d, 2 * d, bias=False)
            self.xattn_out = mlp(d, 2 * d, d)
            nn.init.zeros_(self.xattn_out[-1].weight)
            nn.init.zeros_(self.xattn_out[-1].bias)

        self.future_readout = None
        self.future_score = None
        if self.paper_heads:
            if getattr(N, 'CRITIC_INPUT_VERSION', None) != 3:
                raise RuntimeError('Rebuild slaythespire_env for AlphaDefect critic input version 3')
            self.combat_value = mlp(2 * d, 2 * d, 1)
            self.macro_value = mlp(2 * d, 2 * d, 1)
            if practice:
                self.practice_critic = mlp(2 * d, 2 * d, 1)
            self.combat_hl = mlp(2 * d, 2 * d, HL_BINS)
            self.macro_hl = mlp(2 * d, 2 * d, HL_BINS)
            self.combat_outcome = mlp(2 * d, 2 * d, 2)
            for head in (self.combat_hl, self.macro_hl, self.combat_outcome):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
            edges = torch.linspace(-2.5, 9.0, HL_BINS + 1)
            self.register_buffer('hl_edges', edges)
            self.register_buffer('hl_centers', 0.5 * (edges[:-1] + edges[1:]))
            self.register_buffer('hl_beta', torch.zeros(()))

            self.priv_draw = nn.Linear(d, d)
            self.priv_move = nn.Embedding(len(N.CRITIC_MOVE_NAMES), d, padding_idx=0)
            self.priv_move_slot = nn.Embedding(N.CRITIC_INPUT_LAYOUT[1], d)
            self.priv_move_out = nn.Linear(d, d, bias=False)
            self.relic_pool_w = len(N.RELIC_NAMES)
            self.future_enc_offset = 0
            self.future_relic_offset = len(N.ENCOUNTER_NAMES)
            n_future_slots = 12 + 5 * RELIC_LOOKAHEAD
            self.future_content_id = nn.Embedding(self.future_relic_offset + self.relic_pool_w + 1, 64, padding_idx=0)
            self.future_content_slot = nn.Embedding(n_future_slots, 32)
            self.register_buffer('future_slots', torch.arange(n_future_slots), persistent=False)
            self.future_content = mlp(96, d, d)
            nn.init.zeros_(self.priv_draw.weight)
            nn.init.zeros_(self.priv_draw.bias)
            nn.init.zeros_(self.priv_move_out.weight)
            nn.init.zeros_(self.future_content[-1].weight)
            nn.init.zeros_(self.future_content[-1].bias)
            if future_head:
                self.future_readout = mlp(2 * d, d // 2, 5)
                self.future_score = mlp(5, 32, 1)
                self.register_buffer('future_target_std', torch.ones(5))
                nn.init.zeros_(self.future_score[-1].weight)
                nn.init.zeros_(self.future_score[-1].bias)
        else:
            self.combat_value = mlp(d, 2 * d, 1)
            self.macro_value = mlp(d, 2 * d, 1)
            if practice:
                self.practice_critic = mlp(d, 2 * d, 1)

        self.register_buffer('action_kinds', torch.tensor([
            kind for kind, count in enumerate((N.ACT_POTION, N.ACT_DISCARD - N.ACT_POTION,
                                              N.ACT_END_TURN - N.ACT_DISCARD, 1, N.N_CHOICES, 1))
            for _ in range(count)
        ]), persistent=False)
        self._use_packed = hasattr(torch.nested, 'nested_tensor_from_jagged')

    def future_head_params(self):
        if self.future_readout is None:
            return []
        return list(self.future_readout.parameters()) + list(self.future_score.parameters())

    def own_clip_groups(self):
        if not self.paper_heads:
            return None
        groups = [
            list(self.combat_hl.parameters()) + list(self.macro_hl.parameters()),
            list(self.combat_outcome.parameters()),
        ]
        fh = self.future_head_params()
        if fh:
            groups.append(fh)
        return groups

    def value(self, obs, practice=None, *, mask=None, previews=None, privileged=None):
        state, battle, _ = self.encode(obs, practice)
        if self.paper_heads:
            return self._value(self._value_input(state, obs, privileged), battle, practice)
        return self.value_heads(state, battle, practice)

    def _encode_map_dag(self, rooms, edges, nodes, map_valid, screen, g):
        """Propagate full 15-row lookahead along real map edges on MAP frames; emit 1 compact summary token."""
        B, _, _, d = nodes.shape
        is_map = (screen == SCREEN['MAP']) & map_valid.any(dim=(1, 2))
        map_idx = is_map.nonzero(as_tuple=True)[0]
        summary = nodes.new_zeros(B, 1, d)
        if map_idx.numel() == 0:
            return nodes, summary, is_map[:, None]

        r_sub = rooms[map_idx]
        e_sub = edges[map_idx]
        v_sub = map_valid[map_idx]
        dp = map_route_dp(r_sub, e_sub, g[map_idx, 24:26])
        rows_g, cols_g = torch.meshgrid(torch.arange(15, device=nodes.device),
                                        torch.arange(7, device=nodes.device), indexing='ij')
        coords = self.map_row(torch.stack((rows_g / 14.0, cols_g / 6.0), dim=-1))
        h = (nodes[map_idx] + coords + self.map_route_proj(scaled(dp))) * v_sub.unsqueeze(-1)

        Bm = h.size(0)
        h_rows = list(h.unbind(dim=1))
        zero_col = h.new_zeros(Bm, 1, d)
        neg_inf = h.new_full((Bm, 1, d), -1e4)
        for r in range(13, -1, -1):
            nxt = h_rows[r + 1]
            v_nxt = v_sub[:, r + 1]
            e = e_sub[:, r]
            v_pad = v_nxt.new_zeros(Bm, 1)
            v3 = torch.stack((
                torch.cat((v_pad, v_nxt[:, :-1]), dim=1),
                v_nxt,
                torch.cat((v_nxt[:, 1:], v_pad), dim=1),
            ), dim=-1)
            edge_mask = torch.stack(((e & 1) != 0, (e & 2) != 0, (e & 4) != 0), dim=-1) & v3
            count = edge_mask.sum(dim=-1, keepdim=True)
            has_child = count > 0

            c_zero = torch.stack((
                torch.cat((zero_col, nxt[:, :-1]), dim=1),
                nxt,
                torch.cat((nxt[:, 1:], zero_col), dim=1),
            ), dim=2)  # [Bm, 7, 3, d]
            m_f = edge_mask.unsqueeze(-1).to(h.dtype)
            mean_next = (c_zero * m_f).sum(dim=2) / count.clamp_min(1).to(h.dtype)

            c_max = torch.stack((
                torch.cat((neg_inf, nxt[:, :-1]), dim=1),
                nxt,
                torch.cat((nxt[:, 1:], neg_inf), dim=1),
            ), dim=2).masked_fill(~edge_mask.unsqueeze(-1), -1e4).amax(dim=2)
            max_next = torch.where(has_child, c_max, torch.zeros_like(c_max))

            cur = h_rows[r]
            delta = self.map_dag(torch.cat((cur, mean_next, max_next), dim=-1)).to(cur.dtype)
            h_rows[r] = (cur + delta) * v_sub[:, r].unsqueeze(-1)

        h_dag = torch.stack(h_rows, dim=1)
        dag_nodes = nodes.index_copy(0, map_idx, h_dag)

        # Compact map summary token: current node's DAG state (or row-0 mean before floor 1).
        cur_x = g[map_idx, 10].long()
        cur_y = g[map_idx, 11].long()
        on_node = (cur_y >= 0) & (cur_y < 15) & (cur_x >= 0) & (cur_x < 7)
        row0_mean = masked_mean(h_dag[:, 0], v_sub[:, 0])
        gathered = h_dag[torch.arange(Bm, device=nodes.device), cur_y.clamp(0, 14), cur_x.clamp(0, 6)]
        cur_summary = torch.where(on_node[:, None], gathered, row0_mean)
        summary = summary.index_copy(0, map_idx, self.map_boss_summary(cur_summary).to(summary.dtype).unsqueeze(1))
        return dag_nodes, summary, is_map[:, None]

    def _sparse_pool(self, vx, row, valid, pile_idx):
        """Sparse mean + PMA pooling over valid (non-padding) entries only."""
        B = valid.size(0)
        counts = valid.sum(dim=1, keepdim=True)
        has_any = counts.squeeze(1) > 0
        type_emb = self.type_embedding[7 + pile_idx]
        count_term = counts.float().log1p() * self.pool_count[pile_idx]
        if row.numel() == 0:
            base = type_emb.unsqueeze(0).expand(B, -1) + count_term
            if not self.deck_pma:
                return base, None, has_any
            pooled_norm = self.pma_norm(base.new_zeros(B, self.pma_seeds_n, self.d))
            summary = base + self.pma_out(pooled_norm.reshape(B, self.pma_seeds_n * self.d)).to(base.dtype)
            return summary, pooled_norm, has_any

        vx_pool = vx + self.pool_item(vx).to(vx.dtype)
        mean = vx.new_zeros(B, self.d).index_add(0, row, vx_pool) / counts.clamp_min(1).to(vx.dtype)
        base = mean + type_emb.to(vx.dtype) + count_term.to(vx.dtype)
        if not self.deck_pma:
            return base, None, has_any

        K = self.pma_seeds_n
        q = self.pma_seeds[pile_idx]
        k = self.pma_key(vx)
        v = self.pma_val(vx)
        logits = (k.float() @ q.float().T) * (self.d ** -0.5)
        row_max = logits.new_full((B, K), -torch.inf)
        row_max.scatter_reduce_(0, row[:, None].expand(-1, K), logits, reduce='amax', include_self=True)
        w = (logits - row_max[row]).exp()
        denom = w.new_zeros(B, K).index_add(0, row, w).clamp_min(1e-12)
        w = (w / denom[row]).to(v.dtype)
        wv = (w.unsqueeze(-1) * v.unsqueeze(1)).reshape(-1, K * self.d)
        pooled = v.new_zeros(B, K * self.d).index_add(0, row, wv).reshape(B, K, self.d)
        pooled_norm = self.pma_norm(pooled)
        summary = base + self.pma_out(pooled_norm.reshape(B, K * self.d)).to(base.dtype)
        return summary, pooled_norm, has_any

    def _action_cross_attend(self, keys, slots, valid, mask, row, action):
        counts = mask.sum(dim=1)
        c_max = int(counts.max().item())
        if c_max == 0:
            return keys
        B = slots.size(0)
        dk = self.d // self.heads
        col_idx = mask.long().cumsum(dim=1)[row, action] - 1
        cand_pad = keys.new_zeros(B, c_max, self.d)
        cand_pad[row, col_idx] = keys
        keep = valid.any(0)
        slots_k = slots[:, keep]
        valid_k = valid[:, keep]
        q = self.xattn_q(self.xattn_q_norm(cand_pad)).view(B, c_max, self.heads, dk).transpose(1, 2)
        k, v = self.xattn_kv(self.xattn_kv_norm(slots_k)).chunk(2, dim=-1)
        k = k.view(B, -1, self.heads, dk).transpose(1, 2)
        v = v.view(B, -1, self.heads, dk).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid_k[:, None, None, :])
        out = out.transpose(1, 2).reshape(B, c_max, self.d)[row, col_idx]
        return keys + self.xattn_out(out).to(keys.dtype)

    def encode(self, obs, practice=None):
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
        nodes = (self.room_id(rooms) + self.map_edges(edges)) * map_valid.unsqueeze(-1)
        dag_nodes, map_summary, map_token_valid = self._encode_map_dag(rooms, edges, nodes, map_valid, screen, g)

        q = block(obs, 'choices')
        qpos = torch.arange(q.size(1), device=obs.device).expand_as(q[..., 0])
        # Each MAP_NODE choice receives its exact 15-layer DAG lookahead vector from dag_nodes!
        choices, choice_valid = self.choice_encoding(q, screen, battle, g, dag_nodes, qpos)
        choice_kinds = q[..., 0].long()

        piles = []
        extra_tokens = []
        extra_valids = []
        B = obs.size(0)
        for i, name in enumerate(('draw', 'discard', 'exhaust', 'deck')):
            pile = block(obs, name)
            p_ids = pile[..., 0].long()
            p_valid = p_ids > 0
            row, col = p_valid.nonzero(as_tuple=True)
            if row.numel() > 0:
                vx = self.cards(p_ids[row, col], pile[row, col, 1].long())
                vx = vx + self.pile_card_numbers(scaled(pile[row, col, 2:3]))
            else:
                vx = None
            summary, pooled_norm, has_any = self._sparse_pool(vx, row, p_valid, i)
            piles.append(summary)
            if self.pma_multi_token:
                ptok = (pooled_norm + self.pma_token_proj(pooled_norm).to(pooled_norm.dtype)
                        + self.pma_seed_pos[i].to(pooled_norm.dtype)
                        + self.type_embedding[7 + i].to(pooled_norm.dtype))
                extra_tokens.append(ptok)
                extra_valids.append(has_any[:, None].expand(B, self.pma_seeds_n))

        relic = block(obs, 'relics')
        r_ids = relic[..., 0].long()
        r_valid = r_ids > 0
        r_row, r_col = r_valid.nonzero(as_tuple=True)
        if r_row.numel() > 0:
            vr = self.relics(r_ids[r_row, r_col]) + self.relic_counter(scaled(relic[r_row, r_col, 1:2]))
        else:
            vr = None
        r_summary, _, _ = self._sparse_pool(vr, r_row, r_valid, 4)
        piles.append(r_summary)
        if self.relic_tokens:
            n_relic_slots = r_ids.size(1)
            if r_row.numel() > 0:
                vr_tok = vr + self.relic_token_proj(vr).to(vr.dtype) + self.type_embedding[11].to(vr.dtype)
                rtok = vr_tok.new_zeros(B * n_relic_slots, self.d).index_copy(
                    0, r_row * n_relic_slots + r_col, vr_tok
                ).reshape(B, n_relic_slots, self.d)
            else:
                rtok = r_summary.new_zeros(B, n_relic_slots, self.d)
            extra_tokens.append(rtok)
            extra_valids.append(r_valid)

        core = (glob[:, None], player[:, None], enemy, hand_x, pots, orb_x, map_summary)
        core = [x + self.type_embedding[i] for i, x in enumerate(core)]
        valid = torch.cat((torch.ones_like(battle[:, None]), battle[:, None], monster_ids != 0,
                           hand_ids != 0, potion_ids != 0, orb_pos < cls[:, 2:3],
                           map_token_valid), dim=1)
        token_parts = [*core, choices + self.type_embedding[12], torch.stack(piles, dim=1), *extra_tokens]
        valid_parts = [valid, choice_valid, valid.new_ones((B, len(piles))), *extra_valids]
        tokens = torch.cat(token_parts, dim=1)
        valid = torch.cat(valid_parts, dim=1)
        decision = screen_emb + self.decision_task(scaled(g[:, 26:29]))
        slots, state = self._context(tokens, valid, decision)

        sizes = [part.size(1) for part in core] + [choices.size(1), len(piles)]
        extra_len = sum(t.size(1) for t in extra_tokens)
        if extra_len:
            # Pool global state over core + choices + 5 summary piles only, so extra
            # relic/PMA tokens enrich self-attention & cross-attention without diluting state.
            core_len = sum(sizes)
            state = masked_mean(slots[:, :core_len], valid[:, :core_len]).to(slots.dtype) + decision.to(slots.dtype)
            sizes.append(extra_len)
        parts = slots.split(sizes, dim=1)
        enemy_ctx, hand_ctx, pot_ctx, choice_ctx = parts[2], parts[3], parts[4], parts[7]
        return state, battle, (enemy_ctx, hand_ctx, pot_ctx, choice_ctx, hand[..., 4].bool(), potion_ids, choice_kinds, slots, valid)

    def forward(self, obs, mask, previews=None, practice=None, privileged=None, training_heads=False):
        mask = mask.bool()
        state, battle, entities = self.encode(obs, practice)
        enemy, hand, potions, choices, hand_targets, potion_ids, choice_kinds, slots, valid = entities
        row, action = mask.nonzero(as_tuple=True)
        kind = self.action_kinds[action]
        play, drink, discard, choose = (kind == i for i in (0, 1, 2, 4))
        hand_slot = (action // enemy.size(1)).clamp_max(hand.size(1) - 1)
        drink_slot = (action - N.ACT_POTION) // enemy.size(1)
        potion_slot = torch.where(drink, drink_slot, action - N.ACT_DISCARD).clamp(0, potions.size(1) - 1)
        choice_slot = (action - N.ACT_CHOOSE).clamp(0, choices.size(1) - 1)

        no_ref = self.no_reference.to(state.dtype)
        source = torch.where(play[:, None], hand[row, hand_slot], no_ref)
        source = torch.where((drink | discard)[:, None], potions[row, potion_slot], source)
        source = torch.where(choose[:, None], choices[row, choice_slot], source)
        targeted = ((play & hand_targets[row, hand_slot])
                    | (drink & battle[row] & self.potion_targeted[potion_ids[row, potion_slot]]))
        target = torch.where(targeted[:, None], enemy[row, action % enemy.size(1)], no_ref)

        ck = torch.where(choose, choice_kinds[row, choice_slot], 0)
        action_features = self.action_kind(kind) + self.choice_action_kind(ck)
        if self.preview_projection is not None and previews is not None:
            action_features = action_features + self.preview_projection(scaled(previews[row, action]))

        key_raw = self.candidate(torch.cat((source, target, action_features.to(source.dtype)), dim=-1))
        film = torch.where(battle[:, None], self.combat_film(state), self.macro_film(state))
        gamma, beta = film.chunk(2, dim=-1)
        keys = key_raw * (1.0 + gamma[row].to(key_raw.dtype)) + beta[row].to(key_raw.dtype)
        if self.action_cross_attn:
            keys = self._action_cross_attend(keys, slots, valid, mask, row, action)

        query = torch.where(battle[:, None], self.combat_actor(state), self.macro_actor(state))
        q_mh = query[row].view(-1, self.score_heads, self.score_dk)
        k_mh = keys.view(-1, self.score_heads, self.score_dk)
        head_scores = (q_mh * k_mh).sum(dim=-1) * self.score_scale
        gate = torch.where(battle[:, None], self.combat_gate(state), self.macro_gate(state))
        scores = (head_scores * gate[row].to(head_scores.dtype)).sum(dim=-1)

        future = None
        if self.future_readout is not None:
            future = self.future_readout(torch.cat((keys, state[row].to(keys.dtype)), dim=-1))
            correction = self.future_score(future.detach()).squeeze(-1).to(scores.dtype)
            scores = scores + torch.where(battle[row], correction, torch.zeros_like(correction))

        logits = state.new_zeros(mask.shape, dtype=scores.dtype).index_put((row, action), scores)
        if self.paper_heads:
            value_input = self._value_input(state, obs, privileged)
            value = self._value(value_input, battle, practice)
            if training_heads:
                hl_in = value_input.detach() if self.hl_detach else value_input
                hl = torch.where(battle[:, None], self.combat_hl(hl_in), self.macro_hl(hl_in))
                v_scalar = value
                if float(self.hl_beta) > 0:
                    v_hl = hl.float().softmax(-1) @ self.hl_centers
                    value = value + self.hl_beta.to(value.dtype) * (v_hl.to(value.dtype) - value)
                return logits, value, v_scalar, hl, self.combat_outcome(value_input), future, (row, action)
            return logits, value
        return logits, self.value_heads(state, battle, practice)


_UPGRADE_HEAD_PREFIXES = (
    'combat_hl.', 'macro_hl.', 'hl_', 'combat_outcome.',
    'priv_', 'future_content', 'future_readout.', 'future_score.', 'future_target_std',
    'pma_', 'xattn_', 'relic_token_',
)


def load_kaiwu_weights(model: KaiwuPolicy, saved: dict, practice_slots: bool,
                       allow_upgrade: bool = False, use_ema: bool = False) -> tuple[bool, bool]:
    """Load Kaiwu checkpoint weights, supporting EMA warm-start and lossless zero-init upgrades."""
    weights = dict(saved['model'])
    if practice_slots and saved.get('practice_value') is not None:
        weights.update({f'practice_critic.{k}': v for k, v in saved['practice_value'].items()})
    elif practice_slots and model.practice_critic is not None:
        weights.update({f'practice_critic.{k}': v for k, v in model.practice_critic.state_dict().items()})

    loaded_ema = False
    if use_ema and saved.get('ema') and 'shadow' in saved['ema']:
        for k, v in saved['ema']['shadow'].items():
            if not practice_slots and k.startswith('practice_critic.'):
                continue
            if k in weights:
                weights[k] = v.to(dtype=weights[k].dtype)
        loaded_ema = True

    if not allow_upgrade:
        model.load_state_dict(weights)
        return False, loaded_ema

    target_sd = model.state_dict()
    upgraded = False
    for key in ('combat_value.0.weight', 'macro_value.0.weight', 'practice_critic.0.weight'):
        if key in weights and key in target_sd:
            src, dst = weights[key], target_sd[key]
            if src.ndim == 2 and dst.ndim == 2 and src.shape[0] == dst.shape[0] and dst.shape[1] == 2 * src.shape[1]:
                widened = torch.zeros_like(dst)
                widened[:, :src.shape[1]] = src.to(device=dst.device, dtype=dst.dtype)
                weights[key] = widened
                upgraded = True

    for key, val in target_sd.items():
        if key not in weights and key.startswith(_UPGRADE_HEAD_PREFIXES):
            weights[key] = val.detach().clone()
            upgraded = True

    model.load_state_dict(weights)
    return upgraded, loaded_ema
