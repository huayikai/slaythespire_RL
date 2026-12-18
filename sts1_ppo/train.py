"""Synchronous clipped PPO using the batched C++ environment."""

import argparse
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from sts_rl import StsVecEnv, RewardConfig, native as N, run_seed
from sts_rl.rewards import combat_hp_lost
from .model import (ACTION_PREVIEW_W, BATTLE_COL, CHOICE, LAYOUT, SCREEN, SCREEN_COL,
                    build_model, distribution, env_signature, policy_action_mask)


def as_tensor(x, device):
    return torch.as_tensor(x, device=device)


def compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam, trace_cut=None):
    next_values = np.where(terminated, 0.0, next_values)
    deltas = rewards + gamma * next_values - values
    keep = ~(terminated | truncated)
    if trace_cut is not None:
        keep &= ~trace_cut
    advantages = np.empty_like(values)
    carry = np.zeros(values.shape[1], dtype=np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        carry = deltas[t] + gamma * lam * keep[t] * carry
        advantages[t] = carry
    return advantages, advantages + values


def compute_dual_gae(rewards, values, next_values, terminated, truncated, battle, combat_cut,
                     gamma, lam, macro_lam):
    advantages, _ = compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam, combat_cut)

    # For each slot, walk back to the previous non-combat decision. Sum the intervening
    # rewards without a per-action discount, cutting at episode and rollout boundaries.
    interval_reward = np.zeros_like(values[0])
    next_macro_value = next_values[-1].copy()
    macro_carry = np.zeros_like(interval_reward)
    for t in range(len(rewards) - 1, -1, -1):
        ended = terminated[t] | truncated[t]
        interval_reward[ended] = 0
        macro_carry[ended] = 0
        next_macro_value[ended] = np.where(terminated[t, ended], 0.0, next_values[t, ended])
        interval_reward += rewards[t]
        macro = ~battle[t]
        macro_carry[macro] = (interval_reward[macro] + next_macro_value[macro] - values[t, macro]
                              + macro_lam * macro_carry[macro])
        advantages[t, macro] = macro_carry[macro]
        interval_reward[macro] = 0
        next_macro_value[macro] = values[t, macro]

    return advantages, advantages + values


def normalize_advantage(advantage):
    if advantage.size < 2:
        return advantage
    return (advantage - advantage.mean()) / max(float(advantage.std()), 1e-8)


def normalize_advantage_groups(advantages, obs, dual_gae, practice=None):
    """Normalize advantages independently across disjoint credit-assignment groups."""
    out = advantages.copy()
    if dual_gae:
        battle = obs[..., BATTLE_COL].astype(bool)
        if practice is not None:
            groups = (battle & ~practice, ~battle & ~practice, practice)
        else:
            groups = (battle, ~battle)
        for group in groups:
            if group.any():
                out[group] = normalize_advantage(out[group])
    elif practice is not None:
        for group in (practice, ~practice):
            if group.any():
                out[group] = normalize_advantage(out[group])
    else:
        out = normalize_advantage(out)
    return out


class ModelEMA:
    """Exponential moving average of floating-point model weights (AlphaDefect ema_decay=0.999)."""

    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()
                       if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        state = model.state_dict()
        for k, buf in self.shadow.items():
            if k in state:
                buf.lerp_(state[k].detach().float(), 1.0 - d)

    def copy_to(self, model):
        state = model.state_dict()
        merged = {k: (self.shadow[k].to(dtype=v.dtype, device=v.device) if k in self.shadow else v)
                  for k, v in state.items()}
        model.load_state_dict(merged)

    def state_dict(self):
        return {'decay': self.decay, 'updates': self.updates,
                'shadow': {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, sd, device):
        self.decay = float(sd.get('decay', self.decay))
        self.updates = int(sd.get('updates', 0))
        for k, v in (sd.get('shadow') or {}).items():
            if k in self.shadow and self.shadow[k].shape == v.shape:
                self.shadow[k].copy_(v.to(device=device, dtype=torch.float32))


def guarded_step(model, optimizer, max_norm, own_clip=None, muon=None, fh_opt=None):
    """Clip main parameters and auxiliary heads separately (AlphaDefect head_own_clip); skip non-finite updates."""
    sep = {id(p) for group in (own_clip or ()) for p in group}
    main_params = [p for p in model.parameters() if id(p) not in sep and p.grad is not None]
    if main_params:
        gn = torch.nn.utils.clip_grad_norm_(main_params, max_norm)
    else:
        gn = torch.zeros((), device=next(model.parameters()).device)
    for group in own_clip or ():
        g_params = [p for p in group if p.grad is not None]
        if g_params:
            gn = gn + 0.0 * torch.nn.utils.clip_grad_norm_(g_params, max_norm)
    bad = ~torch.isfinite(gn)
    if muon is not None:
        muon.step((~bad).float())
        for p in muon.params:
            p.grad = None
    if optimizer.defaults.get('fused'):
        optimizer.found_inf = bad.float()
        try:
            optimizer.step()
        finally:
            del optimizer.found_inf
        if fh_opt is not None:
            fh_opt.found_inf = bad.float()
            try:
                fh_opt.step()
            finally:
                del fh_opt.found_inf
    elif not bool(bad):
        optimizer.step()
        if fh_opt is not None:
            fh_opt.step()
    return gn.detach(), bad.float().detach()


_MACRO_EXPLORE_BASE = np.zeros(len(N.SCREEN_NAMES), dtype=np.float32)
for _scr, _p in (
    ('BOSS_RELIC', 0.12),
    ('REWARDS', 0.08),
    ('SHOP', 0.05),
    ('EVENT', 0.05),
    ('REST', 0.05),
    ('CARD_SELECT', 0.04),
):
    if _scr in SCREEN:
        _MACRO_EXPLORE_BASE[SCREEN[_scr]] = _p


class Rollout:
    def __init__(self, steps, n, action_preview=False, combat_practice=False, paper=False, use_privileged=True):
        shape = (steps, n)
        self.obs = np.empty((*shape, N.OBS_SIZE), dtype=np.float32)
        self.masks = np.empty((*shape, N.N_ACTIONS), dtype=np.bool_)
        self.actions = np.empty(shape, dtype=np.int64)
        self.logps = np.empty(shape, dtype=np.float32)
        self.values = np.empty(shape, dtype=np.float32)
        self.rewards = np.empty(shape, dtype=np.float32)
        self.term = np.empty(shape, dtype=np.bool_)
        self.trunc = np.empty(shape, dtype=np.bool_)
        self.explored = np.zeros(shape, dtype=np.bool_)
        self.trunc_values = np.zeros(shape, dtype=np.float32)
        self.previews = np.empty((*shape, N.N_ACTIONS, ACTION_PREVIEW_W), dtype=np.float32) if action_preview else None
        self.practice = np.empty(shape, dtype=np.bool_) if combat_practice else None
        self.paper = bool(paper)
        self.privileged = np.empty((*shape, N.CRITIC_INPUT_W), dtype=np.int16) if (paper and use_privileged) else None
        self.after_hp = np.empty(shape, dtype=np.float32) if paper else None
        self.after_enemy = np.empty(shape, dtype=np.float32) if paper else None
        self.fight_result = np.empty(shape, dtype=np.int8) if paper else None

    @torch.no_grad()
    def collect(self, env, model, obs, mask, device, bf16=False, macro_explore=0.0):
        episodes = []
        model.eval()
        use_bf16 = bool(bf16) and device.type == 'cuda'
        explore_scale = float(macro_explore)
        explore_table = np.clip(_MACRO_EXPLORE_BASE * explore_scale, 0.0, 0.5).astype(np.float32)
        c_start, c_rows, c_width = LAYOUT['choices']
        boss_relic_scr = SCREEN['BOSS_RELIC']
        relic_kind = CHOICE['RELIC']
        for t in range(len(self.obs)):
            # copy=False lets native buffers be reused. Snapshot before env.step().
            self.obs[t] = obs
            self.masks[t] = policy_action_mask(self.obs[t], mask)
            mask_t = as_tensor(self.masks[t], device)
            previews = None
            if self.previews is not None:
                self.previews[t] = env.action_previews()
                previews = as_tensor(self.previews[t], device)
            practice = None
            if self.practice is not None:
                self.practice[t] = env.practice_mask()
                practice = as_tensor(self.practice[t], device)
            kwargs = {}
            if self.privileged is not None:
                self.privileged[t] = env.native.critic_inputs()
                kwargs['privileged'] = as_tensor(self.privileged[t], device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                logits, values = model(as_tensor(self.obs[t], device), mask_t, previews, practice, **kwargs)
            dist = distribution(logits, mask_t)
            if explore_scale > 0.0:
                scr_np = np.clip(self.obs[t, :, SCREEN_COL].astype(np.int64), 0, len(N.SCREEN_NAMES) - 1)
                n_legal_np = self.masks[t].sum(axis=1)
                elig = (self.obs[t, :, BATTLE_COL] == 0) & (n_legal_np > 1)
                if self.practice is not None:
                    elig &= ~self.practice[t]
                eps_np = np.where(elig, explore_table[scr_np], 0.0)
                has_exp_np = eps_np > 0.0
                self.explored[t] = has_exp_np
                if has_exp_np.any():
                    exp_mask_np = self.masks[t]
                    br_rows = has_exp_np & (scr_np == boss_relic_scr)
                    if br_rows.any():
                        exp_mask_np = exp_mask_np.copy()
                        kinds = self.obs[t, br_rows, c_start:c_start + c_rows * c_width:c_width].astype(np.int64)
                        br_choices = exp_mask_np[br_rows, N.ACT_CHOOSE:N.ACT_CONFIRM]
                        relic_only = br_choices & (kinds == relic_kind)
                        has_relics = relic_only.any(axis=1)
                        if has_relics.any():
                            br_idx = np.flatnonzero(br_rows)[has_relics]
                            exp_mask_np[br_idx] = False
                            exp_mask_np[br_idx, N.ACT_CHOOSE:N.ACT_CONFIRM] = relic_only[has_relics]
                    eps_t = as_tensor(eps_np, device)[:, None]
                    exp_mask_t = as_tensor(exp_mask_np, device).float()
                    unif = exp_mask_t / exp_mask_t.sum(dim=1, keepdim=True).clamp_min(1.0)
                    beh_probs = ((1.0 - eps_t) * dist.probs + eps_t * unif).masked_fill(~mask_t, 0.0)
                    beh_dist = torch.distributions.Categorical(probs=beh_probs, validate_args=False)
                    action = beh_dist.sample()
                    logp = beh_dist.log_prob(action)
                else:
                    action = dist.sample()
                    logp = dist.log_prob(action)
            else:
                self.explored[t] = False
                action = dist.sample()
                logp = dist.log_prob(action)
            self.actions[t] = action.cpu().numpy()
            lv = torch.stack((logp, values.float()), dim=0).cpu().numpy()
            self.logps[t], self.values[t] = lv[0], lv[1]
            obs, reward, term, trunc, info = env.step(self.actions[t])
            self.rewards[t], self.term[t], self.trunc[t] = reward, term, trunc
            if self.paper:
                from .paper_losses import record_combat_step
                record_combat_step(self, t, obs, info['final_obs'], env.native.won)
            if trunc.any():
                final_obs = info['final_obs'][trunc]
                mode = None if self.practice is None else as_tensor(self.practice[t, trunc], device)
                tail = {}
                if self.privileged is not None:
                    tail['privileged'] = as_tensor(env.native.critic_inputs(final=True)[trunc], device)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    tv = model.value(as_tensor(final_obs, device), mode, **tail)
                self.trunc_values[t, trunc] = tv.float().cpu().numpy()
            mask = info['mask']
            episodes.extend(info['episodes'])
        mode = None if self.practice is None else as_tensor(env.practice_mask(), device)
        tail = {}
        if self.privileged is not None:
            tail['privileged'] = as_tensor(env.native.critic_inputs(), device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            lv_last = model.value(as_tensor(obs, device), mode, **tail)
        last_val = lv_last.float().cpu().numpy()
        return obs, mask, last_val, episodes

    def targets(self, last, gamma, lam, macro_lam=None, fight_center=False):
        next_values = np.concatenate((self.values[1:], last[None]), axis=0)
        next_values[self.trunc] = self.trunc_values[self.trunc]
        if macro_lam is not None:
            battle = self.obs[..., BATTLE_COL].astype(bool)
            on_map = self.obs[..., SCREEN_COL] == SCREEN['MAP']
            floors = self.obs[..., LAYOUT['global'][0] + 3]
            turns = self.obs[..., LAYOUT['player'][0] + 4]
            combat_cut = np.zeros_like(battle)
            # Keep GAE continuous across direct chained fights (A20 Act 3 Boss 1->2 and Act 4 S&S->Heart)
            # so Heart / Boss 2 outcome advantages propagate back into Shield & Spear / Boss 1 decisions.
            chained = (
                battle[:-1] & battle[1:] & ~(self.term[:-1] | self.trunc[:-1])
                & (floors[1:] > floors[:-1])
            )
            new_fight = battle[1:] & (~battle[:-1] | (((floors[1:] != floors[:-1]) | (turns[1:] < turns[:-1])) & ~chained))
            combat_cut[:-1] = on_map[1:] | new_fight
            advantages, returns = compute_dual_gae(self.rewards, self.values, next_values, self.term, self.trunc,
                                                   battle, combat_cut, gamma, lam, macro_lam)
            if fight_center:
                from .paper_losses import fight_end_center
                fight_end_center(self.obs, advantages, returns, self.term, self.trunc, combat_cut,
                                 gamma * lam, self.practice)
            return advantages, returns
        return compute_gae(self.rewards, self.values, next_values, self.term, self.trunc, gamma, lam)


def optimize(model, optimizer, batch, last, cfg, device, rng, *,
             own_clip=None, muon=None, fh_opt=None, forward_fn=None):
    macro_lam = cfg.macro_gae_lambda if cfg.dual_gae else None
    fight_center = getattr(cfg, 'fight_end_center', False) and cfg.dual_gae
    advantage, returns = batch.targets(last, cfg.gamma, cfg.gae_lambda, macro_lam, fight_center=fight_center)
    advantage = normalize_advantage_groups(advantage, batch.obs, cfg.dual_gae, batch.practice)

    total = batch.actions.size
    previews = None if batch.previews is None else batch.previews.reshape(total, N.N_ACTIONS, ACTION_PREVIEW_W)
    practice = None if batch.practice is None else batch.practice.ravel()
    explored = batch.explored.ravel() if hasattr(batch, 'explored') else np.zeros(total, dtype=np.bool_)
    arrays = (batch.obs.reshape(total, N.OBS_SIZE), batch.masks.reshape(total, N.N_ACTIONS),
              batch.actions.ravel(), batch.logps.ravel(), advantage.ravel(), returns.ravel())
    paper = batch.paper
    if paper:
        from .paper_losses import compute_labels, paper_losses
        aux, future = compute_labels(batch, last, model.future_readout is not None)
        privileged = None if batch.privileged is None else batch.privileged.reshape(total, -1)
        aux = aux.reshape(total, 3)
        future = future.reshape(total, 6) if future is not None else None
    else:
        privileged = aux = future = None

    use_bf16 = bool(getattr(cfg, 'bf16', False)) and device.type == 'cuda'
    grad_accum = max(1, int(getattr(cfg, 'grad_accum', 1)))
    hl_coef = float(getattr(cfg, 'hl_coef', 0.1))
    aux_coef = float(getattr(cfg, 'aux_coef', 0.25))
    fh_coef = float(getattr(cfg, 'fh_coef', 0.05))
    fwd = forward_fn if forward_fn is not None else model

    sums = torch.zeros(7, dtype=torch.float64, device=device)
    paper_sums = torch.zeros(3, dtype=torch.float64, device=device)
    skipped_steps = torch.zeros((), dtype=torch.float64, device=device)
    samples = 0
    step_count = 0
    model.train()
    n_mb = ceil(total / cfg.minibatch)
    for epoch in range(cfg.epochs):
        ep_kl = torch.zeros((), dtype=torch.float64, device=device)
        ep_samples = 0
        order = rng.permutation(total)
        for mb_i, start in enumerate(range(0, total, cfg.minibatch)):
            if mb_i % grad_accum == 0:
                optimizer.zero_grad(set_to_none=True)
                if fh_opt is not None:
                    fh_opt.zero_grad(set_to_none=True)
                accum_group = min(grad_accum, n_mb - mb_i)
            idx = order[start:start + cfg.minibatch]
            obs, mask, action, old_logp, adv, target = (as_tensor(x[idx], device) for x in arrays)
            preview = None if previews is None else as_tensor(previews[idx], device)
            mode = None if practice is None else as_tensor(practice[idx], device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                if paper:
                    priv_t = None if privileged is None else as_tensor(privileged[idx], device)
                    output = fwd(obs, mask, preview, mode, priv_t, training_heads=True)
                    logits, value, v_scalar = output[0], output[1], output[2]
                else:
                    logits, value = fwd(obs, mask, preview, mode)
                    v_scalar = value
            logits_f, value_f, v_scalar_f = logits.float(), value.float(), v_scalar.float()
            dist = distribution(logits_f, mask)
            log_ratio = dist.log_prob(action) - old_logp
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)
            policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
            value_loss = F.mse_loss(v_scalar_f, target)
            action_entropy = dist.entropy()
            entropy = action_entropy.mean()
            entropy_bonus = cfg.entropy_coef * entropy
            card_ent = getattr(cfg, 'card_entropy_coef', None)
            if cfg.dual_gae or card_ent is not None:
                in_battle = obs[:, BATTLE_COL].bool()
                macro_c = cfg.macro_entropy_coef if cfg.dual_gae else cfg.entropy_coef
                entropy_coef = torch.where(in_battle, cfg.entropy_coef, macro_c)
                if card_ent is not None:
                    scr = obs[:, SCREEN_COL]
                    is_draft = (~in_battle) & (
                        (scr == SCREEN['REWARDS'])
                        | (scr == SCREEN['SHOP'])
                        | (scr == SCREEN['BOSS_RELIC'])
                        | (scr == SCREEN['CARD_SELECT'])
                    )
                    entropy_coef = torch.where(is_draft, float(card_ent), entropy_coef)
                entropy_bonus = (entropy_coef * action_entropy).mean()
            loss = policy_loss + cfg.value_coef * value_loss - entropy_bonus
            if paper:
                future_target = None if future is None else as_tensor(future[idx], device)
                hl_loss, outcome_loss, future_loss = paper_losses(model, output, action, target,
                                                                  as_tensor(aux[idx], device), future_target)
                loss = loss + cfg.value_coef * hl_coef * hl_loss + aux_coef * outcome_loss + fh_coef * future_loss
            (loss / accum_group).backward()

            gn_val = torch.zeros((), device=device)
            if (mb_i + 1) % grad_accum == 0 or (mb_i + 1) == n_mb:
                gn_val, bad = guarded_step(model, optimizer, cfg.max_grad_norm,
                                           own_clip=own_clip, muon=muon, fh_opt=fh_opt)
                skipped_steps += bad.double()
                step_count += 1
            with torch.no_grad():
                per_kl = ratio - 1.0 - log_ratio
                on_pol = ~as_tensor(explored[idx], device)
                kl = (per_kl * on_pol).sum() / on_pol.sum().clamp_min(1)
                clipfrac = ((ratio - 1.0).abs() > cfg.clip).float().mean()
                n_cur = len(idx)
                sums += torch.stack((loss.detach(), policy_loss.detach(), value_loss.detach(),
                                     entropy.detach(), kl, clipfrac,
                                     torch.nan_to_num(gn_val.float(), nan=0.0, posinf=0.0))).double() * n_cur
                if paper:
                    paper_sums += torch.stack((hl_loss.detach(), outcome_loss.detach(),
                                               future_loss.detach())).double() * n_cur
                ep_kl += kl.double() * n_cur
                ep_samples += n_cur
                samples += n_cur
        epoch_kl = float((ep_kl / max(ep_samples, 1)).item())
        if cfg.target_kl is not None and epoch_kl > 1.5 * cfg.target_kl:
            break

    sums_cpu = (sums / max(samples, 1)).cpu().tolist()
    names = ('total_loss', 'policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'grad_norm')
    stats = dict(zip(names, sums_cpu))
    # grad_norm was accumulated only on optimizer step minibatches; rescale to per-step average.
    if step_count > 0 and grad_accum > 1:
        stats['grad_norm'] = stats['grad_norm'] * (n_mb * (epoch + 1)) / step_count
    stats['skipped_steps'] = int(skipped_steps.item())
    if paper:
        stats.update(zip(('hl_loss', 'fight_outcome_loss', 'future_readout_loss'),
                         (paper_sums / max(samples, 1)).cpu().tolist()))
    stats['epochs_done'] = epoch + 1
    if explored.any():
        stats['macro_explore_frac'] = float(explored.mean())
    var = float(returns.var())
    stats['explained_variance'] = 1.0 - float((returns - batch.values).var()) / var if var > 1e-8 else None
    return stats


def summarize(episodes):
    if not episodes:
        return {'episodes': 0}
    n = len(episodes)
    floors = np.array([ep['floor'] for ep in episodes])
    boss_reached = np.zeros(3, dtype=int)
    cleared = np.zeros(3, dtype=int)
    heart_wins = 0
    final_clears = 0
    for ep in episodes:
        act = ep['act']
        bosses = [room for room in ep['path'] if room['room'] == 'BOSS' and room['fought']]
        for i in (1, 2, 3):
            reached = act > i or any(room['act'] == i for room in bosses)
            boss_reached[i - 1] += reached
        for i in (1, 2):
            cleared[i - 1] += act > i or any(room['act'] == i and room['hp_after'] > 0 for room in bosses)
        act3_clear = act >= 4 or bool(ep['won'])
        heart_win = act == 4 and bool(ep['won'])
        cleared[2] += act3_clear
        heart_wins += heart_win
        final_clears += heart_win if ep['final_act'] else act3_clear

    stats = {
        'episodes': n,
        'win_rate': sum(bool(ep['won']) for ep in episodes) / n,
        'final_clear_rate': final_clears / n,
        'act4_reach_rate': sum(ep['act'] >= 4 for ep in episodes) / n,
        'heart_win_rate': heart_wins / n,
        'mean_floor': float(floors.mean()),
        'median_floor': float(np.median(floors)),
        'p90_floor': float(np.percentile(floors, 90)),
        'max_floor': int(floors.max()),
        'mean_return': sum(ep['return'] for ep in episodes) / n,
        'mean_length': sum(ep['length'] for ep in episodes) / n,
        'truncation_rate': sum(bool(ep['truncated']) for ep in episodes) / n,
        'stall_rate': sum(bool(ep.get('stalled', False)) for ep in episodes) / n,
    }
    for i, (reached, cleared_count) in enumerate(zip(boss_reached, cleared), start=1):
        stats[f'act{i}_boss_reach_rate'] = int(reached) / n
        stats[f'act{i}_clear_rate'] = int(cleared_count) / n
    act1_boss_reached = int(boss_reached[0])
    stats['act1_boss_win_rate'] = int(cleared[0]) / act1_boss_reached if act1_boss_reached else None
    return stats


def write_scalars(writer, group, stats, step):
    for key, value in stats.items():
        if value is not None:
            writer.add_scalar(f'{group}/{key}', value, step)


@torch.no_grad()
def evaluate(model, cfg, episodes, seed, device, ema=None):
    """Evaluate fixed episodes by tracking the first run per slot, regardless of length."""
    eval_model = model
    if ema is not None:
        eval_model = deepcopy(model)
        ema.copy_to(eval_model)
    eval_model.eval()
    result = []
    gold_taken = gold_skipped = 0
    combat_damage = 0
    choice_offset, n_choices, choice_width = LAYOUT['choices']
    choice_end = choice_offset + n_choices * choice_width
    gold_kind = N.CHOICE_KINDS.index('GOLD')
    skip_kind = N.CHOICE_KINDS.index('SKIP')
    for start in range(0, episodes, cfg.num_envs):
        n = min(cfg.num_envs, episodes - start)
        env = make_env(cfg, n, training=False)
        obs, info = env.reset(seed=seed + start)
        outcomes = [None] * n
        active = np.ones(n, dtype=bool)
        pending = n
        use_bf16 = bool(getattr(cfg, 'bf16', False)) and device.type == 'cuda'
        while pending:
            mask = as_tensor(policy_action_mask(obs, info['mask']), device).bool()
            preview = as_tensor(env.action_previews(), device) if getattr(cfg, 'action_preview', False) else None
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = eval_model(as_tensor(obs, device), mask, preview)
            actions = logits.float().masked_fill(~mask, -torch.inf).argmax(dim=1).cpu().numpy()
            kinds = obs[:, choice_offset:choice_end].reshape(n, n_choices, choice_width)[:, :, 0]
            rewards = active & (obs[:, SCREEN_COL] == SCREEN['REWARDS'])
            choosing = (actions >= N.ACT_CHOOSE) & (actions < N.ACT_CONFIRM)
            chosen = kinds[np.arange(n), np.clip(actions - N.ACT_CHOOSE, 0, n_choices - 1)]
            gold_taken += int(np.count_nonzero(rewards & choosing & (chosen == gold_kind)))
            leaving = rewards & choosing & (chosen == skip_kind)
            gold_skipped += int(np.count_nonzero((kinds == gold_kind) & leaving[:, None]))
            prior = obs[:, :BATTLE_COL + 1].copy()
            obs, _, terminated, truncated, info = env.step(actions)
            hp_after = np.where(terminated | truncated, info['final_obs'][:, 0], obs[:, 0])
            combat_damage += float(combat_hp_lost(prior, hp_after)[active].sum())
            for ep in info['episodes']:
                slot = ep['slot']
                if outcomes[slot] is None:
                    outcomes[slot] = ep
                    active[slot] = False
                    pending -= 1
        result.extend(outcomes)
    stats = summarize(result)
    stats['mean_combat_hp_loss'] = combat_damage / episodes
    stats['reward_gold_claims'] = gold_taken
    stats['reward_gold_skips'] = gold_skipped
    stats['reward_gold_claim_rate'] = gold_taken / (gold_taken + gold_skipped) if gold_taken + gold_skipped else None
    return stats


def make_env(cfg, n, training=False):
    practice = {}
    if training and cfg.combat_practice:
        full_slots = min(n - 1, max(1, ceil(n * cfg.full_run_fraction)))
        practice['practice_slots'] = n - full_slots
        if cfg.practice_boss_fraction is not None:
            practice['practice_boss_fraction'] = cfg.practice_boss_fraction
            practice['practice_act_weights'] = cfg.practice_act_weights
        if getattr(cfg, 'practice_mix_fraction', 0.0):
            practice['practice_mix_fraction'] = cfg.practice_mix_fraction
        if getattr(cfg, 'practice_synergy_share', 0.0):
            practice['practice_synergy_share'] = cfg.practice_synergy_share
        if getattr(cfg, 'practice_bank_share', 0.0):
            practice['practice_bank_share'] = cfg.practice_bank_share
        if getattr(cfg, 'practice_deck_bank', None):
            practice['practice_deck_bank'] = cfg.practice_deck_bank
        if getattr(cfg, 'practice_boss_chain', False):
            practice['practice_boss_chain'] = True
        if cfg.practice_boss_damage_coef:
            practice['practice_boss_damage_coef'] = cfg.practice_boss_damage_coef
        if cfg.practice_hp_loss_coef is not None:
            practice['practice_hp_loss_coef'] = cfg.practice_hp_loss_coef
        if getattr(cfg, 'practice_boss_win_bonus', 0.0):
            practice['practice_boss_win_bonus'] = cfg.practice_boss_win_bonus
        if getattr(cfg, 'practice_net_hp_coef', 0.0):
            practice['practice_net_hp_coef'] = cfg.practice_net_hp_coef
    loop_cut = bool(getattr(cfg, 'loop_cut', False))
    stall_turns = int(getattr(cfg, 'stall_turns', 0) if training else getattr(cfg, 'eval_stall_turns', 0))
    return StsVecEnv(n=n, ascension=cfg.ascension, threads=min(n, cfg.env_threads),
                     max_steps=cfg.max_episode_steps, reward=RewardConfig(**cfg.reward),
                     final_act=cfg.final_act, record=True, copy=False, characters=cfg.character,
                     loop_cut=loop_cut, stall_turns=stall_turns, **practice)


def model_from_config(cfg):
    if cfg.model == 'kaiwu_dag_film_qk':
        from experiments.kaiwu_sts1.model import KaiwuPolicy
        paper_heads = bool(getattr(cfg, 'paper_heads', False))
        model = KaiwuPolicy(
            d=cfg.d_model, layers=cfg.layers, heads=cfg.heads,
            action_preview=getattr(cfg, 'action_preview', True),
            practice=bool(getattr(cfg, 'practice_fraction', 0.0)),
            score_heads=getattr(cfg, 'score_heads', 8),
            paper_heads=paper_heads,
            future_head=bool(getattr(cfg, 'future_head', False)) if paper_heads else False,
            hl_detach=bool(getattr(cfg, 'hl_detach', False)),
            action_cross_attn=bool(getattr(cfg, 'action_cross_attn', False)),
            deck_pma=bool(getattr(cfg, 'deck_pma', False)),
            pma_seeds=int(getattr(cfg, 'pma_seeds', 4)),
            relic_tokens=bool(getattr(cfg, 'relic_tokens', False)),
            pma_multi_token=bool(getattr(cfg, 'pma_multi_token', False)),
        )
        model.practice_critic = None
        return model
    return build_model(
        cfg.model, cfg.d_model, cfg.layers, cfg.heads, getattr(cfg, 'content_prior', True),
        getattr(cfg, 'action_preview', False), getattr(cfg, 'practice_mode_embedding', False),
        cfg.character,
        recycle=getattr(cfg, 'recycle', False),
        future_head=getattr(cfg, 'future_head', True),
        hl_detach=getattr(cfg, 'hl_detach', False),
    )


def checkpoint(path, model, optimizer, cfg, step, update, rng, device, recent, episodes_total,
               *, muon=None, fh_opt=None, ema=None):
    pending = path.with_suffix('.tmp')
    weights = model.state_dict()
    practice_value = None
    if model.practice_critic is not None:
        practice_value = model.practice_critic.state_dict()
        weights = {key: value for key, value in weights.items() if not key.startswith('practice_critic.')}
    torch.save({
        'format': 2,
        'env_signature': env_signature(),
        'config': vars(cfg),
        'model': weights,
        'practice_value': practice_value,
        'optimizer': optimizer.state_dict(),
        'muon': muon.state_dict() if muon is not None else None,
        'fh_opt': fh_opt.state_dict() if fh_opt is not None else None,
        'ema': ema.state_dict() if ema is not None else None,
        'step': step,
        'update': update,
        'episodes_total': episodes_total,
        'recent': list(recent),
        'numpy_rng': rng.bit_generator.state,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }, pending)
    pending.replace(path)


def read_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['format'] not in (1, 2) or state['env_signature'] != env_signature():
        raise ValueError('Checkpoint format or native observation/action vocabulary differs')
    return state


def load_checkpoint(path, device, use_ema=False):
    state = read_checkpoint(path)
    cfg = argparse.Namespace(**state['config'])
    model = model_from_config(cfg)
    model.load_state_dict(state['model'])
    if use_ema and state.get('ema'):
        ema = ModelEMA(model, decay=state['ema'].get('decay', 0.999))
        ema.load_state_dict(state['ema'], torch.device('cpu'))
        ema.copy_to(model)
    return model.to(device), cfg, state['step']


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, help='New output directory')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--resume', help='Continue the same training stage from a checkpoint')
    source.add_argument('--init-from', help='Start a new training stage with checkpoint model weights')
    p.add_argument('--model', choices=('alphadefect', 'entity', 'mlp'), default='alphadefect')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--character', choices=('ironclad', 'silent', 'defect', 'watcher'), default='ironclad')
    p.add_argument('--ascension', type=int, choices=range(21), default=0, metavar='0..20')
    p.add_argument('--final-act', action=argparse.BooleanOptionalAction, default=False)

    reward = p.add_mutually_exclusive_group()
    reward.add_argument('--reward', default=None, help='JSON mapping of RewardConfig overrides')
    reward.add_argument('--alpha-reward', action='store_true',
                        help='AlphaDefect milestone rewards (default when no other reward flag is set)')
    reward.add_argument('--progress-reward', action='store_true',
                        help='Legacy progress_score + combat_hp_loss + gold_earned shaping')
    p.add_argument('--floor-reward', type=float, default=0.02,
                   help='Per-floor milestone under --alpha-reward (default 0.02; anneal toward 0 for late Heart focus)')
    p.add_argument('--act1-boss-reward', type=float, default=0.5,
                   help='Act 1 boss milestone under --alpha-reward (0.5 at start, 0.1 once Act 1 boss >90%)')
    p.add_argument('--act2-boss-reward', type=float, default=0.5,
                   help='Act 2 boss milestone under --alpha-reward (default 0.5)')
    p.add_argument('--act3-boss-reward', type=float, default=1.5,
                   help='Act 3 first boss milestone under --alpha-reward (default 1.5)')
    p.add_argument('--act3-boss2-reward', type=float, default=2.0,
                   help='A20 Act 3 second boss milestone under --alpha-reward (default 2.0)')
    p.add_argument('--win-reward', type=float, default=2.0,
                   help='Act 3 win milestone under --alpha-reward (default 2.0; e.g. 0.5 under --final-act)')
    p.add_argument('--key-reward', type=float, default=0.0,
                   help='Per-key milestone under --alpha-reward (e.g. 0.1 during Heart Stage 1)')
    p.add_argument('--act4-reward', type=float, default=0.0,
                   help='Act 4 entry milestone under --alpha-reward (e.g. 0.5 during Heart Stage 1)')
    p.add_argument('--heart-reward', type=float, default=2.0,
                   help='Heart kill milestone under --alpha-reward (default 2.0)')

    p.add_argument('--num-envs', type=int, default=64)
    p.add_argument('--combat-practice', action=argparse.BooleanOptionalAction, default=False,
                   help='Use some training slots to practice single fights from real run snapshots')
    p.add_argument('--full-run-fraction', type=float, default=0.5,
                   help='Fraction of environment slots reserved for full runs with combat practice enabled')
    p.add_argument('--practice-mode-embedding', action=argparse.BooleanOptionalAction, default=False,
                   help='Condition the shared entity network on full-run versus combat-practice mode')
    p.add_argument('--practice-boss-fraction', type=float,
                   help='Probability of selecting the Boss pool when both Boss and non-Boss pools exist')
    p.add_argument('--practice-act-weights', type=float, nargs=4, default=[1.0] * 4,
                   metavar='WEIGHT', help='Relative snapshot sampling weights for Acts 1–4')
    p.add_argument('--practice-mix-fraction', type=float, default=0.0,
                   help='Fixed share of practice fights using synthetic mixed/synergy decks (e.g. 0.15-0.20 early)')
    p.add_argument('--practice-synergy-share', type=float, default=0.0,
                   help='Share of synthetic practice decks seeded with a defensive/engine synergy pack (e.g. 0.0-0.2)')
    p.add_argument('--practice-bank-share', type=float, default=0.0,
                   help='Share of synthetic practice decks drawn from --practice-deck-bank (e.g. 0.5-0.6)')
    p.add_argument('--practice-deck-bank', default=None,
                   help='External JSON/JSONL file or .run/.json.gz directory of real winning/Heart decks')
    p.add_argument('--practice-boss-chain', action=argparse.BooleanOptionalAction, default=False,
                   help='On A20 Act 3 Boss practice, chain directly into the second boss with remaining HP and potions')
    p.add_argument('--practice-boss-damage-coef', type=float, default=0.5,
                   help='Partial credit for enemy HP removed in lost Boss practice fights')
    p.add_argument('--practice-boss-win-bonus', type=float, default=None,
                   help='Extra bonus for winning a Boss practice fight (default 0.5 with alpha reward)')
    p.add_argument('--practice-net-hp-coef', type=float, default=None,
                   help='Terminal net HP change coefficient in practice fights (default 1.0 with alpha reward)')
    p.add_argument('--practice-hp-loss-coef', type=float,
                   help='Override the per-step HP penalty in practice fights; 0 disables it')

    p.add_argument('--loop-cut', action=argparse.BooleanOptionalAction, default=True,
                   help='Cut same-turn no-progress loops after 4 repetitions (AlphaDefect loop_cut)')
    p.add_argument('--stall-turns', type=int, default=8,
                   help='End combat as loss after N consecutive turns without new enemy HP minimum (0 disables)')
    p.add_argument('--eval-stall-turns', type=int, default=20,
                   help='Cross-turn no-progress loss limit during evaluation (0 disables)')

    p.add_argument('--env-threads', type=int, default=4)
    p.add_argument('--torch-threads', type=int, default=2)
    p.add_argument('--rollout-steps', type=int, default=128)
    p.add_argument('--max-episode-steps', type=int, default=5000)
    p.add_argument('--total-steps', type=int, default=1_000_000, help='Cumulative target within the training stage')
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--content-prior', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--action-preview', action=argparse.BooleanOptionalAction, default=False,
                   help='Add public immediate-action previews to the entity policy')
    p.add_argument('--recycle', action=argparse.BooleanOptionalAction, default=False,
                   help='Enable AlphaDefect two-pass policy recycling (default off; ~2x slower)')
    p.add_argument('--future-head', action=argparse.BooleanOptionalAction, default=True,
                   help='Enable AlphaDefect 12-step candidate future readout head (separate Adam + own_clip)')
    p.add_argument('--privileged', action=argparse.BooleanOptionalAction, default=True,
                   help='Provide privileged critic inputs for AlphaDefect model during training')
    p.add_argument('--hl-detach', action=argparse.BooleanOptionalAction, default=False,
                   help='Detach HL-Gauss categorical value head from critic/trunk (AlphaDefect default False)')
    p.add_argument('--hl-coef', type=float, default=0.1, help='HL-Gauss CE weight inside value loss')
    p.add_argument('--aux-coef', type=float, default=0.25, help='Combat outcome auxiliary loss weight')
    p.add_argument('--fh-coef', type=float, default=0.05, help='Future readout auxiliary loss weight')

    p.add_argument('--optimizer', choices=('adam', 'muon'), default='adam')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--muon-lr', type=float, default=None, help='Muon LR for 2-D hidden weights (default 2 * lr)')
    p.add_argument('--fh-lr', type=float, default=1e-4, help='Separate Adam LR for future readout head')
    p.add_argument('--ema-decay', type=float, default=0.999, help='EMA weight decay for eval/checkpoint (0 disables)')
    p.add_argument('--gamma', type=float, default=1.0)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--dual-gae', action=argparse.BooleanOptionalAction, default=True,
                   help='Assign combat and non-combat credit on separate timescales')
    p.add_argument('--macro-gae-lambda', type=float, default=0.95, help='GAE lambda per non-combat decision')
    p.add_argument('--fight-end-center', action=argparse.BooleanOptionalAction, default=True,
                   help='Per-act mean centering of fight-end advantages under --dual-gae')
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--target-kl', type=float, default=0.03,
                   help='Stop PPO epochs after an epoch exceeds 1.5 times this approximate KL target')
    p.add_argument('--minibatch', type=int, default=1024)
    p.add_argument('--grad-accum', type=int, default=1, help='Gradient accumulation minibatches per optimizer step')
    p.add_argument('--entropy-coef', type=float, default=0.01)
    p.add_argument('--macro-entropy-coef', type=float, default=0.05, help='Non-combat entropy weight with --dual-gae')
    p.add_argument('--card-entropy-coef', type=float, default=None,
                   help='Optional entropy weight for drafting/build screens (REWARDS/SHOP/BOSS_RELIC/out-of-combat CARD_SELECT); defaults to --macro-entropy-coef')
    p.add_argument('--value-coef', type=float, default=0.5)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True,
                   help='Use bfloat16 autocast on CUDA during optimization')
    p.add_argument('--macro-explore', type=float, default=0.0,
                   help='Forced uniform mixture exploration scale on out-of-combat full-run screens (e.g. 1.0)')
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, default=False,
                   help='Compile the training forward pass with torch.compile(dynamic=True)')
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--save-every', type=int, default=50)
    p.add_argument('--eval-every', type=int, default=50, help='Updates between evaluations; 0 evaluates only at end')
    p.add_argument('--eval-episodes', type=int, default=32, help='0 disables evaluation')
    p.add_argument('--eval-seed', type=int, default=200001)
    p.add_argument('--tensorboard', action=argparse.BooleanOptionalAction, default=True)
    cfg = p.parse_args(argv)
    if cfg.model == 'alphadefect':
        p.set_defaults(d_model=256, layers=6, action_preview=True)
        cfg = p.parse_args(argv)
    state = None
    if cfg.resume or cfg.init_from:
        path = cfg.resume or cfg.init_from
        try:
            state = read_checkpoint(path)
        except (OSError, ValueError) as exc:
            p.error(f'{path}: {exc}')
        new_defaults = (
            'action_preview', 'dual_gae', 'macro_gae_lambda', 'macro_entropy_coef', 'card_entropy_coef', 'combat_practice',
            'full_run_fraction', 'practice_mode_embedding', 'practice_boss_fraction',
            'practice_act_weights', 'practice_mix_fraction', 'practice_synergy_share',
            'practice_bank_share', 'practice_deck_bank', 'practice_boss_chain',
            'practice_boss_damage_coef', 'practice_boss_win_bonus',
            'practice_net_hp_coef', 'practice_hp_loss_coef', 'target_kl', 'loop_cut', 'stall_turns',
            'eval_stall_turns', 'recycle', 'future_head', 'privileged', 'hl_detach', 'hl_coef', 'aux_coef',
            'fh_coef', 'optimizer', 'muon_lr', 'fh_lr', 'ema_decay', 'fight_end_center', 'grad_accum',
            'bf16', 'compile', 'macro_explore', 'floor_reward', 'act1_boss_reward', 'act2_boss_reward',
            'act3_boss_reward', 'act3_boss2_reward', 'win_reward', 'key_reward', 'act4_reward', 'heart_reward', 'tensorboard',
        )
        saved = {**{key: p.get_default(key) for key in new_defaults}, **state['config']}
        local = {'out', 'resume', 'init_from'}
        if cfg.init_from:
            local.add('total_steps')
        inherited = (vars(cfg).keys() & saved.keys()) - local
        p.set_defaults(**{key: saved[key] for key in inherited})
        cfg = p.parse_args(argv)
        locked = {'model', 'd_model', 'layers', 'heads', 'content_prior', 'recycle', 'future_head'}
        if cfg.resume:
            overridable = local | {'device', 'total_steps', 'env_threads', 'torch_threads',
                                   'log_every', 'save_every', 'eval_every', 'eval_episodes', 'eval_seed',
                                   'bf16', 'compile', 'tensorboard'}
            locked = vars(cfg).keys() - overridable
            if cfg.total_steps <= state['step']:
                p.error(f'--total-steps must exceed checkpoint step {state["step"]} when resuming')
    else:
        locked = set()

    for name in ('num_envs', 'env_threads', 'torch_threads', 'rollout_steps', 'max_episode_steps',
                 'total_steps', 'd_model', 'layers', 'heads', 'epochs', 'minibatch', 'grad_accum',
                 'log_every', 'save_every'):
        if getattr(cfg, name) < 1:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if cfg.model != 'mlp' and cfg.d_model % cfg.heads:
        p.error('--d-model must be divisible by --heads')
    if cfg.action_preview and cfg.model == 'mlp':
        p.error('--action-preview requires an entity-based model')
    if cfg.combat_practice and cfg.num_envs < 2:
        p.error('--combat-practice requires at least two environments')
    if cfg.practice_mode_embedding and cfg.model == 'mlp':
        p.error('--practice-mode-embedding requires an entity-based model')
    if not 0 < cfg.full_run_fraction < 1:
        p.error('--full-run-fraction must be between 0 and 1')
    if cfg.practice_boss_fraction is not None and not 0 <= cfg.practice_boss_fraction <= 1:
        p.error('--practice-boss-fraction must be in [0, 1]')
    if not all(np.isfinite(w) and w >= 0 for w in cfg.practice_act_weights) or not any(cfg.practice_act_weights):
        p.error('--practice-act-weights requires four finite nonnegative weights, at least one positive')
    if cfg.practice_act_weights != [1.0] * 4 and cfg.practice_boss_fraction is None:
        p.error('--practice-act-weights requires --practice-boss-fraction')
    if (not 0 <= cfg.practice_mix_fraction <= 1 or not 0 <= cfg.practice_synergy_share <= 1
            or not 0 <= cfg.practice_bank_share <= 1
            or cfg.practice_synergy_share + cfg.practice_bank_share > 1.0 + 1e-9):
        p.error('--practice-mix-fraction, --practice-synergy-share and --practice-bank-share must be in [0, 1] with synergy + bank <= 1')
    if (cfg.practice_mix_fraction > 0 or cfg.practice_synergy_share > 0 or cfg.practice_bank_share > 0) and cfg.practice_boss_fraction is None:
        p.error('--practice-mix-fraction/--practice-synergy-share/--practice-bank-share require --practice-boss-fraction')
    if cfg.practice_bank_share > 0 and not cfg.practice_deck_bank:
        p.error('--practice-bank-share > 0 requires --practice-deck-bank')
    if not 0 <= cfg.practice_boss_damage_coef <= 1:
        p.error('--practice-boss-damage-coef must be in [0, 1]')
    if cfg.practice_hp_loss_coef is not None and (not np.isfinite(cfg.practice_hp_loss_coef) or cfg.practice_hp_loss_coef < 0):
        p.error('--practice-hp-loss-coef must be finite and nonnegative')
    if cfg.target_kl is not None and (not np.isfinite(cfg.target_kl) or cfg.target_kl <= 0):
        p.error('--target-kl must be finite and positive')
    if cfg.stall_turns < 0 or cfg.eval_stall_turns < 0:
        p.error('--stall-turns and --eval-stall-turns must be nonnegative')
    if not (0 <= cfg.ema_decay < 1):
        p.error('--ema-decay must be in [0, 1)')
    if not (all(0 <= x <= 1 for x in (cfg.gamma, cfg.gae_lambda, cfg.macro_gae_lambda)) and 0 < cfg.clip < 1):
        p.error('gamma and both GAE lambdas must be in [0, 1], and clip in (0, 1)')
    for name, minimum, inclusive in (('lr', 0, False), ('fh_lr', 0, False), ('max_grad_norm', 0, False),
                                     ('floor_reward', 0, True), ('act1_boss_reward', 0, True),
                                     ('act2_boss_reward', 0, True), ('act3_boss_reward', 0, True),
                                     ('act3_boss2_reward', 0, True), ('win_reward', 0, True),
                                     ('key_reward', 0, True), ('act4_reward', 0, True), ('heart_reward', 0, True),
                                     ('entropy_coef', 0, True), ('macro_entropy_coef', 0, True),
                                     ('value_coef', 0, True), ('hl_coef', 0, True), ('aux_coef', 0, True),
                                     ('fh_coef', 0, True)):
        value = getattr(cfg, name)
        if not np.isfinite(value) or value < minimum or (not inclusive and value == minimum):
            p.error(f'Invalid --{name.replace("_", "-")}')
    if cfg.card_entropy_coef is not None and (not np.isfinite(cfg.card_entropy_coef) or cfg.card_entropy_coef < 0):
        p.error('Invalid --card-entropy-coef')
    if cfg.muon_lr is None:
        cfg.muon_lr = 2.0 * cfg.lr
    elif not np.isfinite(cfg.muon_lr) or cfg.muon_lr <= 0:
        p.error('Invalid --muon-lr')
    if min(cfg.eval_episodes, cfg.eval_every) < 0 or (cfg.eval_episodes and cfg.seed == cfg.eval_seed):
        p.error('evaluation settings must be nonnegative and use a distinct seed')

    use_alpha_reward = False
    try:
        if cfg.progress_reward:
            cfg.reward = RewardConfig(win=1.0, heart=1.0, floor=0.0,
                                      gold_earned=0.0001, progress_score=0.002, combat_hp_loss=0.002).to_dict()
        elif cfg.alpha_reward:
            use_alpha_reward = True
            cfg.reward = replace(
                RewardConfig.alphadefect(act1_boss=cfg.act1_boss_reward, heart=cfg.heart_reward),
                floor=cfg.floor_reward,
                act2_boss=cfg.act2_boss_reward,
                act3_boss=cfg.act3_boss_reward,
                act3_boss2=cfg.act3_boss2_reward,
                win=cfg.win_reward,
                key=cfg.key_reward,
                act4=cfg.act4_reward,
            ).to_dict()
        elif isinstance(cfg.reward, dict):
            reward_dict = dict(cfg.reward)
            if cfg.init_from and state is not None:
                if (
                    cfg.act1_boss_reward != saved.get('act1_boss_reward', 0.5)
                    or (reward_dict.get('act1_boss', 0.0) > 0 and reward_dict['act1_boss'] != cfg.act1_boss_reward)
                ):
                    reward_dict['act1_boss'] = cfg.act1_boss_reward
                for field, flag, fallback in (('floor', 'floor_reward', 0.02),
                                              ('act2_boss', 'act2_boss_reward', 0.5),
                                              ('act3_boss', 'act3_boss_reward', 1.5),
                                              ('act3_boss2', 'act3_boss2_reward', 2.0),
                                              ('win', 'win_reward', 2.0),
                                              ('key', 'key_reward', 0.0),
                                              ('act4', 'act4_reward', 0.0),
                                              ('heart', 'heart_reward', 2.0)):
                    val = getattr(cfg, flag)
                    if val != saved.get(flag, fallback):
                        reward_dict[field] = val
            cfg.reward = RewardConfig(**reward_dict).to_dict()
        elif cfg.reward is not None:
            overrides = json.loads(cfg.reward)
            if not isinstance(overrides, dict) or any(type(v) not in (int, float) or not np.isfinite(v) for v in overrides.values()):
                raise ValueError('expected an object with finite numeric values')
            cfg.reward = RewardConfig(**overrides).to_dict()
        else:
            use_alpha_reward = True
            cfg.reward = replace(
                RewardConfig.alphadefect(act1_boss=cfg.act1_boss_reward, heart=cfg.heart_reward),
                floor=cfg.floor_reward,
                act2_boss=cfg.act2_boss_reward,
                act3_boss=cfg.act3_boss_reward,
                act3_boss2=cfg.act3_boss2_reward,
                win=cfg.win_reward,
                key=cfg.key_reward,
                act4=cfg.act4_reward,
            ).to_dict()
    except (TypeError, ValueError) as exc:
        p.error(f'--reward: {exc}')

    if cfg.practice_boss_win_bonus is None:
        cfg.practice_boss_win_bonus = 0.5 if use_alpha_reward else 0.0
    if cfg.practice_net_hp_coef is None:
        cfg.practice_net_hp_coef = 1.0 if use_alpha_reward else 0.0
    if use_alpha_reward and cfg.practice_hp_loss_coef is None:
        cfg.practice_hp_loss_coef = 0.0

    del cfg.progress_reward
    del cfg.alpha_reward

    if state is not None:
        if 'reward' in locked and 'reward' in saved:
            saved['reward'] = RewardConfig(**saved['reward']).to_dict()
        changed = sorted(key for key in locked if key in saved and getattr(cfg, key) != saved[key])
        if changed:
            flags = ', '.join('--' + key.replace('_', '-') for key in changed)
            hint = '; use --init-from for a new training stage' if cfg.resume else ''
            p.error(f'{flags} must match the checkpoint{hint}')
    return cfg, state


def resolve_device(name):
    auto = name == 'auto'
    if auto:
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in this PyTorch installation')
        try:
            torch.ones(1, device=device).sum().item()
        except RuntimeError as exc:
            if not auto:
                raise RuntimeError(f'PyTorch could not execute on {device}: {exc}') from exc
            print(f'PyTorch could not execute on {device}; using CPU: {str(exc).splitlines()[0]}', file=sys.stderr)
            device = torch.device('cpu')
    return device


def build_optimizers(model, cfg, device):
    fh_params = model.future_head_params() if hasattr(model, 'future_head_params') else []
    fh_ids = {id(p) for p in fh_params}
    main_params = [p for p in model.parameters() if id(p) not in fh_ids]
    adam_kwargs = {'lr': cfg.lr, 'eps': 1e-5}
    if device.type == 'cuda':
        adam_kwargs['fused'] = True
    optimizer = torch.optim.Adam(main_params, **adam_kwargs)
    fh_opt = None
    if fh_params:
        fh_kwargs = {'lr': cfg.fh_lr, 'eps': 1e-5}
        if device.type == 'cuda':
            fh_kwargs['fused'] = True
        fh_opt = torch.optim.Adam(fh_params, **fh_kwargs)
    muon = None
    if cfg.optimizer == 'muon':
        from .muon import Muon, select
        items = select(model)
        if items:
            muon = Muon(items, lr=cfg.muon_lr)
    own_clip = model.own_clip_groups() if hasattr(model, 'own_clip_groups') else None
    return optimizer, muon, fh_opt, own_clip


def main(argv=None):
    cfg, state = parse_args(argv)
    SummaryWriter = None
    if cfg.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

    device = resolve_device(cfg.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = model_from_config(cfg).to(device)
    if state is not None:
        weights = state['model'].copy()
        if cfg.init_from:
            for flag, module in (('action_preview', 'preview_projection'),
                                 ('practice_mode_embedding', 'mode_embedding')):
                if getattr(cfg, flag) != state['config'].get(flag, False):
                    key = f'{module}.weight'
                    if getattr(cfg, flag):
                        weights[key] = getattr(model, module).weight.detach()
                    else:
                        weights.pop(key, None)
        model.load_state_dict(weights)
    if cfg.combat_practice:
        model.practice_critic = deepcopy(model.combat_value if cfg.model != 'mlp' else model.critic)
        if state is not None and state.get('practice_value') is not None:
            model.practice_critic.load_state_dict(state['practice_value'])

    optimizer, muon, fh_opt, own_clip = build_optimizers(model, cfg, device)
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay > 0 else None

    recent = deque(maxlen=100)
    step = 0
    update = 0
    episodes_total = 0
    env_seed = cfg.seed
    if cfg.resume:
        step = state['step']
        env_seed = run_seed(cfg.seed, step)
        if state['format'] == 1:
            update = step // (cfg.num_envs * cfg.rollout_steps)
            torch.manual_seed(env_seed)
            rng = np.random.default_rng(env_seed)
            print('Legacy checkpoint: restarting optimizer, RNG streams and episode statistics.',
                  file=sys.stderr, flush=True)
        else:
            optimizer.load_state_dict(state['optimizer'])
            if muon is not None and state.get('muon') is not None:
                muon.load_state_dict(state['muon'])
            if fh_opt is not None and state.get('fh_opt') is not None:
                fh_opt.load_state_dict(state['fh_opt'])
            if ema is not None and state.get('ema') is not None:
                ema.load_state_dict(state['ema'], device)
            update = state['update']
            episodes_total = state['episodes_total']
            recent.extend(state['recent'])
            rng.bit_generator.state = state['numpy_rng']
            torch.set_rng_state(state['torch_rng'])
            if device.type == 'cuda' and state['cuda_rng'] is not None:
                torch.cuda.set_rng_state(state['cuda_rng'], device)
        print(f'Resuming from step {step}, update {update} with fresh game episodes.', flush=True)
    del state

    forward_fn = torch.compile(model, dynamic=True) if (cfg.compile and device.type == 'cuda') else model
    env = make_env(cfg, cfg.num_envs, training=True)
    use_privileged = (cfg.model == 'alphadefect') and cfg.privileged
    if use_privileged:
        env.native.enable_critic_training()
    obs, info = env.reset(seed=env_seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(cfg), indent=2), encoding='utf-8')
    mask = info['mask']
    batch = Rollout(cfg.rollout_steps, cfg.num_envs, cfg.action_preview, cfg.combat_practice,
                    paper=cfg.model == 'alphadefect', use_privileged=use_privileged)
    practice_recent = deque(maxlen=100)
    practice_boss_results = [deque(maxlen=100) for _ in range(4)]
    print(f'{cfg.model} on {device}, {sum(p.numel() for p in model.parameters()):,} parameters'
          f' (opt={cfg.optimizer}, ema={cfg.ema_decay}, bf16={cfg.bf16 and device.type == "cuda"})', flush=True)
    board = SummaryWriter(str(out / 'tensorboard'), flush_secs=10) if SummaryWriter is not None else nullcontext()
    with (out / 'metrics.jsonl').open('w', encoding='utf-8') as log, board as writer:
        while step < cfg.total_steps:
            start = perf_counter()
            obs, mask, last, episodes = batch.collect(env, model, obs, mask, device, bf16=cfg.bf16,
                                                      macro_explore=getattr(cfg, 'macro_explore', 0.0))
            sampled = perf_counter()
            stats = optimize(model, optimizer, batch, last, cfg, device, rng,
                             own_clip=own_clip, muon=muon, fh_opt=fh_opt, forward_fn=forward_fn)
            if ema is not None:
                ema.update(model)
            update += 1
            step += batch.actions.size
            for ep in episodes:
                if ep.get('practice'):
                    practice_recent.append(ep)
                    if ep['room'] == 'BOSS' and not ep['truncated']:
                        practice_boss_results[ep['act'] - 1].append(ep['won'])
                    continue
                episodes_total += 1
                summary = {key: ep[key] for key in ('act', 'floor', 'won', 'final_act', 'truncated', 'return', 'length')}
                summary['stalled'] = bool(ep.get('stalled', False))
                summary['path'] = [room for room in ep['path'] if room['room'] == 'BOSS']
                recent.append(summary)
            final = step >= cfg.total_steps
            elapsed = perf_counter() - start
            speed = {'steps_per_second': batch.actions.size / elapsed,
                     'rollout_steps_per_second': batch.actions.size / (sampled - start)}
            stats['learning_rate'] = optimizer.param_groups[0]['lr']
            train_stats = summarize(recent)
            train_stats['episodes_total'] = episodes_total
            row = {'step': step, 'update': update, **speed, 'train': train_stats, **stats}
            if cfg.combat_practice:
                n = len(practice_recent)
                completed = sum(not e['truncated'] for e in practice_recent)
                synth_completed = [e for e in practice_recent if e.get('synthetic') and not e['truncated']]
                bank_completed = [e for e in practice_recent if e.get('practice_source') == 'bank' and not e['truncated']]
                row['practice'] = {
                    'pool_size': env.native.practice_pool_size,
                    'step_share': float(batch.practice.mean()),
                    'episodes': n,
                    'win_rate': sum(e['won'] for e in practice_recent) / completed if completed else None,
                    'mean_hp_lost': sum(e['hp_lost'] for e in practice_recent) / n if n else None,
                    'boss_share': sum(e['room'] == 'BOSS' for e in practice_recent) / n if n else None,
                    'elite_share': sum(e['room'] == 'ELITE' for e in practice_recent) / n if n else None,
                    'synthetic_share': sum(bool(e.get('synthetic')) for e in practice_recent) / n if n else None,
                    'synthetic_win_rate': (sum(e['won'] for e in synth_completed) / len(synth_completed)
                                           if synth_completed else None),
                    'bank_share': sum(e.get('practice_source') == 'bank' for e in practice_recent) / n if n else None,
                    'bank_win_rate': (sum(e['won'] for e in bank_completed) / len(bank_completed)
                                      if bank_completed else None),
                    'synergy_share': sum(e.get('practice_source') == 'synergy' for e in practice_recent) / n if n else None,
                    'random_share': sum(e.get('practice_source') == 'random' for e in practice_recent) / n if n else None,
                }
                for act, results in enumerate(practice_boss_results, start=1):
                    row['practice'][f'act{act}_boss_win_rate'] = sum(results) / len(results) if results else None
                    row['practice'][f'act{act}_boss_episodes'] = len(results)
            if final or update % cfg.save_every == 0:
                checkpoint(out / 'latest.pt', model, optimizer, cfg, step, update,
                           rng, device, recent, episodes_total, muon=muon, fh_opt=fh_opt, ema=ema)
            if cfg.eval_episodes and (final or (cfg.eval_every and update % cfg.eval_every == 0)):
                row['eval'] = evaluate(model, cfg, cfg.eval_episodes, cfg.eval_seed, device, ema=ema)
            line = json.dumps(row, allow_nan=False)
            log.write(line + '\n')
            log.flush()
            if writer is not None:
                write_scalars(writer, 'ppo', stats, step)
                write_scalars(writer, 'speed', speed, step)
                write_scalars(writer, 'train', train_stats, step)
                if cfg.combat_practice:
                    write_scalars(writer, 'practice', row['practice'], step)
                if 'eval' in row:
                    write_scalars(writer, 'eval', row['eval'], step)
            if update == 1 or final or update % cfg.log_every == 0 or 'eval' in row:
                print(line, flush=True)


if __name__ == '__main__':
    main()
