"""Vectorized 64-tick local foraging, working-memory, and thermoregulation environments (E0, E1, E2).

Engineered to be 100% branchless (zero host-device CUDA syncs inside the 64-tick loop) and free of
in-loop torch.Generator calls so TorchInductor (torch.compile) fuses tick physics and neural stepping
into native Triton kernels while remaining 100% deterministic from episode_seed.
"""
from __future__ import annotations

import math
import os
from typing import Tuple

import torch
from torch import Tensor

from .config import KaryonConfig, derive_stream_seed
from .genetics import DevelopedBrains


def get_regime_state(env_id: str, generation_idx: int, cfg: KaryonConfig) -> Tuple[int, int, float]:
    """Return (axis1_sign, axis2_sign, m_env_scalar) for the given environment and generation."""
    if env_id in ("E0", "E1"):
        return 1, 1, 0.0
    if env_id == "E2":
        s1 = 1 if ((generation_idx // cfg.e2_period_axis1) % 2 == 0) else -1
        s2 = 1 if ((generation_idx // cfg.e2_period_axis2) % 2 == 0) else -1
        m_env = float(2 * s1 + s2) / 3.0
        return s1, s2, m_env
    raise ValueError(f"Unknown env_id: {env_id}")


def compute_metabolic_defect_load(
    defect_counts: Tensor,  # [W, P, 2, C, L] int16
    dosage_mode: str,
    cfg: KaryonConfig,
) -> Tensor:
    """Compute partially recessive metabolic load penalty Delta E_load <= 0 per organism [W, P]."""
    if dosage_mode == "1n_haploid":
        d1 = defect_counts[:, :, 0].to(torch.float32).sum(dim=(-2, -1))
        return -cfg.s_defect * d1
    d1 = defect_counts[:, :, 0].to(torch.float32)
    d2 = defect_counts[:, :, 1].to(torch.float32)
    homo = torch.minimum(d1, d2)
    hetero = (d1 - d2).abs()
    eff_defects = (homo + cfg.h_defect * hetero).sum(dim=(-2, -1))
    return -cfg.s_defect * eff_defects


def _tick_step_e0(
    pos: Tensor,
    heading: Tensor,
    vel: Tensor,
    patches: Tensor,
    h_state: Tensor,
    net_energy: Tensor,
    patch_values: Tensor,
    respawn_ring: Tensor,
    b_idx_base: Tensor,
    tick_offset: int,
    w_rec: Tensor,
    w_in: Tensor,
    w_out: Tensor,
    bias: Tensor,
    alpha: Tensor,
    basal_cost: float,
    move_cost: float,
    shield_cost: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Single fused E0 sensory-neural-kinematic step (zero syncs, zero RNG graph breaks)."""
    bsz = pos.shape[0]
    rel = patches - pos.unsqueeze(1)  # [B, 4, 2]
    dist = torch.sqrt((rel * rel).sum(dim=-1) + 1e-6)  # [B, 4]

    _, top2_idx = torch.topk(-dist, k=2, dim=1)
    idx1 = top2_idx[:, 0]
    idx2 = top2_idx[:, 1]

    cos_h = torch.cos(heading)
    sin_h = torch.sin(heading)

    rel1 = rel.gather(1, idx1.view(bsz, 1, 1).expand(bsz, 1, 2)).squeeze(1)
    d1 = dist.gather(1, idx1.unsqueeze(1)).squeeze(1)
    prox1 = torch.exp(-1.4 * d1)
    inv_d1 = 1.0 / (d1 + 1e-4)
    ego_x1 = (rel1[:, 0] * cos_h + rel1[:, 1] * sin_h) * inv_d1
    ego_y1 = (-rel1[:, 0] * sin_h + rel1[:, 1] * cos_h) * inv_d1

    rel2 = rel.gather(1, idx2.view(bsz, 1, 1).expand(bsz, 1, 2)).squeeze(1)
    d2 = dist.gather(1, idx2.unsqueeze(1)).squeeze(1)
    prox2 = torch.exp(-1.4 * d2)
    inv_d2 = 1.0 / (d2 + 1e-4)
    ego_x2 = (rel2[:, 0] * cos_h + rel2[:, 1] * sin_h) * inv_d2
    ego_y2 = (-rel2[:, 0] * sin_h + rel2[:, 1] * cos_h) * inv_d2

    zeros = torch.zeros_like(vel)
    obs = torch.stack(
        [
            ego_x1 * prox1,
            ego_y1 * prox1,
            prox1,
            prox1,
            ego_x2 * prox2,
            ego_y2 * prox2,
            prox2,
            prox2,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            vel,
        ],
        dim=1,
    )

    in_drive = torch.bmm(obs.unsqueeze(1), w_in).squeeze(1)
    rec_drive = torch.bmm(h_state.unsqueeze(1), w_rec).squeeze(1)
    h_next = (1.0 - alpha) * h_state + alpha * torch.tanh(bias + in_drive + rec_drive)
    act = torch.tanh(torch.bmm(h_next.unsqueeze(1), w_out).squeeze(1))

    thrust = act[:, 0]
    turn = act[:, 1]
    shield = act[:, 2]

    heading_next = heading + 0.48 * turn
    vel_next = 0.45 * vel + 0.095 * (0.5 * (thrust + 1.0))
    pos_x = (pos[:, 0] + vel_next * torch.cos(heading_next)).clamp(-1.6, 1.6)
    pos_y = (pos[:, 1] + vel_next * torch.sin(heading_next)).clamp(-1.6, 1.6)
    pos_next = torch.stack([pos_x, pos_y], dim=1)

    new_rel = patches - pos_next.unsqueeze(1)
    new_dist = torch.sqrt((new_rel * new_rel).sum(dim=-1) + 1e-6)
    hit_patch = new_dist < 0.28  # [B, 4]
    gain = (hit_patch.to(torch.float32) * patch_values).sum(dim=-1)

    # Deterministic branchless respawn lookup from pre-seeded [1024, 4, 2] ring
    ring_idx = (b_idx_base + tick_offset) & 1023
    respawn = (pos_next.unsqueeze(1) + respawn_ring[ring_idx]).clamp(-1.45, 1.45)
    patches_next = torch.where(hit_patch.unsqueeze(-1), respawn, patches)

    step_cost = basal_cost + move_cost * (thrust * thrust + 0.5 * turn * turn) + shield_cost * (shield * shield)
    energy_next = net_energy + gain - step_cost
    return pos_next, heading_next, vel_next, patches_next, h_next, energy_next


def _tick_step_complex(
    pos: Tensor,
    heading: Tensor,
    vel: Tensor,
    patches: Tensor,
    beacon_pos: Tensor,
    h_state: Tensor,
    net_energy: Tensor,
    sig_template: Tensor,
    patch_values: Tensor,
    wave_phase: Tensor,
    respawn_ring: Tensor,
    beacon_ring: Tensor,
    b_idx_base: Tensor,
    tick_idx: int,
    pulse_on: float,
    s1_pos: float,
    s2_f: float,
    w_rec: Tensor,
    w_in: Tensor,
    w_out: Tensor,
    bias: Tensor,
    alpha: Tensor,
    basal_cost: float,
    move_cost: float,
    shield_cost: float,
    beacon_yield: float,
    thermal_drain: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Single fused E1/E2 sensory-neural-kinematic step (zero syncs, zero RNG graph breaks)."""
    bsz = pos.shape[0]
    rel = patches - pos.unsqueeze(1)
    dist = torch.sqrt((rel * rel).sum(dim=-1) + 1e-6)

    _, top2_idx = torch.topk(-dist, k=2, dim=1)
    idx1 = top2_idx[:, 0]
    idx2 = top2_idx[:, 1]

    cos_h = torch.cos(heading)
    sin_h = torch.sin(heading)

    rel1 = rel.gather(1, idx1.view(bsz, 1, 1).expand(bsz, 1, 2)).squeeze(1)
    d1 = dist.gather(1, idx1.unsqueeze(1)).squeeze(1)
    prox1 = torch.exp(-1.4 * d1)
    inv_d1 = 1.0 / (d1 + 1e-4)
    ego_x1 = (rel1[:, 0] * cos_h + rel1[:, 1] * sin_h) * inv_d1
    ego_y1 = (-rel1[:, 0] * sin_h + rel1[:, 1] * cos_h) * inv_d1
    sig1 = sig_template[idx1]

    rel2 = rel.gather(1, idx2.view(bsz, 1, 1).expand(bsz, 1, 2)).squeeze(1)
    d2 = dist.gather(1, idx2.unsqueeze(1)).squeeze(1)
    prox2 = torch.exp(-1.4 * d2)
    inv_d2 = 1.0 / (d2 + 1e-4)
    ego_x2 = (rel2[:, 0] * cos_h + rel2[:, 1] * sin_h) * inv_d2
    ego_y2 = (-rel2[:, 0] * sin_h + rel2[:, 1] * cos_h) * inv_d2
    sig2 = sig_template[idx2]

    brel = beacon_pos - pos
    bd = torch.sqrt((brel * brel).sum(dim=-1) + 1e-6)
    inv_bd = pulse_on / (bd + 1e-4)
    b_ego_x = (brel[:, 0] * cos_h + brel[:, 1] * sin_h) * inv_bd
    b_ego_y = (-brel[:, 0] * sin_h + brel[:, 1] * cos_h) * inv_bd

    wave_raw = torch.sin(2.1 * pos[:, 0] + (0.16 * float(tick_idx)) + wave_phase)
    in_wave = (wave_raw > 0.25).to(torch.float32)

    obs = torch.stack(
        [
            ego_x1 * prox1,
            ego_y1 * prox1,
            sig1[:, 0] * prox1,
            sig1[:, 1] * prox1,
            ego_x2 * prox2,
            ego_y2 * prox2,
            sig2[:, 0] * prox2,
            sig2[:, 1] * prox2,
            b_ego_x * s1_pos,
            b_ego_y * s1_pos,
            b_ego_x * (1.0 - s1_pos),
            b_ego_y * (1.0 - s1_pos),
            s2_f * in_wave,
            vel,
        ],
        dim=1,
    )

    in_drive = torch.bmm(obs.unsqueeze(1), w_in).squeeze(1)
    rec_drive = torch.bmm(h_state.unsqueeze(1), w_rec).squeeze(1)
    h_next = (1.0 - alpha) * h_state + alpha * torch.tanh(bias + in_drive + rec_drive)
    act = torch.tanh(torch.bmm(h_next.unsqueeze(1), w_out).squeeze(1))

    thrust = act[:, 0]
    turn = act[:, 1]
    shield = act[:, 2]

    heading_next = heading + 0.48 * turn
    vel_next = 0.45 * vel + 0.095 * (0.5 * (thrust + 1.0))
    pos_x = (pos[:, 0] + vel_next * torch.cos(heading_next)).clamp(-1.6, 1.6)
    pos_y = (pos[:, 1] + vel_next * torch.sin(heading_next)).clamp(-1.6, 1.6)
    pos_next = torch.stack([pos_x, pos_y], dim=1)

    new_rel = patches - pos_next.unsqueeze(1)
    new_dist = torch.sqrt((new_rel * new_rel).sum(dim=-1) + 1e-6)
    hit_patch = new_dist < 0.28
    gain = (hit_patch.to(torch.float32) * patch_values).sum(dim=-1)

    ring_idx = (b_idx_base + (tick_idx * 131)) & 1023
    respawn = (pos_next.unsqueeze(1) + respawn_ring[ring_idx]).clamp(-1.45, 1.45)
    patches_next = torch.where(hit_patch.unsqueeze(-1), respawn, patches)

    b_dist = torch.sqrt(((beacon_pos - pos_next) ** 2).sum(dim=-1) + 1e-6)
    hit_b = b_dist < 0.30
    gain = gain + hit_b.to(torch.float32) * beacon_yield
    nb_pos = (pos_next + beacon_ring[ring_idx]).clamp(-1.45, 1.45)
    beacon_next = torch.where(hit_b.unsqueeze(-1), nb_pos, beacon_pos)

    protection = (s2_f * shield).clamp(0.0, 1.0)
    step_cost = (
        basal_cost
        + move_cost * (thrust * thrust + 0.5 * turn * turn)
        + shield_cost * (shield * shield)
        + thermal_drain * in_wave * (1.0 - protection)
    )
    energy_next = net_energy + gain - step_cost
    return pos_next, heading_next, vel_next, patches_next, beacon_next, h_next, energy_next


# Enable TorchInductor fusion on Linux CUDA (Modal L40S/A100); keep eager on Windows where Triton isn't shipped
_USE_COMPILE = (os.name != "nt") and (os.environ.get("KARYON_DISABLE_COMPILE", "0") != "1")
if _USE_COMPILE:
    import torch._dynamo

    torch._dynamo.config.suppress_errors = True
_FAST_STEP_E0 = torch.compile(_tick_step_e0) if _USE_COMPILE else _tick_step_e0
_FAST_STEP_COMPLEX = torch.compile(_tick_step_complex) if _USE_COMPILE else _tick_step_complex


def simulate_lifetime_episode(
    brains: DevelopedBrains,
    defect_counts: Tensor,      # [W, P, 2, C, L]
    alive_mask: Tensor,         # [W, P]
    env_id: str,
    axis1_sign: int,
    axis2_sign: int,
    dosage_mode: str,
    load_enabled: bool,
    cfg: KaryonConfig,
    episode_seed: int,
) -> Tensor:
    """Run one 64-tick lifetime episode across all W*P organisms in fused GPU tensor arithmetic."""
    w_count, p_count = alive_mask.shape
    bsz = w_count * p_count
    device = brains.w_rec.device

    rng = torch.Generator(device=device)
    rng.manual_seed(derive_stream_seed(episode_seed, 303))

    pos = torch.zeros((bsz, 2), dtype=torch.float32, device=device)
    heading = (2.0 * math.pi) * torch.rand((bsz,), generator=rng, device=device)
    vel = torch.zeros((bsz,), dtype=torch.float32, device=device)

    patch_angles = (2.0 * math.pi) * torch.rand((bsz, 4), generator=rng, device=device)
    patch_radii = 0.45 + 0.85 * torch.rand((bsz, 4), generator=rng, device=device)
    patches = torch.stack(
        [patch_radii * torch.cos(patch_angles), patch_radii * torch.sin(patch_angles)], dim=-1
    )

    # Pre-sample deterministic respawn rings [1024, 4, 2] and [1024, 2] outside the 64-tick loop
    r_ang = (2.0 * math.pi) * torch.rand((1024, 4), generator=rng, device=device)
    r_rad = 0.60 + 0.70 * torch.rand((1024, 4), generator=rng, device=device)
    respawn_ring = torch.stack([r_rad * torch.cos(r_ang), r_rad * torch.sin(r_ang)], dim=-1)

    nb_ang = (2.0 * math.pi) * torch.rand((1024,), generator=rng, device=device)
    beacon_ring = 0.95 * torch.stack([torch.cos(nb_ang), torch.sin(nb_ang)], dim=-1)
    b_idx_base = (torch.arange(bsz, device=device, dtype=torch.int64) * 73) & 1023

    sig_template = torch.tensor(
        [[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]], dtype=torch.float32, device=device
    )

    h_state = torch.zeros((bsz, cfg.n_neurons), dtype=torch.float32, device=device)
    net_energy = torch.zeros((bsz,), dtype=torch.float32, device=device)

    if env_id == "E0":
        patch_values = torch.full((1, 4), float(cfg.e0_food_yield), dtype=torch.float32, device=device)
        for tick in range(cfg.lifetime_ticks):
            pos, heading, vel, patches, h_state, net_energy = _FAST_STEP_E0(
                pos,
                heading,
                vel,
                patches,
                h_state,
                net_energy,
                patch_values,
                respawn_ring,
                b_idx_base,
                tick * 131,
                brains.w_rec,
                brains.w_in,
                brains.w_out,
                brains.bias,
                brains.alpha,
                float(cfg.basal_cost_per_tick),
                float(cfg.move_cost_scale),
                float(cfg.shield_cost_scale),
            )
    else:
        is_edible = (-float(axis1_sign) * (sig_template[:, 0] * sig_template[:, 1])) > 0.0
        vals = torch.where(
            is_edible,
            torch.tensor(float(cfg.e1_chem_yield), device=device),
            torch.tensor(-float(cfg.e1_toxin_penalty), device=device),
        )
        patch_values = vals.unsqueeze(0)
        b_ang = (2.0 * math.pi) * torch.rand((bsz,), generator=rng, device=device)
        beacon_pos = 0.95 * torch.stack([torch.cos(b_ang), torch.sin(b_ang)], dim=-1)
        wave_phase = (2.0 * math.pi) * torch.rand((bsz,), generator=rng, device=device)
        s1_pos = 1.0 if axis1_sign > 0 else 0.0
        s2_f = float(axis2_sign)

        for tick in range(cfg.lifetime_ticks):
            pulse_on = 1.0 if (tick % cfg.pulse_period == 0) else 0.0
            pos, heading, vel, patches, beacon_pos, h_state, net_energy = _FAST_STEP_COMPLEX(
                pos,
                heading,
                vel,
                patches,
                beacon_pos,
                h_state,
                net_energy,
                sig_template,
                patch_values,
                wave_phase,
                respawn_ring,
                beacon_ring,
                b_idx_base,
                tick,
                pulse_on,
                s1_pos,
                s2_f,
                brains.w_rec,
                brains.w_in,
                brains.w_out,
                brains.bias,
                brains.alpha,
                float(cfg.basal_cost_per_tick),
                float(cfg.move_cost_scale),
                float(cfg.shield_cost_scale),
                float(cfg.e1_beacon_yield),
                float(cfg.e1_thermal_drain),
            )

    net_energy = net_energy - cfg.synapse_cost * brains.synapse_count
    net_out = net_energy.view(w_count, p_count)

    if load_enabled:
        net_out = net_out + compute_metabolic_defect_load(defect_counts, dosage_mode, cfg)

    return torch.where(alive_mask, net_out, torch.zeros_like(net_out))
