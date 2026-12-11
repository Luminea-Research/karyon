"""Vectorized 6-step generational cycle, Common-Garden evaluator, and mechanistic diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from .config import (
    ArmSpec,
    DISC_DIM,
    DISC_ON,
    FLOAT_DIM,
    KaryonConfig,
    LOCI_PER_CHROM,
    NUM_CHROMOSOMES,
    TOTAL_LOCI,
    derive_stream_seed,
)
from .ecology import get_regime_state, simulate_lifetime_episode
from .genetics import (
    PopulationState,
    create_founder_population,
    develop_phenotypes,
    meiosis_gametogenesis,
    mutate_germline,
)


@dataclass
class GenerationMetrics:
    """Per-generation world-level demographic and genetic diagnostics [W]."""

    n_alive_end: Tensor          # [W] float32
    n_survivors: Tensor          # [W] float32
    ne_genealogical: Tensor      # [W] float32
    mean_arena_net: Tensor       # [W] float32
    mean_p_sex: Tensor           # [W] float32
    k_min_defects: Tensor        # [W] float32
    meselson_divergence: Tensor  # [W] float32
    multi_lineage_frac: Tensor   # [W] float32


def _symmetric_habitat_migration(
    pop: PopulationState,
    survivor_mask: Tensor,       # [W, P] bool
    survivor_energy: Tensor,     # [W, P] float32
    cfg: KaryonConfig,
    rng: torch.Generator,
) -> Tuple[PopulationState, Tensor, Tensor]:
    """Perform symmetric 1-for-1 slot migration across the 4 habitats within each world.

    Each slot swaps with a cyclic neighbor habitat (+1, +2, or +3 mod 4) at total rate m_mig = 0.04,
    preserving exact population and survivor counts per world with zero loops.
    """
    if cfg.num_habitats <= 1 or cfg.migration_rate <= 0.0:
        return pop, survivor_mask, survivor_energy

    w_count, p_count = survivor_mask.shape
    h_count = cfg.num_habitats
    k_hab = p_count // h_count
    device = survivor_mask.device

    # Draw pairwise disjoint cyclic exchanges: (+1 swap pairs (0,1),(2,3); +2 swap pairs (0,2),(1,3); +1 shifted (1,2),(3,0))
    # Total per-individual probability of moving to another habitat = m_mig.
    p_step = cfg.migration_rate / 3.0

    gf = pop.g_float.view(w_count, h_count, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM)
    gd = pop.g_disc.view(w_count, h_count, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM)
    dc = pop.defect_counts.view(w_count, h_count, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM)
    lin = pop.lineage_ids.view(w_count, h_count, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM)
    mod = pop.modifier_m.view(w_count, h_count, k_hab, 2)
    sex = pop.sex_is_female.view(w_count, h_count, k_hab)
    surv = survivor_mask.view(w_count, h_count, k_hab)
    ener = survivor_energy.view(w_count, h_count, k_hab)

    pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((1, 2), (3, 0))]
    for pair_a, pair_b in pairings:
        for h1, h2 in (pair_a, pair_b):
            do_swap = torch.rand((w_count, k_hab), generator=rng, device=device) < p_step

            def _swap_slices(t: Tensor) -> None:
                m = do_swap.view(w_count, k_hab, *([1] * (t.ndim - 3)))
                s1 = t[:, h1].clone()
                s2 = t[:, h2].clone()
                t[:, h1] = torch.where(m, s2, s1)
                t[:, h2] = torch.where(m, s1, s2)

            _swap_slices(gf)
            _swap_slices(gd)
            _swap_slices(dc)
            _swap_slices(lin)
            _swap_slices(mod)
            _swap_slices(sex)
            _swap_slices(surv)
            _swap_slices(ener)

    new_pop = PopulationState(
        g_float=gf.view(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM),
        g_disc=gd.view(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM),
        defect_counts=dc.view(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM),
        lineage_ids=lin.view(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM),
        modifier_m=mod.view(w_count, p_count, 2),
        alive_mask=surv.view(w_count, p_count),
        sex_is_female=sex.view(w_count, p_count),
    )
    return new_pop, surv.view(w_count, p_count), ener.view(w_count, p_count)


def _draw_capped_tournament_parents(
    scores: Tensor,          # [H, K_hab] float32 (-inf for ineligible)
    eligible: Tensor,        # [H, K_hab] bool
    r_hab: Tensor,           # [H] int64 active offspring count in 0..K_hab
    c_max: int,
    k_tour: int,
    need_two_parents: bool,
    rng: torch.Generator,
    eligible_p2: Tensor | None = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Vectorized tournament parent selection with participation cap across all H = W*4 habitats.

    Draws in 8 micro-rounds of K_hab//8 slots so participation counters update dynamically.
    Returns (p1_idx [H, K_hab], p2_idx [H, K_hab], genetic_contrib [H, K_hab] in gamete units).
    """
    h_tot, k_hab = scores.shape
    device = scores.device
    if eligible_p2 is None:
        eligible_p2 = eligible

    p1_out = torch.zeros((h_tot, k_hab), dtype=torch.int64, device=device)
    p2_out = torch.zeros((h_tot, k_hab), dtype=torch.int64, device=device)
    contrib = torch.zeros((h_tot, k_hab), dtype=torch.int64, device=device)

    n_rounds = 8
    chunk = (k_hab + n_rounds - 1) // n_rounds
    neg_inf = torch.tensor(-1e30, dtype=torch.float32, device=device)

    for rnd in range(n_rounds):
        s_start = rnd * chunk
        s_end = min(k_hab, s_start + chunk)
        m_slots = s_end - s_start
        if m_slots <= 0:
            continue

        slot_ids = torch.arange(s_start, s_end, device=device).unsqueeze(0)  # [1, M]
        slot_active = slot_ids < r_hab.unsqueeze(1)  # [H, M]

        # Enforce cap where possible; if all eligible in a bottlenecked habitat hit cap, allow fallback to eligible
        under_cap1 = eligible & (contrib < c_max)
        has_under1 = under_cap1.any(dim=1, keepdim=True)
        pool1 = torch.where(has_under1, under_cap1, eligible)

        # Uniformly draw k_tour candidates per slot exclusively from true eligible pool1 via multinomial
        weights1 = pool1.to(torch.float32)
        empty1 = weights1.sum(dim=1, keepdim=True) <= 0.0
        safe_weights1 = torch.where(empty1, torch.ones_like(weights1), weights1)
        cand1 = torch.multinomial(
            safe_weights1, m_slots * k_tour, replacement=True, generator=rng
        ).view(h_tot, m_slots, k_tour)

        eff_scores1 = torch.where(
            pool1, scores + 1e-5 * torch.rand((h_tot, k_hab), generator=rng, device=device), neg_inf
        )
        c_scores1 = eff_scores1.unsqueeze(1).expand(h_tot, m_slots, k_hab).gather(2, cand1)
        win_pos1 = c_scores1.argmax(dim=2)
        w1 = cand1.gather(2, win_pos1.unsqueeze(2)).squeeze(2)  # [H, M]
        p1_out[:, s_start:s_end] = w1

        inc1 = slot_active.to(torch.int64) * (1 if need_two_parents else 2)
        contrib.scatter_add_(1, w1, inc1)

        if need_two_parents:
            under_cap2 = eligible_p2 & (contrib < c_max)
            has_under2 = under_cap2.any(dim=1, keepdim=True)
            pool2 = torch.where(has_under2, under_cap2, eligible_p2)

            weights2 = pool2.to(torch.float32)
            empty2 = weights2.sum(dim=1, keepdim=True) <= 0.0
            safe_weights2 = torch.where(empty2, torch.ones_like(weights2), weights2)
            cand2 = torch.multinomial(
                safe_weights2, m_slots * (k_tour + 1), replacement=True, generator=rng
            ).view(h_tot, m_slots, k_tour + 1)

            eff_scores2 = torch.where(
                pool2, scores + 1e-5 * torch.rand((h_tot, k_hab), generator=rng, device=device), neg_inf
            )
            c_scores2 = eff_scores2.unsqueeze(1).expand(h_tot, m_slots, k_hab).gather(2, cand2)
            # Penalize self-mating (cand2 == w1) whenever distinct mate exists
            is_self = cand2 == w1.unsqueeze(2)
            c_scores2 = torch.where(is_self, c_scores2 - 1e15, c_scores2)
            win_pos2 = c_scores2.argmax(dim=2)
            w2 = cand2.gather(2, win_pos2.unsqueeze(2)).squeeze(2)
            p2_out[:, s_start:s_end] = w2
            contrib.scatter_add_(1, w2, slot_active.to(torch.int64))

    return p1_out, p2_out, contrib


def compute_genetic_diagnostics(pop: PopulationState, dosage_mode: str) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute [W] k_min_defects, Meselson homolog divergence, and multi-lineage provenance fraction."""
    alive = pop.alive_mask  # [W, P]
    alive_f = alive.to(torch.float32)
    n_alive = alive_f.sum(dim=1).clamp(min=1.0)

    # 1. Least-loaded class k_min per world (total defects across genome among alive individuals)
    if dosage_mode == "1n_haploid":
        tot_def = pop.defect_counts[:, :, 0].to(torch.float32).sum(dim=(-2, -1))
    else:
        tot_def = pop.defect_counts.to(torch.float32).sum(dim=(-3, -2, -1))
    masked_def = torch.where(alive, tot_def, torch.full_like(tot_def, 1e9))
    k_min = masked_def.min(dim=1).values
    k_min = torch.where(alive.any(dim=1), k_min, torch.zeros_like(k_min))

    # 2. Meselson allelic divergence (mean L2 distance between Homolog 0 and Homolog 1 across active loci)
    if dosage_mode == "1n_haploid":
        meselson = torch.zeros_like(n_alive)
    else:
        active_loc = ((pop.g_disc[:, :, 0, :, :, DISC_ON] > 0) | (pop.g_disc[:, :, 1, :, :, DISC_ON] > 0)).to(
            torch.float32
        )
        diff_sq = ((pop.g_float[:, :, 0] - pop.g_float[:, :, 1]) ** 2).mean(dim=-1)  # [W, P, C, L]
        per_ind_div = (diff_sq * active_loc).sum(dim=(-2, -1)) / active_loc.sum(dim=(-2, -1)).clamp(min=1.0)
        meselson = (torch.sqrt(per_ind_div + 1e-12) * alive_f).sum(dim=1) / n_alive

    # 3. Multi-lineage provenance fraction (share of alive organisms carrying >= 2 distinct lineage IDs)
    lin_flat = pop.lineage_ids[:, :, 0].reshape(alive.shape[0], alive.shape[1], TOTAL_LOCI)
    if dosage_mode != "1n_haploid":
        lin_h2 = pop.lineage_ids[:, :, 1].reshape(alive.shape[0], alive.shape[1], TOTAL_LOCI)
        has_multi = (lin_flat != lin_flat[:, :, :1]).any(dim=-1) | (lin_h2 != lin_flat[:, :, :1]).any(dim=-1)
    else:
        has_multi = (lin_flat != lin_flat[:, :, :1]).any(dim=-1)
    multi_frac = (has_multi.to(torch.float32) * alive_f).sum(dim=1) / n_alive

    return k_min, meselson, multi_frac


def evaluate_common_garden(
    pop: PopulationState,
    arm: ArmSpec,
    generation_idx: int,
    cfg: KaryonConfig,
    cg_base_seed: int,
    override_regime: Tuple[int, int, float] | None = None,
) -> Tensor:
    """Evaluate frozen population across cfg.cg_episodes standardized episodes; returns [W] world means."""
    w_count, p_count = pop.alive_mask.shape
    device = pop.g_float.device

    if override_regime is not None:
        s1, s2, m_env_val = override_regime
    else:
        s1, s2, m_env_val = get_regime_state(arm.env_id, generation_idx, cfg)

    m_env = torch.full((w_count, p_count), m_env_val, dtype=torch.float32, device=device)
    brains = develop_phenotypes(pop.g_float, pop.g_disc, m_env, cfg, dosage_mode=arm.dosage_mode)

    acc = torch.zeros((w_count, p_count), dtype=torch.float32, device=device)
    for ep in range(cfg.cg_episodes):
        ep_seed = derive_stream_seed(cg_base_seed + generation_idx * 31 + ep, 707)
        acc = acc + simulate_lifetime_episode(
            brains=brains,
            defect_counts=pop.defect_counts,
            alive_mask=pop.alive_mask,
            env_id=arm.env_id,
            axis1_sign=s1,
            axis2_sign=s2,
            dosage_mode=arm.dosage_mode,
            load_enabled=arm.load_enabled,
            cfg=cfg,
            episode_seed=ep_seed,
        )
    mean_per_ind = acc / float(cfg.cg_episodes)

    alive_f = pop.alive_mask.to(torch.float32)
    world_alive = alive_f.sum(dim=1)
    world_mean = (mean_per_ind * alive_f).sum(dim=1) / world_alive.clamp(min=1.0)
    extinct_floor = torch.full_like(world_mean, float(cfg.y_extinct_floor))
    return torch.where(world_alive > 0.0, world_mean, extinct_floor)


def step_generation(
    pop: PopulationState,
    arm: ArmSpec,
    generation_idx: int,
    cfg: KaryonConfig,
    run_seed: int,
) -> Tuple[PopulationState, GenerationMetrics]:
    """Execute one complete 6-step generation across all W worlds in parallel."""
    w_count, p_count = pop.alive_mask.shape
    h_count = cfg.num_habitats
    k_hab = p_count // h_count
    h_tot = w_count * h_count
    device = pop.g_float.device

    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(derive_stream_seed(run_seed + generation_idx * 97, 505))

    # Step 1: Morphogenesis
    s1, s2, m_env_val = get_regime_state(arm.env_id, generation_idx, cfg)
    m_env = torch.full((w_count, p_count), m_env_val, dtype=torch.float32, device=device)
    brains = develop_phenotypes(pop.g_float, pop.g_disc, m_env, cfg, dosage_mode=arm.dosage_mode)

    # Step 2: 64-tick lifetime foraging, working memory, and thermoregulation
    ep_seed = derive_stream_seed(run_seed + generation_idx * 131, 606)
    net_y = simulate_lifetime_episode(
        brains=brains,
        defect_counts=pop.defect_counts,
        alive_mask=pop.alive_mask,
        env_id=arm.env_id,
        axis1_sign=s1,
        axis2_sign=s2,
        dosage_mode=arm.dosage_mode,
        load_enabled=arm.load_enabled,
        cfg=cfg,
        episode_seed=ep_seed,
    )
    end_energy = cfg.e_init + net_y

    alive_f = pop.alive_mask.to(torch.float32)
    mean_arena_net = (net_y * alive_f).sum(dim=1) / alive_f.sum(dim=1).clamp(min=1.0)

    # Step 3: Viability selection
    survivors = pop.alive_mask & (end_energy > cfg.e_min_viable)
    n_survivors_world = survivors.to(torch.float32).sum(dim=1)

    # Step 4: Symmetric inter-habitat migration among survivors
    pop_mig, surv_mig, ener_mig = _symmetric_habitat_migration(pop, survivors, end_energy, cfg, gen_rng)

    # Step 5: Local Beverton-Holt recruitment & capped tournament parent selection per habitat
    surv_h = surv_mig.view(h_tot, k_hab)
    ener_h = ener_mig.view(h_tot, k_hab)
    sex_fem_h = pop_mig.sex_is_female.view(h_tot, k_hab)

    n_surv_h = surv_h.to(torch.float32).sum(dim=1)
    if arm.repro_mode == "anisogamous_2x":
        fem_surv = surv_h & sex_fem_h
        male_surv = surv_h & (~sex_fem_h)
        n_fem_h = fem_surv.to(torch.float32).sum(dim=1)
        n_male_h = male_surv.to(torch.float32).sum(dim=1)
        bh_num = cfg.f0_fertility * n_fem_h
        bh_den = 1.0 + (cfg.f0_fertility - 1.0) * (n_fem_h / float(k_hab))
        raw_r = torch.round(bh_num / bh_den).to(torch.int64).clamp(0, k_hab)
        viable_hab = (n_fem_h >= 1.0) & (n_male_h >= 1.0)
        r_hab = torch.where(viable_hab, raw_r, torch.zeros_like(raw_r))
        elig_p1 = fem_surv
        elig_p2 = male_surv
        need_two = True
    else:
        bh_num = cfg.f0_fertility * n_surv_h
        bh_den = 1.0 + (cfg.f0_fertility - 1.0) * (n_surv_h / float(k_hab))
        raw_r = torch.round(bh_num / bh_den).to(torch.int64).clamp(0, k_hab)
        viable_hab = n_surv_h >= 2.0
        r_hab = torch.where(viable_hab, raw_r, torch.zeros_like(raw_r))
        elig_p1 = surv_h
        elig_p2 = surv_h
        need_two = arm.repro_mode in ("sexual", "modifier", "free_shuffle")

    # Max genetic participation cap normalized in haploid gamete equivalents (= 8 -> 4 full genomes)
    c_max_gamete_equiv = cfg.max_sexual_gametes
    p1_idx, p2_idx, contrib_gam = _draw_capped_tournament_parents(
        scores=ener_h,
        eligible=elig_p1,
        r_hab=r_hab,
        c_max=c_max_gamete_equiv,
        k_tour=cfg.tournament_k,
        need_two_parents=need_two,
        rng=gen_rng,
        eligible_p2=elig_p2,
    )

    slot_ids = torch.arange(k_hab, device=device).unsqueeze(0)
    new_alive_h = slot_ids < r_hab.unsqueeze(1)  # [H, K_hab]
    new_alive = new_alive_h.view(w_count, p_count)
    n_alive_end = new_alive.to(torch.float32).sum(dim=1)

    # Empirical genealogical Ne per world from realized gamete contribution variance across survivors
    contrib_w = contrib_gam.view(w_count, p_count).to(torch.float32)
    surv_w_f = surv_mig.to(torch.float32)
    n_par_w = surv_w_f.sum(dim=1).clamp(min=1.0)
    mean_k = (contrib_w * surv_w_f).sum(dim=1) / n_par_w
    var_k = (((contrib_w - mean_k.unsqueeze(1)) ** 2) * surv_w_f).sum(dim=1) / n_par_w
    if arm.repro_mode == "apomixis":
        # Convert gamete units back to clonal offspring count k_off = contrib / 2
        var_off = var_k / 4.0
        mean_off = (mean_k / 2.0).clamp(min=1e-4)
        ne_world = (n_par_w * mean_off) / (var_off / mean_off).clamp(min=0.25)
    else:
        ne_world = (4.0 * n_par_w - 2.0).clamp(min=1.0) / (2.0 + var_k).clamp(min=0.5)
    ne_world = torch.where(n_survivors_world >= 2.0, ne_world, torch.zeros_like(ne_world))

    # Step 6: Gametogenesis / Apomixis / Free-Shuffle / Modifier & Germline Mutation
    gf_h = pop_mig.g_float.view(h_tot, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM)
    gd_h = pop_mig.g_disc.view(h_tot, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM)
    dc_h = pop_mig.defect_counts.view(h_tot, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM)
    lin_h = pop_mig.lineage_ids.view(h_tot, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM)
    mod_h = pop_mig.modifier_m.view(h_tot, k_hab, 2)

    def _gather_ind(src: Tensor, idx: Tensor) -> Tensor:
        view_idx = idx.view(h_tot, k_hab, *([1] * (src.ndim - 2))).expand_as(src)
        return torch.gather(src, 1, view_idx)

    p1_gf = _gather_ind(gf_h, p1_idx)
    p1_gd = _gather_ind(gd_h, p1_idx)
    p1_dc = _gather_ind(dc_h, p1_idx)
    p1_lin = _gather_ind(lin_h, p1_idx)
    p1_mod = _gather_ind(mod_h, p1_idx)

    cur_p_sex = torch.sigmoid(pop_mig.modifier_m[:, :, 0] + pop_mig.modifier_m[:, :, 1])
    mean_p_sex = (cur_p_sex * surv_w_f).sum(dim=1) / n_par_w

    if arm.repro_mode == "apomixis":
        child_gf = p1_gf
        child_gd = p1_gd
        child_dc = p1_dc
        child_lin = p1_lin
        child_mod = p1_mod
        mean_p_sex = torch.zeros_like(mean_p_sex)
    else:
        p2_gf = _gather_ind(gf_h, p2_idx)
        p2_gd = _gather_ind(gd_h, p2_idx)
        p2_dc = _gather_ind(dc_h, p2_idx)
        p2_lin = _gather_ind(lin_h, p2_idx)
        p2_mod = _gather_ind(mod_h, p2_idx)

        flat_n = h_tot * k_hab
        gam1_f, gam1_d, gam1_dc, gam1_lin = meiosis_gametogenesis(
            p1_gf.reshape(flat_n, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM),
            p1_gd.reshape(flat_n, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM),
            p1_dc.reshape(flat_n, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM),
            p1_lin.reshape(flat_n, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM),
            cfg,
            gen_rng,
        )

        if arm.repro_mode == "free_shuffle":
            # A05: Draw each of the 64 loci independently from a random survivor within the SAME habitat
            surv_rank = surv_h.to(torch.float32) + 0.01 * torch.rand((h_tot, k_hab), generator=gen_rng, device=device)
            n_elig_max = int(max(2, surv_h.sum(dim=1).max().item())) if surv_h.any() else 2
            n_elig_max = min(k_hab, n_elig_max)
            _, top_s = torch.topk(surv_rank, k=n_elig_max, dim=1)  # [H, S_max]
            # Per habitat, per offspring, per locus: pick uniformly among actual n_surv_h[h] survivors
            n_surv_int = surv_h.sum(dim=1).clamp(min=1).view(h_tot, 1, 1)  # [H, 1, 1]
            rand_u = torch.randint(0, 65536, (h_tot, k_hab, TOTAL_LOCI), generator=gen_rng, device=device)
            pick_pos = rand_u % n_surv_int  # [H, K_hab, 64]
            donor_slot = top_s.unsqueeze(1).expand(h_tot, k_hab, n_elig_max).gather(2, pick_pos)  # [H, K_hab, 64]
            donor_hom = torch.randint(0, 2, (h_tot, k_hab, TOTAL_LOCI), generator=gen_rng, device=device)

            gf_flat_loci = gf_h.view(h_tot, k_hab, 2, TOTAL_LOCI, FLOAT_DIM).permute(0, 3, 1, 2, 4)  # [H, 64, K, 2, 22]
            gd_flat_loci = gd_h.view(h_tot, k_hab, 2, TOTAL_LOCI, DISC_DIM).permute(0, 3, 1, 2, 4)
            dc_flat_loci = dc_h.view(h_tot, k_hab, 2, TOTAL_LOCI).permute(0, 3, 1, 2)
            ln_flat_loci = lin_h.view(h_tot, k_hab, 2, TOTAL_LOCI).permute(0, 3, 1, 2)

            d_slot_t = donor_slot.transpose(1, 2)  # [H, 64, K_hab]
            d_hom_t = donor_hom.transpose(1, 2)    # [H, 64, K_hab]

            s_gf = gf_flat_loci.gather(
                2, d_slot_t.view(h_tot, TOTAL_LOCI, k_hab, 1, 1).expand(h_tot, TOTAL_LOCI, k_hab, 2, FLOAT_DIM)
            )
            gam2_f = (
                s_gf.gather(
                    3, d_hom_t.view(h_tot, TOTAL_LOCI, k_hab, 1, 1).expand(h_tot, TOTAL_LOCI, k_hab, 1, FLOAT_DIM)
                )
                .squeeze(3)
                .permute(0, 2, 1, 3)
                .reshape(flat_n, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM)
            )

            s_gd = gd_flat_loci.gather(
                2, d_slot_t.view(h_tot, TOTAL_LOCI, k_hab, 1, 1).expand(h_tot, TOTAL_LOCI, k_hab, 2, DISC_DIM)
            )
            gam2_d = (
                s_gd.gather(
                    3, d_hom_t.view(h_tot, TOTAL_LOCI, k_hab, 1, 1).expand(h_tot, TOTAL_LOCI, k_hab, 1, DISC_DIM)
                )
                .squeeze(3)
                .permute(0, 2, 1, 3)
                .reshape(flat_n, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM)
            )

            s_dc = dc_flat_loci.gather(2, d_slot_t.unsqueeze(-1).expand(h_tot, TOTAL_LOCI, k_hab, 2))
            gam2_dc = (
                s_dc.gather(3, d_hom_t.unsqueeze(-1))
                .squeeze(3)
                .transpose(1, 2)
                .reshape(flat_n, NUM_CHROMOSOMES, LOCI_PER_CHROM)
            )

            s_ln = ln_flat_loci.gather(2, d_slot_t.unsqueeze(-1).expand(h_tot, TOTAL_LOCI, k_hab, 2))
            gam2_lin = (
                s_ln.gather(3, d_hom_t.unsqueeze(-1))
                .squeeze(3)
                .transpose(1, 2)
                .reshape(flat_n, NUM_CHROMOSOMES, LOCI_PER_CHROM)
            )
        else:
            gam2_f, gam2_d, gam2_dc, gam2_lin = meiosis_gametogenesis(
                p2_gf.reshape(flat_n, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM),
                p2_gd.reshape(flat_n, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM),
                p2_dc.reshape(flat_n, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM),
                p2_lin.reshape(flat_n, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM),
                cfg,
                gen_rng,
            )

        sex_gf = torch.stack([gam1_f, gam2_f], dim=1).view(
            h_tot, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM
        )
        sex_gd = torch.stack([gam1_d, gam2_d], dim=1).view(
            h_tot, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM
        )
        sex_dc = torch.stack([gam1_dc, gam2_dc], dim=1).view(h_tot, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM)
        sex_lin = torch.stack([gam1_lin, gam2_lin], dim=1).view(h_tot, k_hab, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM)

        # Mendelian segregation of unlinked modifier locus m_sex
        m1_pick = torch.randint(0, 2, (h_tot, k_hab, 1), generator=gen_rng, device=device)
        m2_pick = torch.randint(0, 2, (h_tot, k_hab, 1), generator=gen_rng, device=device)
        sex_mod = torch.cat([p1_mod.gather(2, m1_pick), p2_mod.gather(2, m2_pick)], dim=2)

        if arm.repro_mode == "modifier":
            p_sex_p1 = torch.sigmoid(p1_mod[:, :, 0] + p1_mod[:, :, 1])  # [H, K_hab]
            do_sex = torch.rand((h_tot, k_hab), generator=gen_rng, device=device) < p_sex_p1
            child_gf = torch.where(do_sex.view(h_tot, k_hab, 1, 1, 1, 1), sex_gf, p1_gf)
            child_gd = torch.where(do_sex.view(h_tot, k_hab, 1, 1, 1, 1), sex_gd, p1_gd)
            child_dc = torch.where(do_sex.view(h_tot, k_hab, 1, 1, 1), sex_dc, p1_dc)
            child_lin = torch.where(do_sex.view(h_tot, k_hab, 1, 1, 1), sex_lin, p1_lin)
            child_mod = torch.where(do_sex.unsqueeze(-1), sex_mod, p1_mod)
            child_mod = child_mod + cfg.modifier_mut_sigma * torch.randn(
                child_mod.shape, generator=gen_rng, device=device
            )
        else:
            child_gf = sex_gf
            child_gd = sex_gd
            child_dc = sex_dc
            child_lin = sex_lin
            child_mod = sex_mod
            mean_p_sex = torch.ones_like(mean_p_sex)

    # Reshape back to [W, P, ...] and apply germline mutations
    mut_gf, mut_gd, mut_dc, mut_lin = mutate_germline(
        child_gf.view(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM),
        child_gd.view(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM),
        child_dc.view(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM),
        child_lin.view(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM),
        cfg=cfg,
        dosage_mode=arm.dosage_mode,
        load_enabled=arm.load_enabled,
        generation_idx=generation_idx,
        rng=gen_rng,
    )

    new_sex_fem = torch.rand((w_count, p_count), generator=gen_rng, device=device) < 0.5
    next_pop = PopulationState(
        g_float=mut_gf,
        g_disc=mut_gd,
        defect_counts=mut_dc,
        lineage_ids=mut_lin,
        modifier_m=child_mod.view(w_count, p_count, 2),
        alive_mask=new_alive,
        sex_is_female=new_sex_fem,
    )

    k_min, meselson, multi_frac = compute_genetic_diagnostics(next_pop, arm.dosage_mode)
    metrics = GenerationMetrics(
        n_alive_end=n_alive_end,
        n_survivors=n_survivors_world,
        ne_genealogical=ne_world,
        mean_arena_net=mean_arena_net,
        mean_p_sex=mean_p_sex,
        k_min_defects=k_min,
        meselson_divergence=meselson,
        multi_lineage_frac=multi_frac,
    )
    return next_pop, metrics
