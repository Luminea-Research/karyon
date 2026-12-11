"""Vectorized diploid chromosomal genetics, Kacser-Burns/cooperative morphogenesis, and meiosis."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Tuple

import torch
from torch import Tensor

from .config import (
    CLS_IO_IN,
    CLS_IO_OUT,
    CLS_LIG,
    CLS_PHY,
    CLS_REC,
    CLS_TF,
    CODE_END,
    CODE_START,
    DISC_ADDR,
    DISC_CLS,
    DISC_DIM,
    DISC_ON,
    FLOAT_DIM,
    IDX_BASAL,
    IDX_KAPPA,
    KaryonConfig,
    LOCI_PER_CHROM,
    NUM_CHROMOSOMES,
    PROM_END,
    PROM_START,
    TOTAL_LOCI,
    build_ancestral_karyotype_template,
    derive_stream_seed,
)


@dataclass
class PopulationState:
    """Complete vectorized state of W worlds x P organisms."""

    g_float: Tensor          # [W, P, 2, C, L, 22] float32 (for 1n_haploid, homolog dim is still 2 with homolog 1 zeroed/unused)
    g_disc: Tensor           # [W, P, 2, C, L, 3]  int8
    defect_counts: Tensor    # [W, P, 2, C, L]     int16
    lineage_ids: Tensor      # [W, P, 2, C, L]     int32
    modifier_m: Tensor       # [W, P, 2]           float32 (unbounded logit alleles for p_sex = sigmoid(m1 + m2))
    alive_mask: Tensor       # [W, P]              bool (active slot occupancy up to carrying capacity)
    sex_is_female: Tensor    # [W, P]              bool (used in A16 anisogamous arm)


@dataclass
class DevelopedBrains:
    """Batched recurrent neural controllers developed via Phi(Genome, Morphogens)."""

    w_rec: Tensor            # [B, N_neu, N_neu] float32
    w_in: Tensor             # [B, N_in, N_neu]  float32
    w_out: Tensor            # [B, N_neu, N_out] float32
    bias: Tensor             # [B, N_neu]        float32
    alpha: Tensor            # [B, N_neu]        float32
    synapse_count: Tensor    # [B]               float32


def build_base_spatial_morphogens(cfg: KaryonConfig, device: torch.device) -> Tensor:
    """Build deterministic [N_neu, 3] spatial tissue coordinates (xi_1, xi_2, radial_gauss)."""
    n = cfg.n_neurons
    # Factor n into near-square 2D tissue sheet (6 x 8 for N=48)
    rows = 6 if n == 48 else int(round(n ** 0.5))
    cols = (n + rows - 1) // rows
    ys = torch.linspace(-1.0, 1.0, rows, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, cols, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([grid_x.reshape(-1)[:n], grid_y.reshape(-1)[:n]], dim=-1)
    radial = torch.exp(-2.0 * (coords[:, 0] ** 2 + coords[:, 1] ** 2)).unsqueeze(-1)
    return torch.cat([coords, radial], dim=-1)  # [N_neu, 3]


def create_founder_population(
    cfg: KaryonConfig,
    world_seeds: Tuple[int, ...],
    device: torch.device,
) -> PopulationState:
    """Initialize W worlds x n_max homozygous founders derived from each world's common ancestor.

    Because every founder individual p starts homozygous (Homolog 0 == Homolog 1),
    2n_hill, 2n_linear, and 1n_haploid produce bit-identical neural weight matrices at G=0.
    """
    w_count = len(world_seeds)
    p_count = cfg.n_max
    template = build_ancestral_karyotype_template()

    disc_template = torch.tensor(template, dtype=torch.int8, device=device).view(
        1, 1, 1, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM
    )
    g_disc = disc_template.expand(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM).clone()

    g_float = torch.zeros(
        (w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM),
        dtype=torch.float32,
        device=device,
    )

    for w_idx, w_seed in enumerate(world_seeds):
        rng = torch.Generator(device=device)
        rng.manual_seed(derive_stream_seed(w_seed, 101))

        # Common ancestral haplotype for world w: [C, L, 22]
        anc = torch.zeros((NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM), dtype=torch.float32, device=device)
        anc[:, :, PROM_START:PROM_END] = 0.55 * torch.randn(
            (NUM_CHROMOSOMES, LOCI_PER_CHROM, PROM_END - PROM_START), generator=rng, device=device
        )
        anc[:, :, IDX_BASAL] = cfg.founder_basal + 0.15 * torch.randn(
            (NUM_CHROMOSOMES, LOCI_PER_CHROM), generator=rng, device=device
        )
        anc[:, :, IDX_KAPPA] = cfg.founder_kappa + 0.10 * torch.randn(
            (NUM_CHROMOSOMES, LOCI_PER_CHROM), generator=rng, device=device
        )
        anc[:, :, IDX_KAPPA].clamp_(min=0.55)
        anc[:, :, CODE_START:CODE_END] = 0.65 * torch.randn(
            (NUM_CHROMOSOMES, LOCI_PER_CHROM, cfg.d_code), generator=rng, device=device
        )

        # Standing founder variation across individuals p (identical on both homologs -> homozygous founders)
        delta = cfg.sigma_init * torch.randn(
            (p_count, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM), generator=rng, device=device
        )
        indiv = anc.unsqueeze(0) + delta
        indiv[:, :, :, IDX_KAPPA].clamp_(min=0.20)
        g_float[w_idx, :, 0] = indiv
        g_float[w_idx, :, 1] = indiv

    defect_counts = torch.zeros(
        (w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM), dtype=torch.int16, device=device
    )
    # Assign distinct founder lineage IDs (0..p_count-1) so P1 provenance tracks multi-ancestor assembly
    founder_ids = torch.arange(1, p_count + 1, dtype=torch.int32, device=device).view(1, p_count, 1, 1, 1)
    lineage_ids = founder_ids.expand(w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM).clone()

    modifier_m = torch.zeros((w_count, p_count, 2), dtype=torch.float32, device=device)
    alive_mask = torch.ones((w_count, p_count), dtype=torch.bool, device=device)

    sex_rng = torch.Generator(device=device)
    sex_rng.manual_seed(derive_stream_seed(world_seeds[0] if world_seeds else 1, 102))
    sex_is_female = torch.rand((w_count, p_count), generator=sex_rng, device=device) < 0.5

    return PopulationState(
        g_float=g_float,
        g_disc=g_disc,
        defect_counts=defect_counts,
        lineage_ids=lineage_ids,
        modifier_m=modifier_m,
        alive_mask=alive_mask,
        sex_is_female=sex_is_female,
    )


def _develop_chunk(
    gf: Tensor,           # [B, 2, G, 22]
    gd: Tensor,           # [B, 2, G, 3]
    spatial_m: Tensor,    # [N_neu, 3]
    m_env: Tensor,        # [B]
    n_neu: int,
    n_tf: int,
    n_morphogens: int,
    n_inputs: int,
    n_outputs: int,
    d_code: int,
    t_dev: int,
    lambda_dev: float,
    hill_h: float,
    hill_kd: float,
    g_w: float,
    tau_w: float,
    dosage_code: int,     # 0 = 2n_hill, 1 = 2n_linear, 2 = 1n_haploid
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Develop a sub-batch of B organisms deterministically (primitive args only for TorchDynamo)."""
    bsz = gf.shape[0]
    device = gf.device

    prom = gf[:, :, :, PROM_START:PROM_END]              # [B, 2, 64, 12]
    basal = gf[:, :, :, IDX_BASAL]                       # [B, 2, 64]
    kappa = gf[:, :, :, IDX_KAPPA].clamp(min=0.0)        # [B, 2, 64]
    code = gf[:, :, :, CODE_START:CODE_END]              # [B, 2, 64, 8]

    cls_all = gd[:, :, :, DISC_CLS].to(torch.int64)      # [B, 2, 64]
    addr_all = gd[:, :, :, DISC_ADDR].to(torch.int64)    # [B, 2, 64]
    on_f = (gd[:, :, :, DISC_ON] > 0).to(torch.float32)  # [B, 2, 64]
    if dosage_code == 2:
        on_f = on_f.clone()
        on_f[:, 1, :] = 0.0

    # Morphogen tensor per neuron: [B, N_neu, 4]
    spatial_exp = spatial_m.unsqueeze(0).expand(bsz, n_neu, 3)
    env_exp = m_env.view(bsz, 1, 1).expand(bsz, n_neu, 1)
    morph = torch.cat([spatial_exp, env_exp], dim=-1)    # [B, N_neu, 4]

    z = torch.zeros((bsz, n_neu, n_tf), dtype=torch.float32, device=device)
    kd_h = float(hill_kd ** hill_h)

    # Flatten homolog x locus -> 128 alleles for single fast bmm: [B, 128, 12] @ [B, 12, N_neu]
    prom_flat = prom.reshape(bsz, 2 * TOTAL_LOCI, n_tf + n_morphogens)

    x_act = torch.empty((bsz, n_neu, TOTAL_LOCI), dtype=torch.float32, device=device)
    c_bar = torch.empty((bsz, n_neu, TOTAL_LOCI, d_code), dtype=torch.float32, device=device)
    d1 = torch.empty((bsz, n_neu, TOTAL_LOCI), dtype=torch.float32, device=device)
    d2 = torch.empty((bsz, n_neu, TOTAL_LOCI), dtype=torch.float32, device=device)

    for tau in range(t_dev + 1):
        zm = torch.cat([z, morph], dim=-1)  # [B, N_neu, 12]
        drive = torch.bmm(prom_flat, zm.transpose(1, 2)).view(bsz, 2, TOTAL_LOCI, n_neu)
        e = on_f.unsqueeze(-1) * torch.sigmoid(basal.unsqueeze(-1) + drive)  # [B, 2, 64, N_neu]
        d = (kappa.unsqueeze(-1) * e).permute(0, 3, 1, 2)  # [B, N_neu, 2, 64]
        d1 = d[:, :, 0, :]
        d2 = d[:, :, 1, :]

        if dosage_code == 0:
            d_sum_h = (d1 + d2).pow(hill_h)
            x_act = d_sum_h / (kd_h + d_sum_h)
            w1 = d1.square().unsqueeze(-1)
            w2 = d2.square().unsqueeze(-1)
            w_tot = w1 + w2
            a1 = torch.where(w_tot > 1e-12, w1 / w_tot.clamp(min=1e-12), torch.full_like(w1, 0.5))
            c_bar = a1 * code[:, 0].unsqueeze(1) + (1.0 - a1) * code[:, 1].unsqueeze(1)
        elif dosage_code == 1:
            u1_h = (2.0 * d1).pow(hill_h)
            u2_h = (2.0 * d2).pow(hill_h)
            x_act = 0.5 * (u1_h / (kd_h + u1_h)) + 0.5 * (u2_h / (kd_h + u2_h))
            w1 = d1.unsqueeze(-1)
            w2 = d2.unsqueeze(-1)
            w_tot = w1 + w2
            a1 = torch.where(w_tot > 1e-12, w1 / w_tot.clamp(min=1e-12), torch.full_like(w1, 0.5))
            c_bar = a1 * code[:, 0].unsqueeze(1) + (1.0 - a1) * code[:, 1].unsqueeze(1)
        else:
            u1_h = (2.0 * d1).pow(hill_h)
            x_act = u1_h / (kd_h + u1_h)
            c_bar = code[:, 0].unsqueeze(1).expand(bsz, n_neu, TOTAL_LOCI, d_code)

        if tau < t_dev:
            mean_d1 = d1.mean(dim=1)  # [B, 64]
            mean_d2 = d2.mean(dim=1)
            use_h2 = ((on_f[:, 0] == 0.0) & (on_f[:, 1] > 0.0)) | (
                (on_f[:, 0] > 0.0)
                & (on_f[:, 1] > 0.0)
                & ((cls_all[:, 0] != cls_all[:, 1]) | (addr_all[:, 0] != addr_all[:, 1]))
                & (mean_d2 > mean_d1)
            )
            eff_cls = torch.where(use_h2, cls_all[:, 1], cls_all[:, 0])
            eff_addr = torch.where(use_h2, addr_all[:, 1], addr_all[:, 0]).clamp(0, n_tf - 1)

            tf_mask = (eff_cls == CLS_TF).unsqueeze(1).to(torch.float32)  # [B, 1, 64]
            tf_contrib = x_act * c_bar[:, :, :, 0] * tf_mask              # [B, N_neu, 64]
            tf_accum = torch.zeros((bsz, n_neu, n_tf), dtype=torch.float32, device=device)
            tf_accum.scatter_add_(2, eff_addr.unsqueeze(1).expand(bsz, n_neu, TOTAL_LOCI), tf_contrib)
            z = (1.0 - lambda_dev) * z + lambda_dev * torch.tanh(tf_accum)

    # Final readout at tau == T_dev
    mean_d1 = d1.mean(dim=1)
    mean_d2 = d2.mean(dim=1)
    use_h2 = ((on_f[:, 0] == 0.0) & (on_f[:, 1] > 0.0)) | (
        (on_f[:, 0] > 0.0)
        & (on_f[:, 1] > 0.0)
        & ((cls_all[:, 0] != cls_all[:, 1]) | (addr_all[:, 0] != addr_all[:, 1]))
        & (mean_d2 > mean_d1)
    )
    eff_cls = torch.where(use_h2, cls_all[:, 1], cls_all[:, 0])    # [B, 64]
    eff_addr = torch.where(use_h2, addr_all[:, 1], addr_all[:, 0])  # [B, 64]

    # 1. Receptor-Ligand recurrent connectivity W: [B, N_neu, N_neu]
    lig_mask = (eff_cls == CLS_LIG).view(bsz, 1, TOTAL_LOCI, 1).to(torch.float32)
    rec_mask = (eff_cls == CLS_REC).view(bsz, 1, TOTAL_LOCI, 1).to(torch.float32)
    xc = x_act.unsqueeze(-1) * c_bar  # [B, N_neu, 64, 8]
    lig_prof = (xc * lig_mask).sum(dim=2)  # [B, N_neu, 8]
    rec_prof = (xc * rec_mask).sum(dim=2)  # [B, N_neu, 8]
    w_tilde = g_w * torch.bmm(lig_prof, rec_prof.transpose(1, 2))  # [B, N_neu, N_neu], rank <= 8
    w_rec = torch.sign(w_tilde) * torch.clamp(w_tilde.abs() - tau_w, min=0.0)
    synapse_count = (w_rec != 0.0).to(torch.float32).sum(dim=(1, 2))

    # 2. Sensory input coupling W_in: [B, N_in, N_neu]
    scalar_effect = x_act * c_bar[:, :, :, 0]  # [B, N_neu, 64]
    in_mask = (eff_cls == CLS_IO_IN).unsqueeze(1).to(torch.float32)
    in_idx = eff_addr.clamp(0, n_inputs - 1).unsqueeze(1).expand(bsz, n_neu, TOTAL_LOCI)
    w_in_t = torch.zeros((bsz, n_neu, n_inputs), dtype=torch.float32, device=device)
    w_in_t.scatter_add_(2, in_idx, scalar_effect * in_mask)
    w_in = w_in_t.transpose(1, 2).contiguous()

    # 3. Motor output coupling W_out: [B, N_neu, N_out]
    out_mask = (eff_cls == CLS_IO_OUT).unsqueeze(1).to(torch.float32)
    out_idx = eff_addr.clamp(0, n_outputs - 1).unsqueeze(1).expand(bsz, n_neu, TOTAL_LOCI)
    w_out = torch.zeros((bsz, n_neu, n_outputs), dtype=torch.float32, device=device)
    w_out.scatter_add_(2, out_idx, scalar_effect * out_mask)

    # 4. Neuron physiology: bias (addr 0) and leak time-constant alpha (addr 1)
    phy_mask = (eff_cls == CLS_PHY).unsqueeze(1).to(torch.float32)
    phy_idx = eff_addr.clamp(0, 1).unsqueeze(1).expand(bsz, n_neu, TOTAL_LOCI)
    phy_acc = torch.zeros((bsz, n_neu, 2), dtype=torch.float32, device=device)
    phy_acc.scatter_add_(2, phy_idx, scalar_effect * phy_mask)
    bias = phy_acc[:, :, 0]
    alpha = torch.sigmoid(1.0 + phy_acc[:, :, 1])

    return w_rec, w_in, w_out, bias, alpha, synapse_count


_USE_COMPILE = (os.name != "nt") and (os.environ.get("KARYON_DISABLE_COMPILE", "0") != "1")
if _USE_COMPILE:
    import torch._dynamo

    torch._dynamo.config.suppress_errors = True
_FAST_DEVELOP_CHUNK = torch.compile(_develop_chunk) if _USE_COMPILE else _develop_chunk
_DOSAGE_MAP = {"2n_hill": 0, "2n_linear": 1, "1n_haploid": 2}


def develop_phenotypes(
    g_float: Tensor,      # [..., 2, C, L, 22]
    g_disc: Tensor,       # [..., 2, C, L, 3]
    m_env: Tensor,        # [...] broadcastable to leading dims
    cfg: KaryonConfig,
    dosage_mode: str = "2n_hill",
) -> DevelopedBrains:
    """Deterministically develop arbitrary batch of genomes into neural controllers in L2-friendly chunks."""
    if dosage_mode not in _DOSAGE_MAP:
        raise ValueError(f"Unknown dosage_mode: {dosage_mode}")
    d_code_int = _DOSAGE_MAP[dosage_mode]

    lead_shape = g_float.shape[:-4]
    total_b = 1
    for s in lead_shape:
        total_b *= s

    gf_flat = g_float.reshape(total_b, 2, TOTAL_LOCI, FLOAT_DIM)
    gd_flat = g_disc.reshape(total_b, 2, TOTAL_LOCI, DISC_DIM)
    m_env_flat = m_env.expand(lead_shape).reshape(total_b).to(torch.float32)
    spatial_m = build_base_spatial_morphogens(cfg, g_float.device)

    if total_b <= cfg.dev_chunk_size:
        wr, wi, wo, bi, al, sy = _FAST_DEVELOP_CHUNK(
            gf_flat,
            gd_flat,
            spatial_m,
            m_env_flat,
            int(cfg.n_neurons),
            int(cfg.n_tf),
            int(cfg.n_morphogens),
            int(cfg.n_inputs),
            int(cfg.n_outputs),
            int(cfg.d_code),
            int(cfg.t_dev),
            float(cfg.lambda_dev),
            float(cfg.hill_h),
            float(cfg.hill_kd),
            float(cfg.g_w),
            float(cfg.tau_w),
            d_code_int,
        )
        return DevelopedBrains(w_rec=wr, w_in=wi, w_out=wo, bias=bi, alpha=al, synapse_count=sy)

    w_rec_list, w_in_list, w_out_list, bias_list, alpha_list, syn_list = [], [], [], [], [], []
    for start in range(0, total_b, cfg.dev_chunk_size):
        end = min(total_b, start + cfg.dev_chunk_size)
        wr, wi, wo, bi, al, sy = _FAST_DEVELOP_CHUNK(
            gf_flat[start:end],
            gd_flat[start:end],
            spatial_m,
            m_env_flat[start:end],
            int(cfg.n_neurons),
            int(cfg.n_tf),
            int(cfg.n_morphogens),
            int(cfg.n_inputs),
            int(cfg.n_outputs),
            int(cfg.d_code),
            int(cfg.t_dev),
            float(cfg.lambda_dev),
            float(cfg.hill_h),
            float(cfg.hill_kd),
            float(cfg.g_w),
            float(cfg.tau_w),
            d_code_int,
        )
        w_rec_list.append(wr)
        w_in_list.append(wi)
        w_out_list.append(wo)
        bias_list.append(bi)
        alpha_list.append(al)
        syn_list.append(sy)

    return DevelopedBrains(
        w_rec=torch.cat(w_rec_list, dim=0),
        w_in=torch.cat(w_in_list, dim=0),
        w_out=torch.cat(w_out_list, dim=0),
        bias=torch.cat(bias_list, dim=0),
        alpha=torch.cat(alpha_list, dim=0),
        synapse_count=torch.cat(syn_list, dim=0),
    )


def meiosis_gametogenesis(
    parent_float: Tensor,     # [B, 2, C, L, 22]
    parent_disc: Tensor,      # [B, 2, C, L, 3]
    parent_defects: Tensor,   # [B, 2, C, L]
    parent_lineage: Tensor,   # [B, 2, C, L]
    cfg: KaryonConfig,
    rng: torch.Generator,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate haploid gametes via obligate + Poisson chiasmata and independent chromosome assortment."""
    bsz = parent_float.shape[0]
    device = parent_float.device
    n_gaps = LOCI_PER_CHROM - 1  # 15 inter-locus gaps

    # Number of crossovers per chromosome: n_c = min(15, 1 + Poisson(lambda_cx))
    lam = torch.full((bsz, NUM_CHROMOSOMES), float(cfg.lambda_cx), dtype=torch.float32, device=device)
    n_cx = (1 + torch.poisson(lam, generator=rng).to(torch.int64)).clamp(max=n_gaps)

    # Sample n_cx distinct breakpoint gaps without replacement via random permutation rank < n_cx
    gap_scores = torch.rand((bsz, NUM_CHROMOSOMES, n_gaps), generator=rng, device=device)
    gap_ranks = gap_scores.argsort(dim=-1).argsort(dim=-1)
    breaks = (gap_ranks < n_cx.unsqueeze(-1)).to(torch.int64)  # [B, C, 15]

    # Build locus homolog choice mask [B, C, 16] in {0, 1}
    zero_pad = torch.zeros((bsz, NUM_CHROMOSOMES, 1), dtype=torch.int64, device=device)
    switches = torch.cat([zero_pad, breaks], dim=-1).cumsum(dim=-1) % 2
    start_hom = torch.randint(0, 2, (bsz, NUM_CHROMOSOMES, 1), generator=rng, device=device, dtype=torch.int64)
    hom_choice = (start_hom ^ switches).unsqueeze(1)  # [B, 1, C, L]

    gam_float = torch.gather(
        parent_float, 1, hom_choice.unsqueeze(-1).expand(bsz, 1, NUM_CHROMOSOMES, LOCI_PER_CHROM, FLOAT_DIM)
    ).squeeze(1)
    gam_disc = torch.gather(
        parent_disc, 1, hom_choice.unsqueeze(-1).expand(bsz, 1, NUM_CHROMOSOMES, LOCI_PER_CHROM, DISC_DIM)
    ).squeeze(1)
    gam_defects = torch.gather(parent_defects, 1, hom_choice).squeeze(1)
    gam_lineage = torch.gather(parent_lineage, 1, hom_choice).squeeze(1)

    return gam_float, gam_disc, gam_defects, gam_lineage


def mutate_germline(
    g_float: Tensor,          # [W, P, 2, C, L, 22] modified out-of-place & returned
    g_disc: Tensor,           # [W, P, 2, C, L, 3]
    defect_counts: Tensor,    # [W, P, 2, C, L]
    lineage_ids: Tensor,      # [W, P, 2, C, L]
    cfg: KaryonConfig,
    dosage_mode: str,
    load_enabled: bool,
    generation_idx: int,
    rng: torch.Generator,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Apply vectorized germline mutations identically per allele copy (or per zygote if configured)."""
    gf = g_float.clone()
    gd = g_disc.clone()
    dc = defect_counts.clone()
    lin = lineage_ids.clone()

    device = gf.device
    w_count, p_count = gf.shape[0], gf.shape[1]
    rate_mult = 2.0 if (dosage_mode == "1n_haploid" and cfg.u1n_equal_zygote) else 1.0
    allele_shape = (w_count, p_count, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM)

    # 1. Continuous promoter + basal mutations
    p_prom = min(1.0, cfg.mu_prom_per_allele * rate_mult)
    if p_prom > 0.0:
        prom_hit = torch.rand(allele_shape, generator=rng, device=device) < p_prom
        if prom_hit.any():
            noise = cfg.sigma_mut * torch.randn(
                (*allele_shape, PROM_END - PROM_START + 1), generator=rng, device=device
            )
            gf[:, :, :, :, :, PROM_START : IDX_BASAL + 1] += noise * prom_hit.unsqueeze(-1).to(torch.float32)

    # 2. Continuous coding + kappa mutations (kappa clamped >= 0)
    p_code = min(1.0, cfg.mu_code_per_allele * rate_mult)
    if p_code > 0.0:
        code_hit = torch.rand(allele_shape, generator=rng, device=device) < p_code
        if code_hit.any():
            noise = cfg.sigma_mut * torch.randn(
                (*allele_shape, 1 + cfg.d_code), generator=rng, device=device
            )
            gf[:, :, :, :, :, IDX_KAPPA:CODE_END] += noise * code_hit.unsqueeze(-1).to(torch.float32)
            gf[:, :, :, :, :, IDX_KAPPA].clamp_(min=0.0)
            # Tag newly mutated functional coding alleles with a fresh generation-derived lineage stamp
            mut_tag = int((generation_idx + 1) * 1_000_000)
            indiv_tag = torch.arange(p_count, dtype=torch.int32, device=device).view(1, p_count, 1, 1, 1)
            lin = torch.where(code_hit, mut_tag + indiv_tag, lin)

    # 3. Loss-of-function null mutations (kappa -> 0)
    p_null = min(1.0, cfg.mu_null_per_allele * rate_mult)
    if p_null > 0.0:
        null_hit = torch.rand(allele_shape, generator=rng, device=device) < p_null
        gf[:, :, :, :, :, IDX_KAPPA] = torch.where(
            null_hit, torch.zeros((), dtype=torch.float32, device=device), gf[:, :, :, :, :, IDX_KAPPA]
        )

    # 4. Gene silencing deletions (on -> 0)
    p_del = min(1.0, cfg.mu_del_per_allele * rate_mult)
    if p_del > 0.0:
        del_hit = torch.rand(allele_shape, generator=rng, device=device) < p_del
        gd[:, :, :, :, :, DISC_ON] = torch.where(
            del_hit, torch.zeros((), dtype=torch.int8, device=device), gd[:, :, :, :, :, DISC_ON]
        )

    # 5. Rare regulatory address switches (addr -> new valid channel for that gene's cls)
    p_addr = min(1.0, cfg.mu_addr_per_allele * rate_mult)
    if p_addr > 0.0:
        addr_hit = torch.rand(allele_shape, generator=rng, device=device) < p_addr
        if addr_hit.any():
            raw_rand = torch.randint(0, 840, allele_shape, generator=rng, device=device, dtype=torch.int64)
            cur_cls = gd[:, :, :, :, :, DISC_CLS].to(torch.int64)
            max_addr = torch.full_like(cur_cls, 10)
            max_addr = torch.where(cur_cls == CLS_TF, 8, max_addr)
            max_addr = torch.where(cur_cls == CLS_IO_IN, cfg.n_inputs, max_addr)
            max_addr = torch.where(cur_cls == CLS_IO_OUT, cfg.n_outputs, max_addr)
            max_addr = torch.where(cur_cls == CLS_PHY, 2, max_addr)
            new_addr = (raw_rand % max_addr).to(torch.int8)
            gd[:, :, :, :, :, DISC_ADDR] = torch.where(addr_hit, new_addr, gd[:, :, :, :, :, DISC_ADDR])

    # 6. Tandem duplication into adjacent silent slot (l+1 or l-1 on same chromosome & homolog)
    p_dup = min(1.0, cfg.mu_dup_per_allele * rate_mult)
    if p_dup > 0.0:
        is_active = gd[:, :, :, :, :, DISC_ON] > 0
        dup_trig = (torch.rand(allele_shape, generator=rng, device=device) < p_dup) & is_active
        if dup_trig.any():
            # Forward neighbor copy: source l -> target l+1 if target l+1 is currently silent (on == 0)
            target_silent_fwd = gd[:, :, :, :, 1:, DISC_ON] == 0
            do_fwd = dup_trig[:, :, :, :, :-1] & target_silent_fwd
            if do_fwd.any():
                gf[:, :, :, :, 1:, :] = torch.where(
                    do_fwd.unsqueeze(-1), gf[:, :, :, :, :-1, :], gf[:, :, :, :, 1:, :]
                )
                gd[:, :, :, :, 1:, :] = torch.where(
                    do_fwd.unsqueeze(-1), gd[:, :, :, :, :-1, :], gd[:, :, :, :, 1:, :]
                )
                lin[:, :, :, :, 1:] = torch.where(do_fwd, lin[:, :, :, :, :-1], lin[:, :, :, :, 1:])

            # Backward neighbor copy: source l -> target l-1 if still silent
            target_silent_bwd = gd[:, :, :, :, :-1, DISC_ON] == 0
            do_bwd = dup_trig[:, :, :, :, 1:] & target_silent_bwd
            if do_bwd.any():
                gf[:, :, :, :, :-1, :] = torch.where(
                    do_bwd.unsqueeze(-1), gf[:, :, :, :, 1:, :], gf[:, :, :, :, :-1, :]
                )
                gd[:, :, :, :, :-1, :] = torch.where(
                    do_bwd.unsqueeze(-1), gd[:, :, :, :, 1:, :], gd[:, :, :, :, :-1, :]
                )
                lin[:, :, :, :, :-1] = torch.where(do_bwd, lin[:, :, :, :, 1:], lin[:, :, :, :, :-1])

    # 7. Non-reverting metabolic load increments (E1-Load, Pillar P3)
    if load_enabled and cfg.mu_defect_per_allele > 0.0:
        lam_d = torch.full(allele_shape, float(cfg.mu_defect_per_allele * rate_mult), dtype=torch.float32, device=device)
        new_def = torch.poisson(lam_d, generator=rng).to(torch.int16)
        if dosage_mode == "1n_haploid":
            new_def[:, :, 1, :, :] = 0
        dc = dc + new_def

    if dosage_mode == "1n_haploid":
        gf[:, :, 1, :, :, :] = 0.0
        gd[:, :, 1, :, :, DISC_ON] = 0
        dc[:, :, 1, :, :] = 0

    return gf, gd, dc, lin
