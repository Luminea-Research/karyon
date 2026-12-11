"""Stage-1a Biological, Population-Genetic, and Functional-Dominance Validation Gates for Project Karyon (V5.1)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import time

import scipy.stats as stats
import torch

ROOT_V5 = Path(__file__).resolve().parents[1]
if str(ROOT_V5) not in sys.path:
    sys.path.insert(0, str(ROOT_V5))

from karyon.config import (
    ARM_REGISTRY,
    CLS_IO_OUT,
    CODE_START,
    DISC_CLS,
    DISC_ON,
    IDX_BASAL,
    IDX_KAPPA,
    KaryonConfig,
    LOCI_PER_CHROM,
    NUM_CHROMOSOMES,
    PROM_START,
)
from karyon.ecology import simulate_lifetime_episode
from karyon.evolution import evaluate_common_garden, step_generation
from karyon.genetics import (
    create_founder_population,
    develop_phenotypes,
    meiosis_gametogenesis,
    mutate_germline,
)


def run_all_gates() -> dict:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: dict = {"device": str(device), "gates": {}}

    # ------------------------------------------------------------------
    # Gate 0: Strict AST isolation from v1..v4
    # ------------------------------------------------------------------
    forbidden = {"v1", "v2", "v3", "v4", "chiasma", "sensorium", "pruefstein"}
    py_files = list((ROOT_V5 / "karyon").rglob("*.py"))
    leaks = []
    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        leaks.append(f"{p.name}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden:
                    leaks.append(f"{p.name}:{node.module}")
    assert not leaks, f"AST isolation violated: {leaks}"
    results["gates"]["G0_ast_isolation"] = {"passed": True, "checked_files": len(py_files)}

    # ------------------------------------------------------------------
    # Gate 1: Mendelian 1:2:1 segregation at a single locus
    # ------------------------------------------------------------------
    cfg_small = KaryonConfig(n_max=64)
    pop = create_founder_population(cfg_small, (1001,), device)
    n_cross = 4000
    p_gf = pop.g_float[0, :1].expand(n_cross, -1, -1, -1, -1).clone()
    p_gd = pop.g_disc[0, :1].expand(n_cross, -1, -1, -1, -1).clone()
    p_dc = pop.defect_counts[0, :1].expand(n_cross, -1, -1, -1).clone()
    p_ln = pop.lineage_ids[0, :1].expand(n_cross, -1, -1, -1).clone()
    # Set Heterozygote (+/0) at Chrom 0, Locus 0: Homolog 0 has kappa=1.0, Homolog 1 has kappa=0.0
    p_gf[:, 0, 0, 0, IDX_KAPPA] = 1.0
    p_gf[:, 1, 0, 0, IDX_KAPPA] = 0.0
    rng = torch.Generator(device=device).manual_seed(4242)
    g1_f, _, _, _ = meiosis_gametogenesis(p_gf, p_gd, p_dc, p_ln, cfg_small, rng)
    g2_f, _, _, _ = meiosis_gametogenesis(p_gf, p_gd, p_dc, p_ln, cfg_small, rng)
    a1 = (g1_f[:, 0, 0, IDX_KAPPA] > 0.5).to(torch.int64)
    a2 = (g2_f[:, 0, 0, IDX_KAPPA] > 0.5).to(torch.int64)
    geno_sum = a1 + a2  # 2 = +/+, 1 = +/0, 0 = 0/0
    counts = [int((geno_sum == k).sum().item()) for k in (2, 1, 0)]
    chi2_stat, p_mendel = stats.chisquare(counts, f_exp=[n_cross * 0.25, n_cross * 0.50, n_cross * 0.25])
    assert p_mendel > 0.05, f"Mendelian 1:2:1 failed: counts={counts}, p={p_mendel}"
    results["gates"]["G1_mendelian_1_2_1"] = {
        "passed": True,
        "counts_pp_p0_00": counts,
        "chi2": round(float(chi2_stat), 4),
        "p_value": round(float(p_mendel), 4),
    }

    # ------------------------------------------------------------------
    # Gate 2: Homozygote Equivalence + Kacser-Burns Emergent Dominance
    # ------------------------------------------------------------------
    m0 = torch.zeros((1, cfg_small.n_max), dtype=torch.float32, device=device)
    b_hill = develop_phenotypes(pop.g_float, pop.g_disc, m0, cfg_small, "2n_hill")
    b_lin = develop_phenotypes(pop.g_float, pop.g_disc, m0, cfg_small, "2n_linear")
    b_hap = develop_phenotypes(pop.g_float, pop.g_disc, m0, cfg_small, "1n_haploid")
    diff_lin = float((b_hill.w_rec - b_lin.w_rec).abs().max().item())
    diff_hap = float((b_hill.w_rec - b_hap.w_rec).abs().max().item())
    assert diff_lin < 1e-6 and diff_hap < 1e-6, f"Homozygote mismatch: lin={diff_lin}, hap={diff_hap}"

    # Measure dominance index h_dom across all active loci on founder 0
    base_gf = pop.g_float[0, 0:1]  # [1, 2, 4, 16, 22]
    base_gd = pop.g_disc[0, 0:1]
    h_vals_hill = []
    h_vals_lin = []
    for c_i in range(NUM_CHROMOSOMES):
        for l_i in range(LOCI_PER_CHROM):
            if int(base_gd[0, 0, c_i, l_i, DISC_ON].item()) == 0:
                continue
            gf_pp = base_gf.clone()
            gf_p0 = base_gf.clone()
            gf_00 = base_gf.clone()
            gf_p0[:, 1, c_i, l_i, IDX_KAPPA] = 0.0
            gf_00[:, :, c_i, l_i, IDX_KAPPA] = 0.0
            batch_gf = torch.cat([gf_pp, gf_p0, gf_00], dim=0)
            batch_gd = base_gd.expand(3, -1, -1, -1, -1)
            m3 = torch.zeros((3,), dtype=torch.float32, device=device)
            br_h = develop_phenotypes(batch_gf, batch_gd, m3, cfg_small, "2n_hill")
            br_l = develop_phenotypes(batch_gf, batch_gd, m3, cfg_small, "2n_linear")

            def _vec(br, idx):
                return torch.cat(
                    [br.w_rec[idx].flatten(), br.w_in[idx].flatten(), br.w_out[idx].flatten(), br.bias[idx].flatten()]
                )

            denom_h = float((_vec(br_h, 0) - _vec(br_h, 2)).norm().item())
            if denom_h > 1e-5:
                num_h = float((_vec(br_h, 1) - _vec(br_h, 2)).norm().item())
                h_vals_hill.append(num_h / denom_h)
            denom_l = float((_vec(br_l, 0) - _vec(br_l, 2)).norm().item())
            if denom_l > 1e-5:
                num_l = float((_vec(br_l, 1) - _vec(br_l, 2)).norm().item())
                h_vals_lin.append(num_l / denom_l)

    mean_h_hill = sum(h_vals_hill) / max(1, len(h_vals_hill))
    mean_h_lin = sum(h_vals_lin) / max(1, len(h_vals_lin))
    frac_dom = sum(1 for v in h_vals_hill if v > 0.60) / max(1, len(h_vals_hill))
    assert mean_h_hill > 0.65, f"Expected emergent dominance > 0.65, got {mean_h_hill}"
    assert abs(mean_h_lin - 0.50) < 0.03, f"Expected linear dominance ~0.50, got {mean_h_lin}"
    results["gates"]["G2_emergent_dominance"] = {
        "passed": True,
        "homozygote_max_diff": max(diff_lin, diff_hap),
        "mean_h_dom_2n_hill": round(mean_h_hill, 4),
        "mean_h_dom_2n_linear": round(mean_h_lin, 4),
        "frac_loci_h_gt_060": round(frac_dom, 4),
    }

    # ------------------------------------------------------------------
    # Gate 3: Hardy-Weinberg Equilibrium at a neutral silent locus over 20 generations
    # ------------------------------------------------------------------
    n_hw = 2000
    hw_gf = pop.g_float[0, :1].expand(n_hw, -1, -1, -1, -1).clone()
    hw_gd = pop.g_disc[0, :1].expand(n_hw, -1, -1, -1, -1).clone()
    hw_dc = torch.zeros((n_hw, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM), dtype=torch.int16, device=device)
    hw_ln = torch.zeros((n_hw, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM), dtype=torch.int32, device=device)
    # Use silent reserve locus (chrom 0, slot 3, on=0) with initial allele frequency p0 = 0.35
    rng_hw = torch.Generator(device=device).manual_seed(777)
    init_alleles = (torch.rand((n_hw, 2), generator=rng_hw, device=device) < 0.35).to(torch.float32)
    hw_gf[:, :, 0, 3, IDX_BASAL] = init_alleles
    for _g in range(20):
        idx_p1 = torch.randint(0, n_hw, (n_hw,), generator=rng_hw, device=device)
        idx_p2 = torch.randint(0, n_hw, (n_hw,), generator=rng_hw, device=device)
        gam1, gd1, _, _ = meiosis_gametogenesis(hw_gf[idx_p1], hw_gd[idx_p1], hw_dc, hw_ln, cfg_small, rng_hw)
        gam2, gd2, _, _ = meiosis_gametogenesis(hw_gf[idx_p2], hw_gd[idx_p2], hw_dc, hw_ln, cfg_small, rng_hw)
        hw_gf = torch.stack([gam1, gam2], dim=1)
        hw_gd = torch.stack([gd1, gd2], dim=1)
    final_a = (hw_gf[:, :, 0, 3, IDX_BASAL] > 0.5).to(torch.int64)
    p_hat = float(final_a.to(torch.float32).mean().item())
    q_hat = 1.0 - p_hat
    g_sum = final_a[:, 0] + final_a[:, 1]
    obs_hw = [int((g_sum == 2).sum().item()), int((g_sum == 1).sum().item()), int((g_sum == 0).sum().item())]
    exp_hw = [n_hw * (p_hat ** 2), n_hw * (2.0 * p_hat * q_hat), n_hw * (q_hat ** 2)]
    # 1 df because p_hat is estimated from the sample
    chi2_hw = sum(((o - e) ** 2) / max(1e-6, e) for o, e in zip(obs_hw, exp_hw))
    p_hw = float(1.0 - stats.chi2.cdf(chi2_hw, df=1))
    assert p_hw > 0.05, f"Hardy-Weinberg failed: obs={obs_hw}, exp={exp_hw}, p={p_hw}"
    results["gates"]["G3_hardy_weinberg"] = {
        "passed": True,
        "p_hat": round(p_hat, 4),
        "obs_AA_Aa_aa": obs_hw,
        "p_value": round(p_hw, 4),
    }

    # ------------------------------------------------------------------
    # Gate 4: Chromosomal Linkage vs Distance & Free Inter-Chromosomal Assortment
    # ------------------------------------------------------------------
    n_ld = 6000
    ld_gf = torch.zeros((n_ld, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM, 22), dtype=torch.float32, device=device)
    ld_gd = pop.g_disc[0, :1].expand(n_ld, -1, -1, -1, -1).clone()
    ld_dc = torch.zeros((n_ld, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM), dtype=torch.int16, device=device)
    ld_ln = torch.zeros((n_ld, 2, NUM_CHROMOSOMES, LOCI_PER_CHROM), dtype=torch.int32, device=device)
    # Coupling phase parent: Homolog 0 = all 1s, Homolog 1 = all 0s
    ld_gf[:, 0, :, :, 0] = 1.0
    ld_gf[:, 1, :, :, 0] = 0.0
    gam_ld, _, _, _ = meiosis_gametogenesis(ld_gf, ld_gd, ld_dc, ld_ln, cfg_small, rng_hw)
    r_adj = float((gam_ld[:, 0, 0, 0] != gam_ld[:, 0, 1, 0]).to(torch.float32).mean().item())
    r_far = float((gam_ld[:, 0, 0, 0] != gam_ld[:, 0, 15, 0]).to(torch.float32).mean().item())
    r_inter = float((gam_ld[:, 0, 0, 0] != gam_ld[:, 1, 0, 0]).to(torch.float32).mean().item())
    assert r_adj < 0.16 and r_far > 2.5 * r_adj and 0.46 <= r_inter <= 0.54, (
        f"Linkage failure: r_adj={r_adj}, r_far={r_far}, r_inter={r_inter}"
    )
    results["gates"]["G4_chromosomal_linkage"] = {
        "passed": True,
        "r_adjacent_d1": round(r_adj, 4),
        "r_distant_d15": round(r_far, 4),
        "r_inter_chromosome": round(r_inter, 4),
    }

    # ------------------------------------------------------------------
    # Gate 5: Parent-Offspring Heritability (h^2 > 0.25)
    # ------------------------------------------------------------------
    cfg_herit = KaryonConfig(n_max=256, sigma_init=0.22)
    pop_h = create_founder_population(cfg_herit, (2025,), device)
    arm_e0 = ARM_REGISTRY["A02"]
    y_parents = evaluate_common_garden_individuals(pop_h, arm_e0, cfg_herit, 9100)  # [256]
    idx1 = torch.arange(0, 128, device=device)
    idx2 = torch.arange(128, 256, device=device)
    mid_parent = 0.5 * (y_parents[idx1] + y_parents[idx2])

    g1f, g1d, g1dc, g1ln = meiosis_gametogenesis(
        pop_h.g_float[0, idx1], pop_h.g_disc[0, idx1], pop_h.defect_counts[0, idx1], pop_h.lineage_ids[0, idx1], cfg_herit, rng_hw
    )
    g2f, g2d, g2dc, g2ln = meiosis_gametogenesis(
        pop_h.g_float[0, idx2], pop_h.g_disc[0, idx2], pop_h.defect_counts[0, idx2], pop_h.lineage_ids[0, idx2], cfg_herit, rng_hw
    )
    child_pop = create_founder_population(KaryonConfig(n_max=128), (2026,), device)
    child_pop.g_float[0] = torch.stack([g1f, g2f], dim=1)
    child_pop.g_disc[0] = torch.stack([g1d, g2d], dim=1)
    y_children = evaluate_common_garden_individuals(child_pop, arm_e0, KaryonConfig(n_max=128), 9100)
    slope_h2, _, r_val, p_herit, _ = stats.linregress(mid_parent.cpu().numpy(), y_children.cpu().numpy())
    assert slope_h2 > 0.25 and p_herit < 1e-4, f"Heritability too low: h2={slope_h2}, p={p_herit}"
    results["gates"]["G5_heritability"] = {
        "passed": True,
        "narrow_sense_h2_slope": round(float(slope_h2), 4),
        "pearson_r": round(float(r_val), 4),
    }

    # ------------------------------------------------------------------
    # Gate 6: Smooth Distribution of Mutational Effects (DFE without cliffs)
    # ------------------------------------------------------------------
    dfe_pop = create_founder_population(KaryonConfig(n_max=256, sigma_init=0.0), (3030,), device)
    y_base = evaluate_common_garden_individuals(dfe_pop, ARM_REGISTRY["A03"], KaryonConfig(n_max=256), 9200)
    mut_gf, mut_gd, mut_dc, mut_ln = mutate_germline(
        dfe_pop.g_float, dfe_pop.g_disc, dfe_pop.defect_counts, dfe_pop.lineage_ids,
        KaryonConfig(n_max=256), "2n_hill", False, 1, rng_hw
    )
    dfe_pop.g_float, dfe_pop.g_disc = mut_gf, mut_gd
    y_mut = evaluate_common_garden_individuals(dfe_pop, ARM_REGISTRY["A03"], KaryonConfig(n_max=256), 9200)
    dy = (y_mut - y_base).abs()
    median_abs_dy = float(dy.median().item())
    q95_abs_dy = float(torch.quantile(dy, 0.95).item())
    assert median_abs_dy < 0.04 and q95_abs_dy < 0.25, f"DFE cliff detected: med={median_abs_dy}, q95={q95_abs_dy}"
    results["gates"]["G6_smooth_dfe"] = {
        "passed": True,
        "median_abs_delta_y": round(median_abs_dy, 5),
        "q95_abs_delta_y": round(q95_abs_dy, 5),
    }

    # ------------------------------------------------------------------
    # Gate 7 (CRITICAL GATE): Low F1 Recombination Load after 25 generations of evolution
    # ------------------------------------------------------------------
    cfg_f1 = KaryonConfig(n_max=128)
    pop_e1 = create_founder_population(cfg_f1, (4040,), device)
    for g_idx in range(25):
        pop_e1, _ = step_generation(pop_e1, ARM_REGISTRY["A04"], g_idx, cfg_f1, 4040)
    alive_indices = torch.nonzero(pop_e1.alive_mask[0], as_tuple=False).squeeze(-1)
    assert alive_indices.numel() >= 64, f"Too few alive parents in Gate 7: {alive_indices.numel()}"
    y_par_e1 = evaluate_common_garden_individuals(pop_e1, ARM_REGISTRY["A04"], cfg_f1, 9300)
    # Cross unrelated live individuals across different habitats
    i_a = alive_indices[:32]
    i_b = alive_indices[-32:]
    mp_e1 = 0.5 * (y_par_e1[i_a] + y_par_e1[i_b])
    g1f, g1d, g1dc, g1ln = meiosis_gametogenesis(
        pop_e1.g_float[0, i_a], pop_e1.g_disc[0, i_a], pop_e1.defect_counts[0, i_a], pop_e1.lineage_ids[0, i_a], cfg_f1, rng_hw
    )
    g2f, g2d, g2dc, g2ln = meiosis_gametogenesis(
        pop_e1.g_float[0, i_b], pop_e1.g_disc[0, i_b], pop_e1.defect_counts[0, i_b], pop_e1.lineage_ids[0, i_b], cfg_f1, rng_hw
    )
    f1_pop = create_founder_population(KaryonConfig(n_max=32), (4041,), device)
    f1_pop.g_float[0] = torch.stack([g1f, g2f], dim=1)
    f1_pop.g_disc[0] = torch.stack([g1d, g2d], dim=1)
    y_f1 = evaluate_common_garden_individuals(f1_pop, ARM_REGISTRY["A04"], KaryonConfig(n_max=32), 9300)
    f1_delta = float((y_f1 - mp_e1).mean().item())
    # V4 suffered -0.0924 even in smooth E0; Gate 7 requires F1 loss < 0.030
    assert f1_delta > -0.030, f"Gate 7 F1 recombination load too negative: {f1_delta}"
    results["gates"]["G7_f1_recombination_load_gate"] = {
        "passed": True,
        "f1_minus_midparent_E1": round(f1_delta, 5),
        "v4_reference_loss": -0.0924,
    }

    # ------------------------------------------------------------------
    # Gate 8 & Gate 9: Bit-Identical Zero-Mutation Apomixis & Chunk-Invariant Determinism
    # ------------------------------------------------------------------
    cfg_zero_mut = KaryonConfig(
        n_max=64,
        mu_prom_per_allele=0.0,
        mu_code_per_allele=0.0,
        mu_null_per_allele=0.0,
        mu_dup_per_allele=0.0,
        mu_del_per_allele=0.0,
        mu_addr_per_allele=0.0,
    )
    pop_apo = create_founder_population(cfg_zero_mut, (5050,), device)
    b_orig = develop_phenotypes(pop_apo.g_float[0, :8], pop_apo.g_disc[0, :8], torch.zeros(8, device=device), cfg_zero_mut)
    # Clonal copy without mutation
    gf_copy, gd_copy, _, _ = mutate_germline(
        pop_apo.g_float[:, :8].clone(), pop_apo.g_disc[:, :8].clone(),
        pop_apo.defect_counts[:, :8], pop_apo.lineage_ids[:, :8], cfg_zero_mut, "2n_hill", False, 0, rng_hw
    )
    b_copy = develop_phenotypes(gf_copy[0], gd_copy[0], torch.zeros(8, device=device), KaryonConfig(dev_chunk_size=3))
    max_det_diff = float((b_orig.w_rec - b_copy.w_rec).abs().max().item())
    assert max_det_diff == 0.0, f"Determinism / Apomixis failed: {max_det_diff}"
    results["gates"]["G8_G9_apomixis_and_determinism"] = {"passed": True, "max_abs_diff": max_det_diff}

    # ------------------------------------------------------------------
    # Gate 10 (AUDIT PRIORITY #1): Beneficial Reversal of Functional Dominance in E2
    # ------------------------------------------------------------------
    # Construct two opposing functional alleles at an IO_OUT shield locus (addr=2):
    # Allele W: activated by m_env > 0 (prom_env = +4.0, basal = -1.2), drives shield +2.5
    # Allele E: activated by m_env < 0 (prom_env = -4.0, basal = -1.2), drives shield -2.5
    g_test_f = pop_apo.g_float[0, 0:3].clone()  # [3, 2, 4, 16, 22]: 0 = W/W, 1 = E/E, 2 = W/E heterozygote
    g_test_d = pop_apo.g_disc[0, 0:3].clone()
    # Zero other IO_OUT addr=2 loci so we measure pure functional allelic dominance at this locus
    is_out2 = (g_test_d[:, :, :, :, DISC_CLS] == CLS_IO_OUT) & (g_test_d[:, :, :, :, 1] == 2)
    g_test_d[:, :, :, :, DISC_ON] = torch.where(is_out2, torch.zeros_like(g_test_d[:, :, :, :, DISC_ON]), g_test_d[:, :, :, :, DISC_ON])

    # Activate Chrom 2, Slot 6 (IO_OUT, addr=2) with opposing cis-regulated functional alleles
    c_t, l_t = 2, 6
    g_test_d[:, :, c_t, l_t, DISC_CLS] = CLS_IO_OUT
    g_test_d[:, :, c_t, l_t, 1] = 2
    g_test_d[:, :, c_t, l_t, DISC_ON] = 1
    g_test_f[:, :, c_t, l_t, PROM_START : PROM_START + 12] = 0.0
    g_test_f[:, :, c_t, l_t, IDX_BASAL] = -1.2
    g_test_f[:, :, c_t, l_t, IDX_KAPPA] = 1.2

    # W/W homozygote (idx 0)
    g_test_f[0, :, c_t, l_t, PROM_START + 11] = +4.0  # 12th promoter weight = m_env
    g_test_f[0, :, c_t, l_t, CODE_START] = +2.5
    # E/E homozygote (idx 1)
    g_test_f[1, :, c_t, l_t, PROM_START + 11] = -4.0
    g_test_f[1, :, c_t, l_t, CODE_START] = -2.5
    # W/E heterozygote (idx 2): Homolog 0 = W, Homolog 1 = E
    g_test_f[2, 0, c_t, l_t, PROM_START + 11] = +4.0
    g_test_f[2, 0, c_t, l_t, CODE_START] = +2.5
    g_test_f[2, 1, c_t, l_t, PROM_START + 11] = -4.0
    g_test_f[2, 1, c_t, l_t, CODE_START] = -2.5

    br_warm = develop_phenotypes(g_test_f, g_test_d, torch.tensor([+1.0, +1.0, +1.0], device=device), cfg_small, "2n_hill")
    br_cold = develop_phenotypes(g_test_f, g_test_d, torch.tensor([-1.0, -1.0, -1.0], device=device), cfg_small, "2n_hill")

    out_ww_warm = float(br_warm.w_out[0, :, 2].mean().item())
    out_ee_warm = float(br_warm.w_out[1, :, 2].mean().item())
    out_we_warm = float(br_warm.w_out[2, :, 2].mean().item())

    out_ww_cold = float(br_cold.w_out[0, :, 2].mean().item())
    out_ee_cold = float(br_cold.w_out[1, :, 2].mean().item())
    out_we_cold = float(br_cold.w_out[2, :, 2].mean().item())

    dom_warm = (out_we_warm - out_ee_warm) / (out_ww_warm - out_ee_warm)
    dom_cold = (out_we_cold - out_ww_cold) / (out_ee_cold - out_ww_cold)
    assert dom_warm > 0.85 and dom_cold > 0.85, (
        f"Beneficial dominance reversal failed: dom_warm={dom_warm}, dom_cold={dom_cold}"
    )
    results["gates"]["G10_functional_dominance_reversal_E2"] = {
        "passed": True,
        "dominance_of_W_in_warm": round(dom_warm, 4),
        "dominance_of_E_in_cold": round(dom_cold, 4),
        "heterozygote_w_out_warm": round(out_we_warm, 4),
        "heterozygote_w_out_cold": round(out_we_cold, 4),
    }

    # ------------------------------------------------------------------
    # Gate 11: All 5 reproductive modes + Load smoke execution
    # ------------------------------------------------------------------
    cfg_smoke = KaryonConfig(n_max=64, cg_episodes=2)
    for arm_key in ("A01", "A04", "A05", "A06", "A07", "A14", "A15", "A16"):
        arm_s = ARM_REGISTRY[arm_key]
        p_s = create_founder_population(cfg_smoke, (8001, 8002), device)
        for g_i in range(3):
            p_s, met = step_generation(p_s, arm_s, g_i, cfg_smoke, 8000)
            assert not torch.isnan(met.mean_arena_net).any(), f"NaN in {arm_key}"
        ycg = evaluate_common_garden(p_s, arm_s, 3, cfg_smoke, 8500)
        assert ycg.shape == (2,) and not torch.isnan(ycg).any()
    results["gates"]["G11_all_repro_modes_smoke"] = {"passed": True}

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return results


def evaluate_common_garden_individuals(pop, arm, cfg: KaryonConfig, seed: int) -> torch.Tensor:
    """Helper returning [P] individual Common-Garden mean net energies for world 0."""
    device = pop.g_float.device
    p_count = pop.alive_mask.shape[1]
    m_env = torch.zeros((1, p_count), dtype=torch.float32, device=device)
    brains = develop_phenotypes(pop.g_float, pop.g_disc, m_env, cfg, dosage_mode=arm.dosage_mode)
    acc = torch.zeros((1, p_count), dtype=torch.float32, device=device)
    for ep in range(4):
        acc = acc + simulate_lifetime_episode(
            brains=brains,
            defect_counts=pop.defect_counts,
            alive_mask=pop.alive_mask,
            env_id=arm.env_id,
            axis1_sign=1,
            axis2_sign=1,
            dosage_mode=arm.dosage_mode,
            load_enabled=arm.load_enabled,
            cfg=cfg,
            episode_seed=seed + ep * 17,
        )
    return (acc / 4.0).squeeze(0)


if __name__ == "__main__":
    summary = run_all_gates()
    print(json.dumps(summary, indent=2))
