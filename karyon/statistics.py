"""Preregistered statistical inference, Intersection-Union gatekeepers, Truth-Table evaluator, and power simulator."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.stats as stats


def paired_wilcoxon(
    x: Sequence[float],
    y: Sequence[float],
    alternative: str = "two-sided",
    n_boot: int = 5000,
    boot_seed: int = 20261211,
) -> dict:
    """Compute paired Wilcoxon signed-rank test, Cohen's dz, win/tie/loss counts, and 95% bootstrap CI."""
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    assert arr_x.shape == arr_y.shape and arr_x.ndim == 1
    diff = arr_x - arr_y
    k = int(diff.size)

    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = k - wins - losses

    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if k > 1 else 0.0
    dz = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0

    if wins + losses == 0:
        stat_val = 0.0
        p_val = 1.0
    else:
        res = stats.wilcoxon(diff, zero_method="wilcox", alternative=alternative, method="auto")
        stat_val = float(res.statistic)
        p_val = float(res.pvalue)

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "k": k,
        "mean_x": round(float(np.mean(arr_x)), 6),
        "sd_x": round(float(np.std(arr_x, ddof=1)), 6),
        "mean_y": round(float(np.mean(arr_y)), 6),
        "sd_y": round(float(np.std(arr_y, ddof=1)), 6),
        "mean_diff": round(mean_d, 6),
        "sd_diff": round(sd_d, 6),
        "cohen_dz": round(dz, 4),
        "ci95_low": round(float(ci_low), 6),
        "ci95_high": round(float(ci_high), 6),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "wilcoxon_stat": round(stat_val, 4),
        "alternative": alternative,
        "p_raw": p_val,
    }


def tost_equivalence(x: Sequence[float], y: Sequence[float], delta_eq: float) -> dict:
    """Paired Wilcoxon Two One-Sided Tests (TOST) for equivalence within [-delta_eq, +delta_eq]."""
    arr_d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    # Test 1: H0: diff <= -delta_eq vs H1: diff > -delta_eq
    upper_shift = arr_d + abs(delta_eq)
    p_lower = float(stats.wilcoxon(upper_shift, alternative="greater", method="auto").pvalue) if np.any(np.abs(upper_shift) > 1e-12) else 1.0
    # Test 2: H0: diff >= +delta_eq vs H1: diff < +delta_eq
    lower_shift = arr_d - abs(delta_eq)
    p_upper = float(stats.wilcoxon(lower_shift, alternative="less", method="auto").pvalue) if np.any(np.abs(lower_shift) > 1e-12) else 1.0
    p_tost = max(p_lower, p_upper)
    return {
        "delta_eq": round(float(abs(delta_eq)), 6),
        "mean_diff": round(float(np.mean(arr_d)), 6),
        "p_above_neg_bound": p_lower,
        "p_below_pos_bound": p_upper,
        "p_tost": p_tost,
        "equivalent_alpha_005": bool(p_tost < 0.05),
    }


def holm_bonferroni(p_map: Dict[str, float], alpha: float) -> Dict[str, dict]:
    """Step-down Holm-Bonferroni multiplicity correction preserving strict monotonicity."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: List[Tuple[str, float, float, bool]] = []
    running_max = 0.0
    still_rejecting = True
    for i, (name, p_raw) in enumerate(items):
        mult = m - i
        p_adj = min(1.0, max(running_max, p_raw * mult))
        running_max = p_adj
        if still_rejecting and (p_raw <= (alpha / float(mult))):
            rej = True
        else:
            still_rejecting = False
            rej = False
        adjusted.append((name, p_raw, p_adj, rej))

    return {
        name: {
            "p_raw": p_raw,
            "p_holm": p_adj,
            "alpha_family": alpha,
            "significant": rej,
        }
        for name, p_raw, p_adj, rej in adjusted
    }


def evaluate_preregistered_truth_table(
    arm_y_late: Dict[str, Sequence[float]],
    arm_y_gen0: Dict[str, Sequence[float]],
    arm_alive_end: Dict[str, Sequence[float]],
    arm_p_sex_late: Dict[str, Sequence[float]],
    delta_eq_e0: float,
) -> dict:
    """Execute the complete locked V5.1 statistical hierarchy and 5-row Truth Table."""
    a01 = np.asarray(arm_y_late["A01"], dtype=np.float64)
    a02 = np.asarray(arm_y_late["A02"], dtype=np.float64)
    a03 = np.asarray(arm_y_late["A03"], dtype=np.float64)
    a04 = np.asarray(arm_y_late["A04"], dtype=np.float64)
    a08 = np.asarray(arm_y_late["A08"], dtype=np.float64)
    a09 = np.asarray(arm_y_late["A09"], dtype=np.float64)
    a13 = np.asarray(arm_y_late["A13"], dtype=np.float64)
    a14 = np.asarray(arm_y_late["A14"], dtype=np.float64)

    # 1. Primary Confirmation Family (alpha_+ = 0.025 across {P1, P2, P3} via Berger 1982 IUT)
    c_p1_main = paired_wilcoxon(a04, a03, alternative="greater")
    c_p1_did = paired_wilcoxon(a04 - a03, a02 - a01, alternative="greater")
    p_iut_p1 = max(c_p1_main["p_raw"], c_p1_did["p_raw"])

    c_p2_main = paired_wilcoxon(a09, a08, alternative="greater")
    c_p2_did = paired_wilcoxon(a09 - a08, a02 - a01, alternative="greater")
    p_iut_p2 = max(c_p2_main["p_raw"], c_p2_did["p_raw"])

    c_p3_main = paired_wilcoxon(a14, a13, alternative="greater")
    c_p3_floor14 = paired_wilcoxon(a14, np.asarray(arm_y_gen0["A14"], dtype=np.float64), alternative="greater")
    c_p3_floor13 = paired_wilcoxon(a13, np.asarray(arm_y_gen0["A13"], dtype=np.float64), alternative="greater")
    p_no_floor = min(c_p3_floor14["p_raw"], c_p3_floor13["p_raw"])
    p_iut_p3 = max(c_p3_main["p_raw"], p_no_floor)

    holm_confirm = holm_bonferroni({"P1_combinatorial": p_iut_p1, "P2_cyclic_memory": p_iut_p2, "P3_load_purging": p_iut_p3}, alpha=0.025)

    # 2. Primary Harm / Recombination-Cost Family (alpha_- = 0.025 across {D0, D1, D2, D3})
    c_d0 = paired_wilcoxon(a02, a01, alternative="less")
    c_d1 = paired_wilcoxon(a04, a03, alternative="less")
    c_d2 = paired_wilcoxon(a09, a08, alternative="less")
    c_d3 = paired_wilcoxon(a14, a13, alternative="less")
    holm_harm = holm_bonferroni(
        {"D0_E0_harm": c_d0["p_raw"], "D1_E1_harm": c_d1["p_raw"], "D2_E2_harm": c_d2["p_raw"], "D3_Load_harm": c_d3["p_raw"]},
        alpha=0.025,
    )

    confirmed_pillars = [k for k, v in holm_confirm.items() if v["significant"]]
    significant_harms = [k for k, v in holm_harm.items() if v["significant"]]
    n_conf = len(confirmed_pillars)
    n_harm = len(significant_harms)

    if n_conf == 3 and n_harm == 0:
        row_idx = 1
        verdict = "CONFIRMED_ALL_PILLARS"
    elif n_conf in (1, 2) and n_harm == 0:
        row_idx = 2
        verdict = "CONFIRMED_REGIME_SPECIFIC"
    elif n_conf >= 1 and n_harm >= 1:
        row_idx = 3
        verdict = "MIXED_WITH_RECOMBINATION_COST"
    elif n_conf == 0 and n_harm >= 1:
        row_idx = 4
        verdict = "REFUTED_RECOMBINATION_LOAD_DOMINATES"
    else:
        row_idx = 5
        verdict = "INCONCLUSIVE_NULL"

    # 3. Secondary Causal & Mechanism Family (alpha_sec = 0.05 across 7 two-sided contrasts + TOST)
    tost_e0 = tost_equivalence(a02, a01, delta_eq=delta_eq_e0)
    sec_tests = {
        "S2_linkage_vs_free_shuffle_E1": paired_wilcoxon(a04, arm_y_late["A05"], "two-sided"),
        "S3_dominance_contribution_E1": paired_wilcoxon(a04, arm_y_late["A07"], "two-sided"),
        "S4_dominance_contribution_E2": paired_wilcoxon(a09, arm_y_late["A12"], "two-sided"),
        "S5a_diploid_sex_vs_haploid_E1": paired_wilcoxon(a04, arm_y_late["A06"], "two-sided"),
        "S5b_diploid_sex_vs_haploid_E2": paired_wilcoxon(a09, arm_y_late["A11"], "two-sided"),
        "S6_endogenous_p_sex_E2_vs_E0": paired_wilcoxon(arm_p_sex_late["A15"], arm_p_sex_late["A10"], "two-sided"),
        "S7_twofold_cost_males_E2": paired_wilcoxon(arm_y_late["A16"], a08, "two-sided"),
    }
    holm_sec = holm_bonferroni({k: v["p_raw"] for k, v in sec_tests.items()}, alpha=0.05)
    for k_sec, h_info in holm_sec.items():
        sec_tests[k_sec]["p_holm"] = h_info["p_holm"]
        sec_tests[k_sec]["significant_holm_005"] = h_info["significant"]

    # 4. Survivor-only sensitivity checks for primary pairs
    survivor_sensitivity = {}
    for label, arm_a, arm_b in [("E0", "A02", "A01"), ("E1", "A04", "A03"), ("E2", "A09", "A08"), ("E1_Load", "A14", "A13")]:
        both_alive = (np.asarray(arm_alive_end[arm_a]) > 0) & (np.asarray(arm_alive_end[arm_b]) > 0)
        n_both = int(np.sum(both_alive))
        if n_both >= 5:
            ya = np.asarray(arm_y_late[arm_a])[both_alive]
            yb = np.asarray(arm_y_late[arm_b])[both_alive]
            survivor_sensitivity[label] = paired_wilcoxon(ya, yb, "two-sided", n_boot=2000)
        else:
            survivor_sensitivity[label] = {"k_both_alive": n_both}

    return {
        "truth_table_row": row_idx,
        "verdict": verdict,
        "confirmed_pillars": confirmed_pillars,
        "significant_harms": significant_harms,
        "primary_confirmation_holm_0025": holm_confirm,
        "primary_harm_holm_0025": holm_harm,
        "primary_subcontrasts": {
            "P1_main_A04_gt_A03": c_p1_main,
            "P1_did_E1_gt_E0": c_p1_did,
            "P2_main_A09_gt_A08": c_p2_main,
            "P2_did_E2_gt_E0": c_p2_did,
            "P3_main_A14_gt_A13": c_p3_main,
            "P3_floor_A14_gt_G0": c_p3_floor14,
            "P3_floor_A13_gt_G0": c_p3_floor13,
            "D0_E0_A02_lt_A01": c_d0,
        },
        "secondary_S1_E0_tost": tost_e0,
        "secondary_holm_005": sec_tests,
        "survivor_only_sensitivity": survivor_sensitivity,
    }


def simulate_truth_table_power(
    k_worlds: int,
    sd_e0: float,
    sd_e1: float,
    sd_e2: float,
    sd_load: float,
    sesoi_dz: float = 0.40,
    n_trials: int = 5000,
    seed: int = 202605,
) -> dict:
    """Monte-Carlo verification of global Type-I FWER <= 0.05 and composite IUT Truth-Table power."""
    rng = np.random.default_rng(seed)

    def _eval_batch(mu_e0: float, mu_e1: float, mu_e2: float, mu_ld: float) -> Tuple[float, float, float]:
        any_false_confirm_or_harm = 0
        any_pillar_confirmed = 0
        all_pillars_confirmed = 0
        for _ in range(n_trials):
            d_e0 = rng.normal(mu_e0, sd_e0, size=k_worlds)
            d_e1 = rng.normal(mu_e1, sd_e1, size=k_worlds)
            d_e2 = rng.normal(mu_e2, sd_e2, size=k_worlds)
            d_ld = rng.normal(mu_ld, sd_load, size=k_worlds)

            p1_m = stats.wilcoxon(d_e1, alternative="greater").pvalue
            p1_did = stats.wilcoxon(d_e1 - d_e0, alternative="greater").pvalue
            p1 = max(p1_m, p1_did)

            p2_m = stats.wilcoxon(d_e2, alternative="greater").pvalue
            p2_did = stats.wilcoxon(d_e2 - d_e0, alternative="greater").pvalue
            p2 = max(p2_m, p2_did)

            # Under calibration, load arms sit well above founder floor (p_floor ~ 1e-10)
            p3 = stats.wilcoxon(d_ld, alternative="greater").pvalue

            hc = holm_bonferroni({"P1": p1, "P2": p2, "P3": p3}, alpha=0.025)
            hh = holm_bonferroni(
                {
                    "D0": stats.wilcoxon(d_e0, alternative="less").pvalue,
                    "D1": stats.wilcoxon(d_e1, alternative="less").pvalue,
                    "D2": stats.wilcoxon(d_e2, alternative="less").pvalue,
                    "D3": stats.wilcoxon(d_ld, alternative="less").pvalue,
                },
                alpha=0.025,
            )
            n_c = sum(1 for v in hc.values() if v["significant"])
            n_h = sum(1 for v in hh.values() if v["significant"])
            if n_c >= 1 or n_h >= 1:
                any_false_confirm_or_harm += 1
            if n_c >= 1 and n_h == 0:
                any_pillar_confirmed += 1
            if n_c == 3 and n_h == 0:
                all_pillars_confirmed += 1

        return (
            any_false_confirm_or_harm / float(n_trials),
            any_pillar_confirmed / float(n_trials),
            all_pillars_confirmed / float(n_trials),
        )

    # 1. Global null (mu = 0 everywhere): check combined FWER (false confirm OR false harm) <= 0.05
    fwer_null, _, _ = _eval_batch(0.0, 0.0, 0.0, 0.0)
    # 2. Alternative at SESOI dz (applied to the bottleneck DiD contrast -> raw E1/E2 delta = dz * sqrt(sd^2 + sd_e0^2))
    delta1 = sesoi_dz * float(np.sqrt(sd_e1 ** 2 + sd_e0 ** 2))
    delta2 = sesoi_dz * float(np.sqrt(sd_e2 ** 2 + sd_e0 ** 2))
    delta3 = sesoi_dz * sd_load
    _, power_at_least_one, power_all_three = _eval_batch(0.0, delta1, delta2, delta3)
    # 3. Single-active-pillar regime power (only P2 active at SESOI dz, P1=P3=0)
    _, power_single_pillar_p2, _ = _eval_batch(0.0, 0.0, delta2, 0.0)

    return {
        "k_worlds": k_worlds,
        "sesoi_bottleneck_dz": sesoi_dz,
        "n_trials": n_trials,
        "empirical_global_null_fwer": round(fwer_null, 4),
        "power_single_active_pillar_at_sesoi": round(power_single_pillar_p2, 4),
        "power_at_least_one_when_all_active": round(power_at_least_one, 4),
        "power_all_three_simultaneously": round(power_all_three, 4),
    }
