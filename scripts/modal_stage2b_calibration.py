"""Stage-2b Blind Full-Horizon (G=5,760) Clonal Calibration, Sham-Debiased DFE, and Power Audit on Modal.

STRICT BLINDING INVARIANT:
Only clonal/apomictic arms (A01, A03, A08, A13) are executed on isolated Pilot worlds (10001..10016).
Zero sexual/meiotic arms and zero Holdout seeds (90001..90100) are ever instantiated here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import modal

ROOT_V5 = Path(__file__).resolve().parents[1]
PILOT_SEEDS = tuple(10001 + i for i in range(16))

app = modal.App("luminea-karyon-v5-stage2b-blind-calibration")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy", "scipy")
    .add_local_dir(str(ROOT_V5 / "karyon"), remote_path="/root/karyon")
)


@app.function(gpu="A100-80GB", image=image, timeout=3600)
def run_blind_clonal_pilot_arm(arm_id: str, e0_food_yield_override: float | None = None) -> dict:
    import sys
    import numpy as np
    import scipy.stats as stats
    import torch

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from karyon.config import ARM_REGISTRY, KaryonConfig
    from karyon.evolution import evaluate_common_garden, step_generation
    from karyon.genetics import create_founder_population, mutate_germline

    arm = ARM_REGISTRY[arm_id]
    assert arm.repro_mode == "apomixis", f"BLINDING VIOLATION: {arm_id} is not apomictic!"

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")

    cfg_kwargs = {"n_max": 1024, "g_end": 5760, "cg_interval": 20, "cg_episodes": 8}
    if e0_food_yield_override is not None:
        cfg_kwargs["e0_food_yield"] = float(e0_food_yield_override)
    cfg = KaryonConfig(**cfg_kwargs)

    t0 = time.perf_counter()
    pop = create_founder_population(cfg, PILOT_SEEDS, device)
    y_gen0 = evaluate_common_garden(pop, arm, 0, cfg, 61000).cpu().numpy()

    late_start = cfg.g_end - cfg.cg_late_window + cfg.cg_interval  # 5300..5760 (24 points)
    late_cg_samples = []
    late_arena_samples = []
    ne_samples = []
    alive_samples = []
    k_min_trace = []
    meselson_trace = []

    for g_idx in range(1, cfg.g_end + 1):
        pop, met = step_generation(pop, arm, g_idx, cfg, 51000)
        if g_idx >= late_start and (g_idx % cfg.cg_interval == 0):
            ycg = evaluate_common_garden(pop, arm, g_idx, cfg, 61000).cpu().numpy()
            late_cg_samples.append(ycg)
            late_arena_samples.append(met.mean_arena_net.cpu().numpy())
            ne_samples.append(met.ne_genealogical.cpu().numpy())
            alive_samples.append(met.n_alive_end.cpu().numpy())
        if g_idx % 480 == 0:
            k_min_trace.append((g_idx, float(met.k_min_defects.mean().item())))
            meselson_trace.append((g_idx, float(met.meselson_divergence.mean().item())))

    y_late_per_world = np.mean(np.stack(late_cg_samples, axis=0), axis=0)      # [16]
    arena_late_per_world = np.mean(np.stack(late_arena_samples, axis=0), axis=0)
    ne_late_per_world = np.mean(np.stack(ne_samples, axis=0), axis=0)
    alive_end_per_world = alive_samples[-1]

    extinct_count = int(np.sum(alive_end_per_world <= 0.0))
    surv_mask = alive_end_per_world > 0.0
    if int(np.sum(surv_mask)) >= 4:
        r_arena_cg, _ = stats.pearsonr(arena_late_per_world[surv_mask], y_late_per_world[surv_mask])
    else:
        r_arena_cg = 0.0

    # Sham-controlled DFE assay on evolved A03 population at G_end
    dfe_report = None
    if arm_id == "A03":
        # Evaluate identical parents across two independent 16-episode seed blocks (Sham: 0 mutations)
        cfg_dfe = KaryonConfig(**{**cfg.to_dict(), "cg_episodes": 16})
        # Individual-level assay on World 0 (1,024 evolved organisms)
        from karyon.ecology import simulate_lifetime_episode
        from karyon.genetics import develop_phenotypes

        w0_gf = pop.g_float[:4].clone()
        w0_gd = pop.g_disc[:4].clone()
        w0_dc = pop.defect_counts[:4].clone()
        w0_ln = pop.lineage_ids[:4].clone()
        w0_al = pop.alive_mask[:4].clone()
        m_zero = torch.zeros((4, cfg.n_max), dtype=torch.float32, device=device)

        def _ind_eval(gf_t, gd_t, seed_base: int) -> np.ndarray:
            br = develop_phenotypes(gf_t, gd_t, m_zero, cfg_dfe, "2n_hill")
            acc = torch.zeros((4, cfg.n_max), dtype=torch.float32, device=device)
            for ep in range(16):
                acc += simulate_lifetime_episode(
                    br, w0_dc, w0_al, "E1", 1, 1, "2n_hill", False, cfg_dfe, seed_base + ep * 41
                )
            return (acc / 16.0).cpu().numpy()[w0_al.cpu().numpy()]

        y_ref_a = _ind_eval(w0_gf, w0_gd, 700_000)
        y_sham_b = _ind_eval(w0_gf, w0_gd, 800_000)  # Zero-mutation sham on disjoint episode seeds!
        rng_m = torch.Generator(device=device).manual_seed(90909)
        m_gf, m_gd, _, _ = mutate_germline(w0_gf, w0_gd, w0_dc, w0_ln, cfg_dfe, "2n_hill", False, 5761, rng_m)
        y_mut_b = _ind_eval(m_gf, m_gd, 800_000)     # Exact same episode seeds B as sham!

        # Because y_mut_b and y_sham_b share the exact same evaluation seeds 800_000,
        # diff_paired = y_mut_b - y_sham_b cancels common environmental seed noise!
        diff_true_mut = y_mut_b - y_sham_b
        diff_unpaired_sham = y_sham_b - y_ref_a
        sham_sd = float(np.std(diff_unpaired_sham, ddof=1))

        # Threshold for genuine beneficial effect above micro-trajectory jitter (0.005 net energy)
        ben_mask = diff_true_mut > 0.005
        del_mask = diff_true_mut < -0.005
        u_b_hat = float(np.mean(ben_mask))
        mean_y_abs = max(0.15, float(np.mean(y_sham_b + cfg.e_init)))
        s_b_hat = float(np.mean(diff_true_mut[ben_mask]) / mean_y_abs) if np.any(ben_mask) else 0.01
        ne_mean = float(np.mean(ne_late_per_world))
        gamma_df = float(2.0 * ne_mean * u_b_hat * math.log(max(1.05, ne_mean * s_b_hat)))
        dfe_report = {
            "n_assayed_organisms": int(diff_true_mut.size),
            "unpaired_sham_sd": round(sham_sd, 5),
            "paired_mut_minus_sham_sd": round(float(np.std(diff_true_mut, ddof=1)), 5),
            "frac_neutral_within_0005": round(float(np.mean(np.abs(diff_true_mut) <= 0.005)), 4),
            "u_b_debiased_per_zygote": round(u_b_hat, 4),
            "frac_deleterious_per_zygote": round(float(np.mean(del_mask)), 4),
            "s_b_relative_hat": round(s_b_hat, 4),
            "ne_empirical": round(ne_mean, 1),
            "desai_fisher_gamma_debiased": round(gamma_df, 2),
        }

    # Haigh diploid regime audit on A13
    haigh_report = None
    if arm_id == "A13":
        ne_mean = float(np.mean(ne_late_per_world))
        u_d_2n = 128.0 * cfg.mu_defect_per_allele
        hs = cfg.h_defect * cfg.s_defect
        ne_hs = ne_mean * hs
        n0_diploid = ne_mean * math.exp(-u_d_2n / hs)
        haigh_report = {
            "ne_empirical": round(ne_mean, 1),
            "u_d_per_2n_zygote": round(u_d_2n, 5),
            "h_d_times_s_d": round(hs, 5),
            "ne_h_d_s_d": round(ne_hs, 3),
            "n0_diploid_equilibrium": round(n0_diploid, 2),
            "mean_y_gen0": round(float(np.mean(y_gen0)), 5),
            "mean_y_late": round(float(np.mean(y_late_per_world)), 5),
            "above_gen0_floor": bool(float(np.mean(y_late_per_world)) > float(np.mean(y_gen0)) + 0.03),
            "k_min_trajectory": k_min_trace,
            "meselson_trajectory": meselson_trace,
        }

    return {
        "arm_id": arm_id,
        "env_id": arm.env_id,
        "e0_food_yield": cfg.e0_food_yield,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_y_gen0": round(float(np.mean(y_gen0)), 5),
        "mean_y_late": round(float(np.mean(y_late_per_world)), 5),
        "sd_y_late": round(float(np.std(y_late_per_world, ddof=1)), 5),
        "mean_alive_end": round(float(np.mean(alive_end_per_world)), 1),
        "extinct_worlds_out_of_16": extinct_count,
        "mean_ne_late": round(float(np.mean(ne_late_per_world)), 1),
        "arena_cg_pearson_r": round(float(r_arena_cg), 4),
        "meselson_final": meselson_trace[-1][1] if meselson_trace else 0.0,
        "dfe_sham_controlled": dfe_report,
        "haigh_diploid_regime": haigh_report,
    }


@app.local_entrypoint()
def main() -> None:
    import sys

    if str(ROOT_V5) not in sys.path:
        sys.path.insert(0, str(ROOT_V5))
    from karyon.statistics import simulate_truth_table_power

    # Launch all 4 blind clonal pilot arms concurrently at full G=5,760 horizon!
    handles = {arm_id: run_blind_clonal_pilot_arm.spawn(arm_id) for arm_id in ("A01", "A03", "A08", "A13")}
    pilot_res = {arm_id: h.get() for arm_id, h in handles.items()}

    # Epistasis-neutral difficulty band check on E0 (A01) vs mean of E1 (A03) & E2 (A08)
    target_band = 0.5 * (pilot_res["A03"]["mean_y_late"] + pilot_res["A08"]["mean_y_late"])
    gap_e0 = pilot_res["A01"]["mean_y_late"] - target_band
    tuning_history = [pilot_res["A01"]]

    # Up to 2 blind epistasis-neutral steps on e0_food_yield if |A01 - target| > 0.08
    cur_yield = pilot_res["A01"]["e0_food_yield"]
    for _step in range(2):
        if abs(gap_e0) <= 0.08:
            break
        # Proportional adjustment of e0_food_yield (epistasis-neutral resource scalar)
        cur_yield = max(0.030, min(0.250, round(cur_yield - 0.14 * gap_e0, 4)))
        pilot_res["A01"] = run_blind_clonal_pilot_arm.remote("A01", cur_yield)
        tuning_history.append(pilot_res["A01"])
        gap_e0 = pilot_res["A01"]["mean_y_late"] - target_band

    # Run 10,000-trial Monte-Carlo Power Simulation of the full V5.1 Truth Table at locked Tier L (k=100)
    sd_e0 = max(0.02, pilot_res["A01"]["sd_y_late"])
    sd_e1 = max(0.03, pilot_res["A03"]["sd_y_late"])
    sd_e2 = max(0.03, pilot_res["A08"]["sd_y_late"])
    sd_ld = max(0.03, pilot_res["A13"]["sd_y_late"])
    power_report = simulate_truth_table_power(
        k_worlds=100,
        sd_e0=sd_e0,
        sd_e1=sd_e1,
        sd_e2=sd_e2,
        sd_load=sd_ld,
        sesoi_dz=0.35,
        n_trials=10000,
        seed=20261211,
    )

    delta_eq_e0 = round(0.35 * sd_e0, 5)
    summary = {
        "locked_tier": "Tier_L",
        "locked_gpu": "A100-80GB",
        "k_holdout_worlds": 100,
        "n_max": 1024,
        "g_end": 5760,
        "blind_pilot_seeds": [10001, 10016],
        "calibrated_e0_food_yield": cur_yield,
        "locked_tost_delta_eq_e0": delta_eq_e0,
        "e0_tuning_history": tuning_history,
        "clonal_pilot_arms_full_horizon": pilot_res,
        "monte_carlo_truth_table_power_10000": power_report,
    }
    out_path = ROOT_V5 / "results" / "stage2b_blind_calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
