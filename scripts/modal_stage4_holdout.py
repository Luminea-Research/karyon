"""Stage-4 Locked Cloud Holdout Executor for Project Karyon (V5.1) on Modal A100-80GB.

Enforces SHA-256 code-freeze verification prior to touching any Holdout world seed (90001..90100),
persists atomic mid-run checkpoints every 960 generations on an ephemeral Modal Volume, writes
full per-world and trajectory JSON summaries locally, and evaluates the locked V5.1 Truth Table.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Dict, List

import modal

ROOT_V5 = Path(__file__).resolve().parents[1]
HOLDOUT_SEEDS = tuple(90001 + i for i in range(100))

app = modal.App("luminea-karyon-v5-stage4-holdout")
ckpt_vol = modal.Volume.from_name("luminea-karyon-v5-ckpt", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy", "scipy")
    .add_local_dir(str(ROOT_V5 / "karyon"), remote_path="/root/karyon")
)


def verify_sha256_freeze(root_dir: Path) -> Dict[str, str]:
    """Verify every frozen source file against v5/SHA256SUMS.txt before touching Holdout seeds."""
    manifest_path = root_dir / "SHA256SUMS.txt"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing code-freeze manifest: {manifest_path}")
    verified: Dict[str, str] = {}
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split(None, 1)
        rel_clean = rel_path.strip().lstrip("*").replace("\\", "/")
        target = root_dir / rel_clean
        if not target.is_file():
            raise RuntimeError(f"Frozen file missing: {target}")
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA-256 CODE-FREEZE VIOLATION on {rel_clean}: expected {expected_hash}, got {actual_hash}"
            )
        verified[rel_clean] = actual_hash
    return verified


@app.function(
    gpu="A100-80GB",
    image=image,
    volumes={"/ckpt": ckpt_vol},
    timeout=10800,
)
def execute_holdout_arm_remote(arm_id: str, cfg_dict: dict) -> dict:
    import os
    import sys
    import numpy as np
    import torch

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from karyon.config import ARM_REGISTRY, KaryonConfig
    from karyon.evolution import compute_genetic_diagnostics, evaluate_common_garden, step_generation
    from karyon.genetics import PopulationState, create_founder_population

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_properties(0).name

    cfg = KaryonConfig(**cfg_dict)
    arm = ARM_REGISTRY[arm_id]
    run_seed = 900_000 + int(arm_id[1:]) * 1009
    cg_seed = 950_000 + int(arm_id[1:]) * 1009

    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    ckpt_file = Path(f"/ckpt/holdout_{arm_id}_ckpt.pt")
    start_gen = 1
    trajectory: List[dict] = []
    late_cg_list: List[np.ndarray] = []
    late_arena_list: List[np.ndarray] = []
    late_ne_list: List[np.ndarray] = []
    late_psex_list: List[np.ndarray] = []

    ckpt_vol.reload()
    if ckpt_file.is_file():
        saved = torch.load(ckpt_file, map_location=device, weights_only=False)
        p_d = saved["pop"]
        pop = PopulationState(
            g_float=p_d["g_float"].to(device),
            g_disc=p_d["g_disc"].to(device),
            defect_counts=p_d["defect_counts"].to(device),
            lineage_ids=p_d["lineage_ids"].to(device),
            modifier_m=p_d["modifier_m"].to(device),
            alive_mask=p_d["alive_mask"].to(device),
            sex_is_female=p_d["sex_is_female"].to(device),
        )
        start_gen = int(saved["completed_gen"]) + 1
        y_gen0 = saved["y_gen0"]
        trajectory = saved["trajectory"]
        late_cg_list = saved["late_cg_list"]
        late_arena_list = saved["late_arena_list"]
        late_ne_list = saved["late_ne_list"]
        late_psex_list = saved["late_psex_list"]
    else:
        pop = create_founder_population(cfg, HOLDOUT_SEEDS, device)
        y_gen0_t = evaluate_common_garden(pop, arm, 0, cfg, cg_seed)
        y_gen0 = y_gen0_t.cpu().numpy()
        k_min0, mes0, ml0 = compute_genetic_diagnostics(pop, arm.dosage_mode)
        trajectory.append(
            {
                "gen": 0,
                "mean_ycg": round(float(np.mean(y_gen0)), 6),
                "sd_ycg": round(float(np.std(y_gen0, ddof=1)), 6),
                "mean_alive": float(cfg.n_max),
                "mean_ne": 0.0,
                "mean_p_sex": 0.5 if arm.repro_mode == "modifier" else (1.0 if arm.repro_mode != "apomixis" else 0.0),
                "mean_k_min": round(float(k_min0.mean().item()), 4),
                "mean_meselson": round(float(mes0.mean().item()), 6),
                "mean_multi_lineage": round(float(ml0.mean().item()), 4),
            }
        )

    late_start = cfg.g_end - cfg.cg_late_window + cfg.cg_interval  # 5300..5760 (24 points)

    for g_idx in range(start_gen, cfg.g_end + 1):
        pop, met = step_generation(pop, arm, g_idx, cfg, run_seed)

        in_late = g_idx >= late_start and (g_idx % cfg.cg_interval == 0)
        in_coarse = (g_idx < late_start) and (g_idx % 160 == 0)

        if in_late or in_coarse:
            ycg_np = evaluate_common_garden(pop, arm, g_idx, cfg, cg_seed).cpu().numpy()
            if in_late:
                late_cg_list.append(ycg_np)
                late_arena_list.append(met.mean_arena_net.cpu().numpy())
                late_ne_list.append(met.ne_genealogical.cpu().numpy())
                late_psex_list.append(met.mean_p_sex.cpu().numpy())

            trajectory.append(
                {
                    "gen": g_idx,
                    "mean_ycg": round(float(np.mean(ycg_np)), 6),
                    "sd_ycg": round(float(np.std(ycg_np, ddof=1)), 6),
                    "mean_arena_net": round(float(met.mean_arena_net.mean().item()), 6),
                    "mean_alive": round(float(met.n_alive_end.mean().item()), 2),
                    "extinct_worlds": int((met.n_alive_end <= 0.0).sum().item()),
                    "mean_ne": round(float(met.ne_genealogical.mean().item()), 2),
                    "mean_p_sex": round(float(met.mean_p_sex.mean().item()), 5),
                    "mean_k_min": round(float(met.k_min_defects.mean().item()), 4),
                    "mean_meselson": round(float(met.meselson_divergence.mean().item()), 6),
                    "mean_multi_lineage": round(float(met.multi_lineage_frac.mean().item()), 4),
                }
            )

        # Atomic checkpoint every 960 generations (2 full supercycles)
        if (g_idx % 960 == 0) and (g_idx < cfg.g_end):
            tmp_ckpt = Path(f"/ckpt/holdout_{arm_id}_ckpt.pt.tmp")
            torch.save(
                {
                    "completed_gen": g_idx,
                    "y_gen0": y_gen0,
                    "trajectory": trajectory,
                    "late_cg_list": late_cg_list,
                    "late_arena_list": late_arena_list,
                    "late_ne_list": late_ne_list,
                    "late_psex_list": late_psex_list,
                    "pop": {
                        "g_float": pop.g_float.cpu(),
                        "g_disc": pop.g_disc.cpu(),
                        "defect_counts": pop.defect_counts.cpu(),
                        "lineage_ids": pop.lineage_ids.cpu(),
                        "modifier_m": pop.modifier_m.cpu(),
                        "alive_mask": pop.alive_mask.cpu(),
                        "sex_is_female": pop.sex_is_female.cpu(),
                    },
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_file)
            ckpt_vol.commit()

    assert len(late_cg_list) == 24, f"Expected 24 late supercycle points, got {len(late_cg_list)}"
    y_late_worlds = np.mean(np.stack(late_cg_list, axis=0), axis=0)
    arena_late_worlds = np.mean(np.stack(late_arena_list, axis=0), axis=0)
    ne_late_worlds = np.mean(np.stack(late_ne_list, axis=0), axis=0)
    psex_late_worlds = np.mean(np.stack(late_psex_list, axis=0), axis=0)

    k_min_end, mes_end, ml_end = compute_genetic_diagnostics(pop, arm.dosage_mode)
    alive_end_worlds = pop.alive_mask.to(torch.float32).sum(dim=1).cpu().numpy()

    # Counter-regime latent genetic memory assay across all 4 regimes in E2 arms at G_end
    counter_regime_assay = None
    if arm.env_id == "E2":
        regimes = {
            "R_pp": (1, 1, 1.0),
            "R_pm": (1, -1, 1.0 / 3.0),
            "R_mp": (-1, 1, -1.0 / 3.0),
            "R_mm": (-1, -1, -1.0),
        }
        counter_regime_assay = {}
        for r_key, r_tuple in regimes.items():
            yr = evaluate_common_garden(pop, arm, cfg.g_end, cfg, cg_seed + 500, override_regime=r_tuple).cpu().numpy()
            counter_regime_assay[r_key] = {
                "mean_ycg": round(float(np.mean(yr)), 6),
                "sd_ycg": round(float(np.std(yr, ddof=1)), 6),
            }

    # Remove mid-run checkpoint once arm completes cleanly to free volume space
    if ckpt_file.is_file():
        ckpt_file.unlink()
        ckpt_vol.commit()

    finished_utc = datetime.now(timezone.utc).isoformat()
    return {
        "arm_id": arm_id,
        "env_id": arm.env_id,
        "dosage_mode": arm.dosage_mode,
        "repro_mode": arm.repro_mode,
        "load_enabled": arm.load_enabled,
        "gpu_name": gpu_name,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "k_worlds": len(HOLDOUT_SEEDS),
        "holdout_seed_range": [HOLDOUT_SEEDS[0], HOLDOUT_SEEDS[-1]],
        "n_max": cfg.n_max,
        "g_end": cfg.g_end,
        "summary": {
            "mean_y_gen0": round(float(np.mean(y_gen0)), 6),
            "mean_y_late": round(float(np.mean(y_late_worlds)), 6),
            "sd_y_late": round(float(np.std(y_late_worlds, ddof=1)), 6),
            "mean_arena_late": round(float(np.mean(arena_late_worlds)), 6),
            "mean_alive_end": round(float(np.mean(alive_end_worlds)), 2),
            "extinct_worlds": int(np.sum(alive_end_worlds <= 0.0)),
            "mean_ne_late": round(float(np.mean(ne_late_worlds)), 2),
            "mean_p_sex_late": round(float(np.mean(psex_late_worlds)), 5),
            "mean_k_min_end": round(float(k_min_end.mean().item()), 4),
            "mean_meselson_end": round(float(mes_end.mean().item()), 6),
            "mean_multi_lineage_end": round(float(ml_end.mean().item()), 4),
        },
        "counter_regime_assay_g_end": counter_regime_assay,
        "trajectory": trajectory,
        "per_world": {
            "y_gen0": [round(float(v), 6) for v in y_gen0],
            "y_late": [round(float(v), 6) for v in y_late_worlds],
            "arena_late": [round(float(v), 6) for v in arena_late_worlds],
            "alive_end": [round(float(v), 1) for v in alive_end_worlds],
            "ne_late": [round(float(v), 2) for v in ne_late_worlds],
            "p_sex_late": [round(float(v), 5) for v in psex_late_worlds],
            "k_min_end": [round(float(v), 3) for v in k_min_end.cpu().numpy()],
            "meselson_end": [round(float(v), 6) for v in mes_end.cpu().numpy()],
            "multi_lineage_end": [round(float(v), 4) for v in ml_end.cpu().numpy()],
        },
    }


@app.local_entrypoint()
def main(batch_concurrency: int = 4) -> None:
    import sys

    if str(ROOT_V5) not in sys.path:
        sys.path.insert(0, str(ROOT_V5))
    from karyon.config import ARM_REGISTRY, KaryonConfig
    from karyon.statistics import evaluate_preregistered_truth_table

    verified_hashes = verify_sha256_freeze(ROOT_V5)
    lock_file = ROOT_V5 / "LOCKED_PREREGISTRATION_CONFIG.json"
    if not lock_file.is_file():
        raise RuntimeError(f"Missing locked preregistration config: {lock_file}")
    locked_meta = json.loads(lock_file.read_text(encoding="utf-8"))
    cfg = KaryonConfig(**locked_meta["karyon_config"])
    delta_eq_e0 = float(locked_meta["locked_tost_delta_eq_e0"])

    out_dir = ROOT_V5 / "results" / "holdout_v5"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_arm_ids = sorted(ARM_REGISTRY.keys())
    pending_arms = [a for a in all_arm_ids if not (out_dir / f"arm_{a}.json").is_file()]
    print(f"Verified {len(verified_hashes)} frozen SHA-256 files. Pending arms: {pending_arms}")

    for i in range(0, len(pending_arms), batch_concurrency):
        wave = pending_arms[i : i + batch_concurrency]
        print(f"Launching concurrent Modal A100-80GB wave: {wave}")
        handles = {a_id: execute_holdout_arm_remote.spawn(a_id, cfg.to_dict()) for a_id in wave}
        for a_id, h in handles.items():
            res = h.get()
            arm_path = out_dir / f"arm_{a_id}.json"
            tmp_path = out_dir / f"arm_{a_id}.json.tmp"
            tmp_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
            tmp_path.replace(arm_path)
            print(
                f"Completed {a_id} in {res['elapsed_sec']}s: mean_y_late={res['summary']['mean_y_late']} "
                f"(alive={res['summary']['mean_alive_end']}, extinct={res['summary']['extinct_worlds']})"
            )

    # Load all 16 completed arms and compute locked Truth-Table verdict
    arm_data = {
        a_id: json.loads((out_dir / f"arm_{a_id}.json").read_text(encoding="utf-8")) for a_id in all_arm_ids
    }
    verdict_report = evaluate_preregistered_truth_table(
        arm_y_late={a: arm_data[a]["per_world"]["y_late"] for a in all_arm_ids},
        arm_y_gen0={a: arm_data[a]["per_world"]["y_gen0"] for a in all_arm_ids},
        arm_alive_end={a: arm_data[a]["per_world"]["alive_end"] for a in all_arm_ids},
        arm_p_sex_late={a: arm_data[a]["per_world"]["p_sex_late"] for a in all_arm_ids},
        delta_eq_e0=delta_eq_e0,
    )
    verdict_report["verified_sha256_manifest"] = verified_hashes
    verdict_report["evaluated_utc"] = datetime.now(timezone.utc).isoformat()
    verdict_report["locked_preregistration_config"] = locked_meta

    verdict_path = out_dir / "preregistered_truth_table_verdict.json"
    verdict_path.write_text(json.dumps(verdict_report, indent=2), encoding="utf-8")
    print(f"FINAL PREREGISTERED VERDICT: Row {verdict_report['truth_table_row']} -> {verdict_report['verdict']}")
