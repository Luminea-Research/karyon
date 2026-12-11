"""Standalone vendor-neutral PyTorch CLI runner for Project Karyon (V5.1) Holdout reproduction.

Allows any independent researcher to reproduce individual Holdout arms or world subsets locally on
any standard CUDA GPU or CPU without requiring a Modal cloud account.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT_V5 = Path(__file__).resolve().parents[1]
if str(ROOT_V5) not in sys.path:
    sys.path.insert(0, str(ROOT_V5))

from karyon.config import ARM_REGISTRY, KaryonConfig
from karyon.evolution import compute_genetic_diagnostics, evaluate_common_garden, step_generation
from karyon.genetics import create_founder_population
from scripts.modal_stage4_holdout import verify_sha256_freeze


def run_local_arm(arm_id: str, k_worlds: int = 100, start_seed: int = 90001) -> dict:
    verified = verify_sha256_freeze(ROOT_V5)
    lock_meta = json.loads((ROOT_V5 / "LOCKED_PREREGISTRATION_CONFIG.json").read_text(encoding="utf-8"))
    cfg = KaryonConfig(**lock_meta["karyon_config"])
    arm = ARM_REGISTRY[arm_id]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seeds = tuple(start_seed + i for i in range(k_worlds))
    run_seed = 900_000 + int(arm_id[1:]) * 1009
    cg_seed = 950_000 + int(arm_id[1:]) * 1009

    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    pop = create_founder_population(cfg, seeds, device)
    y_gen0 = evaluate_common_garden(pop, arm, 0, cfg, cg_seed).cpu().numpy()

    late_start = cfg.g_end - cfg.cg_late_window + cfg.cg_interval
    late_cg, late_arena, late_ne, late_psex = [], [], [], []

    for g_idx in range(1, cfg.g_end + 1):
        pop, met = step_generation(pop, arm, g_idx, cfg, run_seed)
        if g_idx >= late_start and (g_idx % cfg.cg_interval == 0):
            ycg_np = evaluate_common_garden(pop, arm, g_idx, cfg, cg_seed).cpu().numpy()
            late_cg.append(ycg_np)
            late_arena.append(met.mean_arena_net.cpu().numpy())
            late_ne.append(met.ne_genealogical.cpu().numpy())
            late_psex.append(met.mean_p_sex.cpu().numpy())

    y_late = np.mean(np.stack(late_cg, axis=0), axis=0)
    k_min_end, mes_end, ml_end = compute_genetic_diagnostics(pop, arm.dosage_mode)
    alive_end = pop.alive_mask.to(torch.float32).sum(dim=1).cpu().numpy()

    return {
        "arm_id": arm_id,
        "verified_files": len(verified),
        "device": str(device),
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_y_gen0": round(float(np.mean(y_gen0)), 6),
        "mean_y_late": round(float(np.mean(y_late)), 6),
        "sd_y_late": round(float(np.std(y_late, ddof=1)), 6),
        "mean_alive_end": round(float(np.mean(alive_end)), 2),
        "mean_k_min_end": round(float(k_min_end.mean().item()), 4),
        "mean_meselson_end": round(float(mes_end.mean().item()), 6),
        "mean_multi_lineage_end": round(float(ml_end.mean().item()), 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local PyTorch reproduction runner for Project Karyon (V5.1).")
    parser.add_argument("--arm", type=str, required=True, choices=sorted(ARM_REGISTRY.keys()))
    parser.add_argument("--k-worlds", type=int, default=100)
    args = parser.parse_args()
    out = run_local_arm(args.arm, k_worlds=args.k_worlds)
    print(json.dumps(out, indent=2))
