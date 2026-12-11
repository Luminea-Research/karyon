"""Stage-2a Compiled Tier-L Throughput & Cost-Efficiency Benchmark: L40S vs A100-80GB on Modal.

Runs 60 timed Tier-L generations (k=100 worlds x N=1,024 organisms = 102,400 simultaneous diploid
organisms) after TorchInductor warm-up on both NVIDIA L40S ($1.95/h) and NVIDIA A100-80GB ($2.50/h)
in parallel to empirically pick the lower-cost GPU for Project Karyon Stage-2b and Stage-4.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import modal

ROOT_V5 = Path(__file__).resolve().parents[1]

app = modal.App("luminea-karyon-v5-compiled-bench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu124")
    .add_local_dir(str(ROOT_V5 / "karyon"), remote_path="/root/karyon")
)


def _run_tier_l_bench(hourly_usd: float) -> dict:
    import sys
    import torch

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from karyon.config import ARM_REGISTRY, KaryonConfig
    from karyon.evolution import evaluate_common_garden, step_generation
    from karyon.genetics import create_founder_population

    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    arm = ARM_REGISTRY["A09"]  # Full E2 two-axis cyclic 2n cooperative-Hill sexual arm

    k_worlds = 100
    n_max = 1024
    g_end_plan = 5760
    bench_gens = 60

    cfg = KaryonConfig(n_max=n_max, g_end=g_end_plan, cg_interval=20, cg_episodes=8)
    seeds = tuple(501 + i for i in range(k_worlds))
    pop = create_founder_population(cfg, seeds, device)

    # Warm-up (includes one-time TorchInductor Triton compilation)
    t_compile0 = time.perf_counter()
    for wg in range(3):
        pop, _ = step_generation(pop, arm, wg, cfg, 77000)
    _ = evaluate_common_garden(pop, arm, 0, cfg, 88000)
    torch.cuda.synchronize()
    compile_warmup_sec = time.perf_counter() - t_compile0

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    t_step_acc = 0.0
    t_cg_acc = 0.0
    cg_calls = 0
    last_alive = 0.0
    last_ne = 0.0
    last_ycg = 0.0

    for g_idx in range(1, bench_gens + 1):
        ts0 = time.perf_counter()
        pop, met = step_generation(pop, arm, g_idx, cfg, 77000)
        torch.cuda.synchronize()
        t_step_acc += time.perf_counter() - ts0
        last_alive = float(met.n_alive_end.mean().item())
        last_ne = float(met.ne_genealogical.mean().item())

        if g_idx % cfg.cg_interval == 0:
            tc0 = time.perf_counter()
            ycg = evaluate_common_garden(pop, arm, g_idx, cfg, 88000)
            torch.cuda.synchronize()
            t_cg_acc += time.perf_counter() - tc0
            cg_calls += 1
            last_ycg = float(ycg.mean().item())

    elapsed = time.perf_counter() - t0
    t_step = t_step_acc / float(bench_gens)
    t_cg = t_cg_acc / max(1, cg_calls)
    t_amort_20g = elapsed / float(bench_gens)
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # Trajectory schedule: every 160 gens before late window (33 evals) + all 24 points in late 480-gen supercycle = 57 CG evals
    n_cg_total = 24 + (g_end_plan - 480) // 160
    arm_sec = (t_step * g_end_plan) + (t_cg * n_cg_total) + compile_warmup_sec
    holdout_16_hours = 16.0 * (arm_sec / 3600.0)
    holdout_16_usd = holdout_16_hours * hourly_usd

    return {
        "gpu_name": props.name,
        "vram_total_gb": round(props.total_memory / (1024 ** 3), 2),
        "hourly_usd": hourly_usd,
        "compile_warmup_sec": round(compile_warmup_sec, 2),
        "t_step_only_sec": round(t_step, 4),
        "t_cg_8ep_sec": round(t_cg, 4),
        "t_gen_amortized_20g_sec": round(t_amort_20g, 4),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "per_arm_minutes": round(arm_sec / 60.0, 2),
        "est_16arm_holdout_hours": round(holdout_16_hours, 2),
        "est_16arm_holdout_usd": round(holdout_16_usd, 2),
        "sample_mean_alive_end": round(last_alive, 1),
        "sample_mean_ne": round(last_ne, 1),
        "sample_mean_ycg": round(last_ycg, 4),
    }


@app.function(gpu="L40S", image=image, timeout=900)
def bench_l40s() -> dict:
    return _run_tier_l_bench(1.95)


@app.function(gpu="A100-80GB", image=image, timeout=900)
def bench_a100_80gb() -> dict:
    return _run_tier_l_bench(2.50)


@app.local_entrypoint()
def main() -> None:
    # Launch both GPU benchmarks concurrently on Modal
    h_l40s = bench_l40s.spawn()
    h_a100 = bench_a100_80gb.spawn()
    res_l40s = h_l40s.get()
    res_a100 = h_a100.get()

    winner = "L40S" if res_l40s["est_16arm_holdout_usd"] <= res_a100["est_16arm_holdout_usd"] else "A100-80GB"
    report = {
        "tier": "Tier_L (k=100, N=1024, G=5760)",
        "L40S": res_l40s,
        "A100_80GB": res_a100,
        "cost_optimal_gpu": winner,
    }
    out_path = ROOT_V5 / "results" / "stage2a_compiled_gpu_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
