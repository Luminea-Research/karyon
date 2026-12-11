"""Unit tests for V5.1 preregistered statistical hierarchy, Truth-Table exhaustiveness, and FWER control."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT_V5 = Path(__file__).resolve().parents[1]
if str(ROOT_V5) not in sys.path:
    sys.path.insert(0, str(ROOT_V5))

from karyon.config import ARM_REGISTRY
from karyon.statistics import evaluate_preregistered_truth_table, simulate_truth_table_power


def _make_base_data(k: int = 100, seed: int = 99) -> tuple[dict, dict, dict, dict]:
    rng = np.random.default_rng(seed)
    y_late = {arm_id: rng.normal(0.10, 0.05, size=k) for arm_id in ARM_REGISTRY}
    y_gen0 = {arm_id: rng.normal(-0.30, 0.03, size=k) for arm_id in ARM_REGISTRY}
    alive = {arm_id: np.full(k, 800.0) for arm_id in ARM_REGISTRY}
    p_sex = {arm_id: rng.normal(0.50, 0.04, size=k) for arm_id in ARM_REGISTRY}
    return y_late, y_gen0, alive, p_sex


def test_all_five_truth_table_rows() -> dict:
    # Row 5: Global null
    yl, y0, al, ps = _make_base_data(100, 10)
    r5 = evaluate_preregistered_truth_table(yl, y0, al, ps, delta_eq_e0=0.03)
    assert r5["truth_table_row"] == 5 and r5["verdict"] == "INCONCLUSIVE_NULL"

    # Row 1: All 3 pillars positive, E0 neutral
    yl, y0, al, ps = _make_base_data(100, 11)
    yl["A02"] = yl["A01"] + 0.001
    yl["A04"] = yl["A03"] + 0.08
    yl["A09"] = yl["A08"] + 0.09
    yl["A14"] = yl["A13"] + 0.07
    r1 = evaluate_preregistered_truth_table(yl, y0, al, ps, delta_eq_e0=0.03)
    assert r1["truth_table_row"] == 1 and r1["verdict"] == "CONFIRMED_ALL_PILLARS"

    # Row 2: Only P2 positive, zero harms
    yl, y0, al, ps = _make_base_data(100, 12)
    yl["A02"] = yl["A01"].copy()
    yl["A04"] = yl["A03"].copy()
    yl["A09"] = yl["A08"] + 0.08
    yl["A14"] = yl["A13"].copy()
    r2 = evaluate_preregistered_truth_table(yl, y0, al, ps, delta_eq_e0=0.03)
    assert r2["truth_table_row"] == 2 and r2["verdict"] == "CONFIRMED_REGIME_SPECIFIC"

    # Row 3: P2 positive, BUT E0 significantly negative (D0 triggers!)
    yl, y0, al, ps = _make_base_data(100, 13)
    yl["A02"] = yl["A01"] - 0.05
    yl["A09"] = yl["A08"] + 0.08
    r3 = evaluate_preregistered_truth_table(yl, y0, al, ps, delta_eq_e0=0.03)
    assert r3["truth_table_row"] == 3 and r3["verdict"] == "MIXED_WITH_RECOMBINATION_COST"

    # Row 4: No pillar positive, E1 significantly negative
    yl, y0, al, ps = _make_base_data(100, 14)
    yl["A04"] = yl["A03"] - 0.06
    r4 = evaluate_preregistered_truth_table(yl, y0, al, ps, delta_eq_e0=0.03)
    assert r4["truth_table_row"] == 4 and r4["verdict"] == "REFUTED_RECOMBINATION_LOAD_DOMINATES"

    pwr = simulate_truth_table_power(k_worlds=100, sd_e0=0.04, sd_e1=0.08, sd_e2=0.08, sd_load=0.08, sesoi_dz=0.35, n_trials=1500)
    assert pwr["empirical_global_null_fwer"] <= 0.065, f"FWER exceeded: {pwr}"
    assert pwr["power_single_active_pillar_at_sesoi"] >= 0.80, f"Low power at k=100: {pwr}"
    return {"truth_table_rows_1_to_5_verified": True, "sample_power_k100": pwr}


if __name__ == "__main__":
    out = test_all_five_truth_table_rows()
    print(json.dumps(out, indent=2))
