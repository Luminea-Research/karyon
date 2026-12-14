"""Independent CPU-Only Reproducibility, SHA-256 Freeze, and Manuscript Numerical Auditor for Project Karyon (V5.1)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

V5_ROOT = Path(__file__).resolve().parents[1]
if str(V5_ROOT) not in sys.path:
    sys.path.insert(0, str(V5_ROOT))

from karyon.config import ARM_REGISTRY
from karyon.statistics import evaluate_preregistered_truth_table


def verify_all() -> dict:
    # 1. Verify all 13 frozen files bit-identically against SHA256SUMS.txt
    sha_manifest = V5_ROOT / "SHA256SUMS.txt"
    checked = 0
    for line in sha_manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*").replace("\\", "/")
        actual = hashlib.sha256((V5_ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch on {rel}: {actual} != {expected}"
        checked += 1
    assert checked == 13, f"Expected 13 frozen SHA-256 entries, got {checked}"

    # 2. Recompute full Truth Table independently from raw arm_A01..A16.json
    h_dir = V5_ROOT / "results" / "holdout_v5"
    arms = {k: json.loads((h_dir / f"arm_{k}.json").read_text(encoding="utf-8")) for k in sorted(ARM_REGISTRY.keys())}
    lock_cfg = json.loads((V5_ROOT / "LOCKED_PREREGISTRATION_CONFIG.json").read_text(encoding="utf-8"))
    recomputed = evaluate_preregistered_truth_table(
        arm_y_late={k: arms[k]["per_world"]["y_late"] for k in arms},
        arm_y_gen0={k: arms[k]["per_world"]["y_gen0"] for k in arms},
        arm_alive_end={k: arms[k]["per_world"]["alive_end"] for k in arms},
        arm_p_sex_late={k: arms[k]["per_world"]["p_sex_late"] for k in arms},
        delta_eq_e0=float(lock_cfg["locked_tost_delta_eq_e0"]),
    )
    saved = json.loads((h_dir / "preregistered_truth_table_verdict.json").read_text(encoding="utf-8"))
    assert recomputed["truth_table_row"] == saved["truth_table_row"] == 2
    assert recomputed["verdict"] == saved["verdict"] == "CONFIRMED_REGIME_SPECIFIC"
    assert recomputed["confirmed_pillars"] == saved["confirmed_pillars"] == ["P3_load_purging"]
    assert recomputed["significant_harms"] == saved["significant_harms"] == []
    assert abs(
        recomputed["primary_confirmation_holm_0025"]["P3_load_purging"]["p_holm"]
        - saved["primary_confirmation_holm_0025"]["P3_load_purging"]["p_holm"]
    ) < 1e-12
    assert recomputed["secondary_S1_E0_tost"]["equivalent_alpha_005"] is True

    # 2b. Independently verify post-hoc parametric paired t-TOST against post_hoc_diagnostics.json
    post_hoc = json.loads((h_dir / "post_hoc_diagnostics.json").read_text(encoding="utf-8"))
    d_e0 = np.array(arms["A02"]["per_world"]["y_late"], dtype=float) - np.array(
        arms["A01"]["per_world"]["y_late"], dtype=float
    )
    delta_eq = float(lock_cfg["locked_tost_delta_eq_e0"])
    se_e0 = float(np.std(d_e0, ddof=1) / np.sqrt(len(d_e0)))
    mean_e0 = float(np.mean(d_e0))
    p_t_low = float(1.0 - stats.t.cdf((mean_e0 + delta_eq) / se_e0, df=len(d_e0) - 1))
    p_t_high = float(1.0 - stats.t.cdf((delta_eq - mean_e0) / se_e0, df=len(d_e0) - 1))
    p_t_tost = max(p_t_low, p_t_high)
    assert abs(p_t_tost - float(post_hoc["e0_tost_comparison"]["post_hoc_parametric_paired_t_tost"]["p_tost"])) < 1e-4

    # 3. Cross-check numerical tokens across PAPER_EN.md, PAPER_DE.md, PAPER_ZH.md
    pub_dir = V5_ROOT / "publication"
    en_txt = (pub_dir / "PAPER_EN.md").read_text(encoding="utf-8")
    de_txt = (pub_dir / "PAPER_DE.md").read_text(encoding="utf-8")
    zh_txt = (pub_dir / "PAPER_ZH.md").read_text(encoding="utf-8")

    # Check all 16 arm late means (4-decimal rounding) in EN, DE (comma), ZH
    for k in sorted(arms.keys()):
        val_en = f"{arms[k]['summary']['mean_y_late']:+.4f}"
        val_de = val_en.replace(".", ",")
        assert val_en in en_txt, f"Missing {k} mean {val_en} in PAPER_EN.md"
        assert val_de in de_txt, f"Missing {k} mean {val_de} in PAPER_DE.md"
        assert val_en in zh_txt, f"Missing {k} mean {val_en} in PAPER_ZH.md"

    for tok_en, tok_de in [
        ("CONFIRMED_REGIME_SPECIFIC", "CONFIRMED_REGIME_SPECIFIC"),
        ("+0.1269", "+0,1269"),
        ("+0.0917", "+0,0917"),
        ("0.0463", "0,0463"),
        ("0.0740", "0,0740"),
        ("960", "960"),
        ("22.08", "22,08"),
        ("10.5281/zenodo.25094650", "10.5281/zenodo.25094650"),
    ]:
        assert tok_en in en_txt, f"Missing {tok_en} in PAPER_EN.md"
        assert tok_de in de_txt, f"Missing {tok_de} in PAPER_DE.md"
        assert tok_en in zh_txt, f"Missing {tok_en} in PAPER_ZH.md"

    # 4. Verify all 9 SVGs + 3 HTMLs + 3 PDFs exist and are valid
    for lang in ("en", "de", "zh"):
        for fig in ("fig0_karyon_architecture", "fig1_trajectories_and_purging", "fig2_contrasts_and_mechanisms"):
            p_svg = pub_dir / "figures" / f"{fig}_{lang}.svg"
            assert p_svg.is_file() and p_svg.stat().st_size > 1500, f"Invalid SVG: {p_svg}"
        up = lang.upper()
        p_html = pub_dir / f"PAPER_{up}.html"
        p_pdf = pub_dir / f"PAPER_{up}.pdf"
        assert p_html.is_file() and p_html.stat().st_size > 15000, f"Invalid HTML: {p_html}"
        assert p_pdf.is_file() and p_pdf.read_bytes().startswith(b"%PDF-"), f"Invalid PDF: {p_pdf}"

    return {
        "sha256_frozen_files_verified": checked,
        "truth_table_row": recomputed["truth_table_row"],
        "verdict": recomputed["verdict"],
        "p3_delta": recomputed["primary_subcontrasts"]["P3_main_A14_gt_A13"]["mean_diff"],
        "p3_p_holm": recomputed["primary_confirmation_holm_0025"]["P3_load_purging"]["p_holm"],
        "e0_p_tost": recomputed["secondary_S1_E0_tost"]["p_tost"],
        "e0_p_t_tost_post_hoc": round(p_t_tost, 5),
        "trilingual_manuscripts_and_pdfs_verified": True,
    }


if __name__ == "__main__":
    res = verify_all()
    print(json.dumps(res, indent=2))
