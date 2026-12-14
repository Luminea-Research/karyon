# Project Karyon (`v1.0.0`)

**Diploid Developmental Genetics, Emergent Functional Dominance, and Meiotic Recombination in Evolving Recurrent Neural Controllers**

* **Author:** Martin Schweizer — [Luminea Research](https://luminea-research.org) (Independent AI Research, Munich, Germany)
* **Preregistration (Frozen Prior to Holdout):** `v0.1.0-preregistration` ([`10.5281/zenodo.25094650`](https://doi.org/10.5281/zenodo.25094650); Concept DOI [`10.5281/zenodo.25094649`](https://doi.org/10.5281/zenodo.25094649))
* **Scale:** `16` preregistered arms × `100` Holdout worlds (`90,001..90,100`) × `1,024` organisms × `5,760` generations ($9.44 \times 10^9$ simulated organism lifetimes)
* **Locked Verdict:** **Truth-Table Row 2 (`CONFIRMED_REGIME_SPECIFIC`)** — Pillar $P_3$ confirmed (`+0.1269`, $d_z = +0.5289$, $p_{\text{Holm}} = 2.90 \times 10^{-7}$, $k_{\min} = 0.00$ across `100/100` worlds vs. `22.08` in apomixis), `0/4` Holm-significant harms (nominal negative trend in static `E1`: $-0.0621$, $p_{\text{Holm}} = 0.0504$), static `E0` marginally equivalent under preregistered Wilcoxon-TOST ($p = 0.0463$, parametric paired $t$-TOST $p = 0.0740$).

## Publications (Trilingual Print-Ready PDFs)

* **English:** [`publication/PAPER_EN.pdf`](publication/PAPER_EN.pdf) ([Markdown](publication/PAPER_EN.md))
* **Deutsch:** [`publication/PAPER_DE.pdf`](publication/PAPER_DE.pdf) ([Markdown](publication/PAPER_DE.md))
* **中文:** [`publication/PAPER_ZH.pdf`](publication/PAPER_ZH.pdf) ([Markdown](publication/PAPER_ZH.md))

## Independent Verification (`< 2 s` on CPU)

All `13` frozen simulation and configuration files in [`SHA256SUMS.txt`](SHA256SUMS.txt) remain bit-identical to `v0.1.0-preregistration` (`10.5281/zenodo.25094650`). Verify cryptographic hashes, recompute the full preregistered Truth Table and post-hoc $t$-TOST diagnostics from raw `results/holdout_v5/arm_A01..A16.json`, and audit all three manuscripts:

```bash
python tools/verify_v5_paper_results.py
python tests/test_stage1_validation_gates.py
python tests/test_statistics.py
```

## Holdout Reproduction (Vendor-Neutral Local CUDA or Modal Cloud)

```bash
# Local PyTorch CUDA reproduction (no cloud account required):
python scripts/run_holdout_local.py --arm A14 --k-worlds 100

# Parallel Modal A100-80GB Holdout execution:
python -m modal run scripts/modal_stage4_holdout.py
```
