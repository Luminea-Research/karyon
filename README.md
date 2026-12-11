# Project Karyon (`v0.1.0-preregistration`)

**Diploid Developmental Genetics, Emergent Functional Dominance, and Meiotic Recombination in Evolving Recurrent Neural Controllers**

* **Organization:** [Luminea Research](https://luminea-research.org) (Munich, Germany)
* **Status:** Frozen Executable Preregistration (`2026-12-11T14:24:06Z`) — Holdout world seeds `90,001..90,100` ($k = 100$) untouched.
* **Protocol & Truth Table:** See [`PREREGISTRATION.md`](PREREGISTRATION.md) and [`LOCKED_PREREGISTRATION_CONFIG.json`](LOCKED_PREREGISTRATION_CONFIG.json).
* **Cryptographic Integrity:** Verify all 13 locked files against [`SHA256SUMS.txt`](SHA256SUMS.txt).

## Quick Verification

```bash
python tests/test_stage1_validation_gates.py
python tests/test_statistics.py
```

## Holdout Reproduction (Vendor-Neutral Local CUDA or Modal Cloud)

```bash
# Local PyTorch CUDA reproduction (no cloud account required):
python scripts/run_holdout_local.py --arm A09 --k-worlds 100

# Parallel Modal A100-80GB Holdout execution:
python -m modal run scripts/modal_stage4_holdout.py
```
