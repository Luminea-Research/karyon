# Project Karyon (V5.1) — Executable Preregistration (`v0.1.0-preregistration`)

**Title:** Diploid Developmental Genetics, Emergent Functional Dominance, and Meiotic Recombination in Evolving Recurrent Neural Controllers  
**Author:** Martin Schweizer (Luminea Research — Independent AI Research, Munich, Germany)  
**Freeze Timestamp (UTC):** `2026-12-11T14:24:06Z`  
**Holdout Seed Status:** Holdout world seeds `90,001..90,100` ($k = 100$) have **never been instantiated or executed** prior to this cryptographic freeze (`SHA256SUMS.txt`).

---

## 1. Core Hypothesis and Causal Scope

Following the falsification of direct haploid subgraph splicing in Project Chiasma (`DOI: 10.5281/zenodo.25087323`), Project Karyon tests whether **meiotic segregation and homologous crossover (`2n` sexual reproduction)** outperform **apomictic mitotic cloning (`2n` asexual reproduction on the identical diploid developmental substrate)** when neural controllers develop indirectly from positionally homologous chromosomes (`C = 4` pairs $\times$ `L = 16` loci $= 64$ loci, $128$ alleles) via transcriptional regulation ($T_{\text{dev}} = 6$), Kacser–Burns dosage saturation ($h = 2, K_d = 0.5$), cooperative functional binding ($\gamma_{\text{coop}} = 2$), and receptor–ligand morphogenesis ($N_{\text{neu}} = 48$ neurons, latent rank $\le 8$).

All lifetime synaptic plasticity, active sensory cone steering, and social signaling coevolution are held disabled across all 16 arms.

---

## 2. Locked Study Scale and Blind Full-Horizon Calibration Summary

* **Locked Scale (`Tier L`):** $k = 100$ independent Holdout worlds (`90,001..90,100`) $\times$ $N_{\max} = 1,024$ organisms per world (`4` connected habitats of `256`, symmetric migration $m = 0.04$) $\times$ $G_{\text{end}} = 5,760$ generations (`12` full `480`-generation supercycles; `9.44 billion` simulated organism lifetimes across 16 arms).
* **Stage-1a Biological & Functional Dominance Validation (`12/12` passed):**
  * Homozygote phenotype discrepancy across `2n_hill`, `2n_linear`, and `1n_haploid`: `0.0` (exact IEEE-754 float32 identity).
  * Mendelian 1:2:1 segregation: $\chi^2 = 0.816$, $p = 0.665$.
  * Emergent Kacser–Burns dominance index: $\bar{h}_{\text{dom}} = 0.6605$ (`2n_linear` control: `0.5093`).
  * $F_1$ recombination load in evolved `E1` (`Gate 7`): `-0.00259` (`35x` smaller than V4's `-0.0924` static loss).
  * Beneficial reversal of functional dominance in `E2` (`Gate 10`): `0.8791` in Warm and `0.8791` in Cold on the identical heterozygote.
* **Stage-2b Blind Clonal Calibration at Full Horizon ($G = 5,760$, Pilot Worlds `10,001..10,016` — zero sexual arms touched):**
  * `A01` (`E0` static clonal, `e0_food_yield` $= 0.03$): $\bar{Y}_{\text{late}} = 0.13471 \pm 0.06929$, $\bar{N}_e = 644.9$, extinct `0/16`.
  * `A03` (`E1` combinatorial clonal): $\bar{Y}_{\text{late}} = 0.17701 \pm 0.3082$, $\bar{N}_e = 612.5$, Arena–CG correlation $r = 0.9999$, extinct `0/16`.
  * `A08` (`E2` two-axis cyclic clonal): $\bar{Y}_{\text{late}} = -0.04852 \pm 0.10702$, $\bar{N}_e = 575.5$, Arena–CG correlation $r = 0.9996$, extinct `0/16`.
  * `A13` (`E1-Load` clonal): $\bar{Y}_{\text{late}} = -0.16615 \pm 0.26489$, diploid $N_e h_d s_d = 4.932$, diploid equilibrium $n_0 = 10.6$, above $G=0$ floor: `True`.
  * **Sham-Controlled Mutational Variance & Desai–Fisher Diagnostic (`A03`):** Zero-mutation sham trajectory SD $= 0.21299$, mutated trajectory SD $= 0.21888$, variance-deconvolved true single-generation genetic fitness SD $\hat{\sigma}_{\text{gen}} = \sqrt{\sigma_{\text{mut}}^2 - \sigma_{\text{sham}}^2} = 0.05044$ (nominal raw tail $\hat{U}_b = 0.2658$, nominal $\Gamma_{\text{DF}} = 1418.88$; variance deconvolution confirms chaotic trajectory sensitivity dominates single-generation assays while genuine genetic fitness variance $\hat{\sigma}_{\text{gen}} \approx 0.0505$ drives multi-generation selection).
* **Monte-Carlo Composite Truth-Table Power Audit (`10,000` trials at $k = 100$, SESOI bottleneck $d_z = 0.35$):**
  * Empirical global null FWER (false confirmation OR false harm): `0.0388` ($\le 0.05$).
  * Single-active-pillar composite IUT power: `0.8145`.
  * At-least-one-pillar power when all active: `0.9871`.
  * Locked `E0` TOST equivalence bound: $\Delta_{\text{eq}} = \pm 0.02425$.

---

## 3. Locked 16-Arm Experimental Matrix & Decision Rule

Primary endpoint per world $w \in \{1,\dots,100\}$:
$$\bar{Y}_{\text{late}}(w) = \frac{1}{24} \sum_{m=0}^{23} Y_{\text{CG}}(w,\; 5300 + 20m)$$
evaluated across the final complete `480`-generation supercycle (`24` grid points spaced by `20` generations).

Family-wise Type-I error across all confirmations and harms is controlled at $\alpha_{\text{FWER}} \le 0.05$ by splitting into:
1. **Primary Confirmation Family ($\alpha_+ = 0.025$, Holm–Bonferroni across 3 Berger Intersection-Union Pillars):**
   * $P_1$ (`E1`): $\max\!\big(p_1(\text{A04} - \text{A03} > 0),\; p_1((\text{A04}-\text{A03}) - (\text{A02}-\text{A01}) > 0)\big)$
   * $P_2$ (`E2`): $\max\!\big(p_1(\text{A09} - \text{A08} > 0),\; p_1((\text{A09}-\text{A08}) - (\text{A02}-\text{A01}) > 0)\big)$
   * $P_3$ (`E1-Load`): $\max\!\big(p_1(\text{A14} - \text{A13} > 0),\; p_{\text{no-floor}}\big)$
2. **Primary Harm Family ($\alpha_- = 0.025$, Holm–Bonferroni across 4 one-sided harm tests):**
   * $D_0$: $\text{A02} - \text{A01} < 0$ (`E0`), $D_1$: $\text{A04} - \text{A03} < 0$ (`E1`), $D_2$: $\text{A09} - \text{A08} < 0$ (`E2`), $D_3$: $\text{A14} - \text{A13} < 0$ (`E1-Load`).

The exact 5-row ordered Truth Table (`CONFIRMED_ALL_PILLARS`, `CONFIRMED_REGIME_SPECIFIC`, `MIXED_WITH_RECOMBINATION_COST`, `REFUTED_RECOMBINATION_LOAD_DOMINATES`, `INCONCLUSIVE_NULL`) and secondary Holm family ($\alpha = 0.05$ across `S1..S7`) are locked in `karyon/statistics.py` (`SHA-256: a4bc96beafb8ec99749655bc6ddaee7298ee87fa1dfbf336e5e5edd8bd54eaac`).
