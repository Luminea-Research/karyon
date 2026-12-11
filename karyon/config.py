"""Configuration, karyotype specification, and 16-arm experimental registry for Project Karyon (V5.1)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

# Gene classes (int8)
CLS_TF = 0
CLS_LIG = 1
CLS_REC = 2
CLS_IO_IN = 3
CLS_IO_OUT = 4
CLS_PHY = 5

NUM_CHROMOSOMES = 4
LOCI_PER_CHROM = 16
TOTAL_LOCI = NUM_CHROMOSOMES * LOCI_PER_CHROM  # 64

# Continuous allele vector layout (22 float32 values per allele):
# [0..12): prom (8 TF affinities + 4 morphogen affinities)
# [12]:    basal transcription bias
# [13]:    kappa >= 0 (max product yield; 0.0 == null allele)
# [14..22): code (8D adhesion vector for LIG/REC; code[0] signed gain for TF/IO/PHY)
PROM_START = 0
PROM_END = 12
IDX_BASAL = 12
IDX_KAPPA = 13
CODE_START = 14
CODE_END = 22
FLOAT_DIM = 22

# Discrete allele vector layout (3 int8 values per allele):
# [0]: cls, [1]: addr, [2]: on (1=active, 0=silent reserve)
DISC_CLS = 0
DISC_ADDR = 1
DISC_ON = 2
DISC_DIM = 3


@dataclass(frozen=True)
class KaryonConfig:
    """Master parameter specification for Project Karyon (V5.1)."""

    # Population & spatial deme structure (4 connected habitats per world)
    n_max: int = 1024
    num_habitats: int = 4
    migration_rate: float = 0.04

    # Neural & developmental architecture
    n_neurons: int = 48
    n_tf: int = 8
    n_morphogens: int = 4
    n_inputs: int = 14
    n_outputs: int = 3
    d_code: int = 8
    t_dev: int = 6
    lambda_dev: float = 0.5
    hill_h: float = 2.0
    hill_kd: float = 0.5
    g_w: float = 1.15
    tau_w: float = 0.12
    dev_chunk_size: int = 16384

    # Founder initialization
    sigma_init: float = 0.05
    founder_kappa: float = 0.95
    founder_basal: float = 0.35

    # Meiosis & recombination modifier
    lambda_cx: float = 0.5
    modifier_mut_sigma: float = 0.04

    # Per-allele germline mutation rates (identical per allele copy across 2n and 1n)
    # 2n zygote has 128 allele copies -> expected point muts ~ 128 * 0.024 = 3.07 per zygote
    mu_prom_per_allele: float = 0.016
    mu_code_per_allele: float = 0.008
    sigma_mut: float = 0.06
    mu_null_per_allele: float = 0.00016
    mu_dup_per_allele: float = 0.00012
    mu_del_per_allele: float = 0.00008
    mu_addr_per_allele: float = 0.00004
    u1n_equal_zygote: bool = False

    # Partially recessive metabolic defect load (E1-Load, Pillar P3)
    # Target diploid regime: Ne * h_d * s_d in [2.5, 6.0], n0 = Ne * exp(-U_d / (h_d * s_d)) in [5, 20]
    mu_defect_per_allele: float = 0.00030  # U_d_2n = 128 * 0.00030 = 0.0384 per 2n zygote
    s_defect: float = 0.040
    h_defect: float = 0.25  # h_d * s_d = 0.010 -> U_d / (h_d * s_d) = 3.84 -> exp(-3.84) = 0.0215

    # Lifetime arena ecology (64 ticks, zero shared tragedy-of-the-commons)
    lifetime_ticks: int = 64
    basal_cost_per_tick: float = 0.0022
    move_cost_scale: float = 0.0008
    shield_cost_scale: float = 0.0010
    synapse_cost: float = 0.000015
    e0_food_yield: float = 0.030
    e1_chem_yield: float = 0.220
    e1_toxin_penalty: float = 0.195
    e1_beacon_yield: float = 0.260
    e1_thermal_drain: float = 0.0045
    pulse_period: int = 8

    # Two-axis incommensurable epoch periods in E2 (supercycle = lcm(160, 240) = 480)
    e2_period_axis1: int = 160
    e2_period_axis2: int = 240

    # Demography & tournament selection
    e_init: float = 0.65
    e_min_viable: float = 0.15
    f0_fertility: float = 2.80
    tournament_k: int = 3
    max_clonal_offspring: int = 4
    max_sexual_gametes: int = 8

    # Evaluation & horizon
    g_end: int = 5760  # 12 full 480-generation supercycles
    cg_interval: int = 20
    cg_late_window: int = 480
    cg_episodes: int = 8
    y_extinct_floor: float = -1.00

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ArmSpec:
    """Causal specification of each experimental arm A01..A16."""

    arm_id: str
    env_id: str          # "E0", "E1", "E2"
    dosage_mode: str     # "2n_hill", "2n_linear", "1n_haploid"
    repro_mode: str      # "apomixis", "sexual", "free_shuffle", "modifier", "anisogamous_2x"
    load_enabled: bool = False
    description: str = ""


ARM_REGISTRY: Dict[str, ArmSpec] = {
    "A01": ArmSpec("A01", "E0", "2n_hill", "apomixis", False, "Static E0 diploid apomictic reference"),
    "A02": ArmSpec("A02", "E0", "2n_hill", "sexual", False, "Static E0 diploid sexual recombination load test"),
    "A03": ArmSpec("A03", "E1", "2n_hill", "apomixis", False, "Combinatorial E1 diploid apomictic reference"),
    "A04": ArmSpec("A04", "E1", "2n_hill", "sexual", False, "Primary Pillar P1: Combinatorial E1 diploid sexual"),
    "A05": ArmSpec("A05", "E1", "2n_hill", "free_shuffle", False, "E1 unlinked habitat-wide free locus shuffle (r=0.5)"),
    "A06": ArmSpec("A06", "E1", "1n_haploid", "apomixis", False, "E1 haploid clonal control (per-allele mu matched)"),
    "A07": ArmSpec("A07", "E1", "2n_linear", "sexual", False, "E1 diploid sexual without dominance (h_dom=0.5)"),
    "A08": ArmSpec("A08", "E2", "2n_hill", "apomixis", False, "Two-axis cyclic E2 diploid apomictic reference"),
    "A09": ArmSpec("A09", "E2", "2n_hill", "sexual", False, "Primary Pillar P2: Cyclic E2 diploid sexual"),
    "A10": ArmSpec("A10", "E0", "2n_hill", "modifier", False, "Neutral E0 drift reference for p_sex modifier locus"),
    "A11": ArmSpec("A11", "E2", "1n_haploid", "apomixis", False, "Cyclic E2 haploid clonal control"),
    "A12": ArmSpec("A12", "E2", "2n_linear", "sexual", False, "Cyclic E2 diploid sexual without dominance (h_dom=0.5)"),
    "A13": ArmSpec("A13", "E1", "2n_hill", "apomixis", True, "E1-Load diploid apomictic under partially recessive load"),
    "A14": ArmSpec("A14", "E1", "2n_hill", "sexual", True, "Primary Pillar P3: E1-Load diploid sexual load purging"),
    "A15": ArmSpec("A15", "E2", "2n_hill", "modifier", False, "Endogenous evolution of p_sex modifier in cyclic E2"),
    "A16": ArmSpec("A16", "E2", "2n_hill", "anisogamous_2x", False, "Unconfounded two-fold cost of males in cyclic E2"),
}


def build_ancestral_karyotype_template() -> Tuple[Tuple[int, int, int], ...]:
    """Return deterministic 64-locus (cls, addr, on) layout across 4 chromosomes x 16 loci.

    Slots l in {3, 8, 13} on every chromosome are silent reserve slots (on=0, 12 total).
    The 52 active slots distribute gene families across all 4 chromosomes so unlinked
    assortment and intra-chromosomal linkage both operate across functional modules:
      - 8 TF (addr 0..7)
      - 10 LIG (addr 0..9)
      - 10 REC (addr 0..9)
      - 14 IO_IN (addr 0..13)
      - 6 IO_OUT (2x addr 0..2)
      - 4 PHY (2x addr 0..1)
    """
    active_genes = [
        # Chromosome 0 (13 active: 2 TF, 3 LIG, 2 REC, 4 IO_IN, 1 IO_OUT, 1 PHY)
        (CLS_TF, 0), (CLS_LIG, 0), (CLS_REC, 0),
        (CLS_IO_IN, 0), (CLS_IO_IN, 1), (CLS_IO_IN, 2), (CLS_IO_IN, 3),
        (CLS_TF, 1), (CLS_LIG, 1), (CLS_REC, 1),
        (CLS_LIG, 2), (CLS_IO_OUT, 0), (CLS_PHY, 0),
        # Chromosome 1 (13 active: 2 TF, 2 LIG, 3 REC, 4 IO_IN, 1 IO_OUT, 1 PHY)
        (CLS_TF, 2), (CLS_LIG, 3), (CLS_REC, 2),
        (CLS_IO_IN, 4), (CLS_IO_IN, 5), (CLS_IO_IN, 6), (CLS_IO_IN, 7),
        (CLS_TF, 3), (CLS_LIG, 4), (CLS_REC, 3),
        (CLS_REC, 4), (CLS_IO_OUT, 1), (CLS_PHY, 1),
        # Chromosome 2 (13 active: 2 TF, 3 LIG, 2 REC, 3 IO_IN, 2 IO_OUT, 1 PHY)
        (CLS_TF, 4), (CLS_LIG, 5), (CLS_REC, 5),
        (CLS_IO_IN, 8), (CLS_IO_IN, 9), (CLS_IO_IN, 10), (CLS_IO_OUT, 2),
        (CLS_TF, 5), (CLS_LIG, 6), (CLS_REC, 6),
        (CLS_LIG, 7), (CLS_IO_OUT, 0), (CLS_PHY, 0),
        # Chromosome 3 (13 active: 2 TF, 2 LIG, 3 REC, 3 IO_IN, 2 IO_OUT, 1 PHY)
        (CLS_TF, 6), (CLS_LIG, 8), (CLS_REC, 7),
        (CLS_IO_IN, 11), (CLS_IO_IN, 12), (CLS_IO_IN, 13), (CLS_IO_OUT, 1),
        (CLS_TF, 7), (CLS_LIG, 9), (CLS_REC, 8),
        (CLS_REC, 9), (CLS_IO_OUT, 2), (CLS_PHY, 1),
    ]
    assert len(active_genes) == 52
    silent_positions = {3, 8, 13}
    layout = []
    idx = 0
    for _c in range(NUM_CHROMOSOMES):
        for l_pos in range(LOCI_PER_CHROM):
            if l_pos in silent_positions:
                layout.append((CLS_PHY, 0, 0))
            else:
                g_cls, g_addr = active_genes[idx]
                idx += 1
                layout.append((g_cls, g_addr, 1))
    assert idx == 52 and len(layout) == TOTAL_LOCI
    return tuple(layout)


def derive_stream_seed(base_seed: int, tag: int) -> int:
    """SplitMix64-style deterministic 63-bit seed derivation preventing stream collisions."""
    z = (int(base_seed) * 0x9E3779B97F4A7C15 + int(tag) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF
    return max(1, int(z))
