"""Data-Driven Vector SVG Publication Figure Generator for Project Karyon (V5.1).

Reads exact empirical metrics, 5,760-generation trajectories, and 95% bootstrap confidence intervals from:
  - `v5/results/holdout_v5/preregistered_truth_table_verdict.json`
  - `v5/results/holdout_v5/arm_A01.json` .. `arm_A16.json`

Generates nine localized (EN / DE / ZH) academic SVG figures audited for zero text collisions or card overflows:
  1. `v5/publication/figures/fig0_karyon_architecture_{en,de,zh}.svg`
  2. `v5/publication/figures/fig1_trajectories_and_purging_{en,de,zh}.svg`
  3. `v5/publication/figures/fig2_contrasts_and_mechanisms_{en,de,zh}.svg`
"""
from __future__ import annotations

import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

V5_ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_DIR = V5_ROOT / "results" / "holdout_v5"
FIG_DIR = V5_ROOT / "publication" / "figures"

FONT_STACK = "Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans SC, Helvetica, Arial, sans-serif"


def _estimate_text_px(text: str, font_size: float, bold: bool = False) -> float:
    w = 0.0
    for ch in text:
        if ord(ch) >= 0x2E80:
            w += font_size * 1.02
        elif ch.isupper() or ch in ("M", "W", "@", "%", "Ø", "Δ", "±", "⊗", "♀", "♂", "≤", "≥"):
            w += font_size * 0.64
        elif ch in ("i", "l", "I", "1", ".", ",", ":", ";", "·", " ", "!", "|", "(", ")", "[", "]", "/", "-", "+"):
            w += font_size * 0.33
        else:
            w += font_size * 0.54
    if bold:
        w *= 1.06
    return w


def audit_svg_no_overlaps(svg_name: str, svg_xml: str) -> None:
    root = ET.fromstring(svg_xml)
    vb = [float(v) for v in root.attrib["viewBox"].split()]
    vb_w = vb[2]

    cards = []
    for el in root.iter():
        if el.tag.endswith("rect") and el.attrib.get("data-card") == "1":
            cards.append(
                (
                    float(el.attrib["x"]),
                    float(el.attrib["y"]),
                    float(el.attrib["width"]),
                    float(el.attrib["height"]),
                )
            )

    row_spans: list[tuple[float, float, float, str]] = []
    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = "".join(el.itertext()).strip()
        if not txt:
            continue
        x = float(el.attrib["x"])
        y = float(el.attrib["y"])
        fs = float(el.attrib.get("font-size", "12"))
        bold = el.attrib.get("font-weight", "") in ("600", "700", "bold")
        anchor = el.attrib.get("text-anchor", "start")
        est_w = _estimate_text_px(txt, fs, bold=bold)

        if anchor == "middle":
            x0, x1 = x - est_w / 2.0, x + est_w / 2.0
        elif anchor == "end":
            x0, x1 = x - est_w, x
        else:
            x0, x1 = x, x + est_w

        if x0 < 4 or x1 > vb_w - 4:
            raise AssertionError(f"[{svg_name}] Text '{txt}' ({x0:.1f}..{x1:.1f}) overflows viewBox width {vb_w}")

        enclosing = [
            (rx, ry, rw, rh)
            for (rx, ry, rw, rh) in cards
            if (rx - 2 <= x <= rx + rw + 2) and (ry + 4 <= y <= ry + rh + 2)
        ]
        if enclosing:
            rx, ry, rw, rh = min(enclosing, key=lambda r: r[2] * r[3])
            if x0 < rx + 4 or x1 > rx + rw - 4:
                raise AssertionError(
                    f"[{svg_name}] Text '{txt}' ({x0:.1f}..{x1:.1f}) overflows card ({rx}..{rx+rw})"
                )

        for py, px0, px1, ptxt in row_spans:
            if abs(y - py) < fs * 0.72:
                if not (x1 + 4 <= px0 or px1 + 4 <= x0):
                    raise AssertionError(
                        f"[{svg_name}] Collision at y={y}: '{ptxt}' ({px0:.1f}..{px1:.1f}) vs '{txt}' ({x0:.1f}..{x1:.1f})"
                    )
        row_spans.append((y, x0, x1, txt))


def _map_lin(val: float, vmin: float, vmax: float, p0: float, p1: float) -> float:
    return p0 + (val - vmin) / (vmax - vmin) * (p1 - p0)


def _load_arm(arm_id: str) -> dict:
    return json.loads((HOLDOUT_DIR / f"arm_{arm_id}.json").read_text(encoding="utf-8"))


def build_fig0_architecture(lang: str) -> str:
    T = {
        "en": {
            "title": "Figure 1 · Project Karyon (V5): Diploid Chromosomal Karyotype, Morphogenesis & Preregistered Matrix",
            "sub": "Preregistration DOI 10.5281/zenodo.25094650 · 16 Arms × 100 Holdout Worlds (90,001–90,100) × 1,024 Agents × 5,760 Generations",
            "c1_h": "A. Diploid Karyotype (2n: 4 × 16 = 64 Loci)",
            "c1_l1": "• Positional homology across all founders (C=4, L=16)",
            "c1_l2": "• 52 active genes: 8 TF, 10 LIG, 10 REC, 14 IN, 6 OUT, 4 PHY",
            "c1_l3": "• 12 interleaved silent slots {3, 8, 13} for tandem duplication",
            "c1_l4": "• Per allele: 3 discrete tags + 22 continuous parameters",
            "c1_l5": "• Meiosis: n_c = min(15, 1 + Poisson(0.5)) chiasmata/bivalent",
            "c2_h": "B. Gene Regulation & Receptor–Ligand Development",
            "c2_l1": "• T_dev = 6 TF-morphogen regulatory steps across 48 neurons",
            "c2_l2": "• Kacser–Burns Hill dosage: X = D² / (0.5² + D²)",
            "c2_l3": "• Cooperative binding (d²) + cis-morphogen m_env reversal",
            "c2_l4": "• Latent affinity W_tilde = g_W L Rᵀ (rank ≤ 8) + threshold τ_W",
            "c2_l5": "• Bottleneck: 1,408 haploid floats → 3,216 neural weights",
            "c3_h": "C. Four Regimes & Closed FWER ≤ 0.05 Truth Table",
            "c3_l1": "• E0 Static: TOST equivalence within ±0.02425 (A02 vs A01)",
            "c3_l2": "• E1 Combinatorial (P1): XOR + 8-tick memory + thermal wave",
            "c3_l3": "• E2 Two-Axis Cyclic (P2): T₁=160, T₂=240 (960-gen supercycle)",
            "c3_l4": "• E1-Load (P3): non-reverting defects (h_d=0.25, N_e h_d s_d≈4.9)",
            "c3_l5": "• Split FWER: α₊=0.025 (IUT P₁..P₃) + α₋=0.025 (harms D₀..D₃)",
            "foot": "Controls: 2n Apomixis (no meiosis) · 2n Linear (h_dom=0.5) · 1n Haploid (μ-matched) · Free Shuffle (r=0.5) · Modifier p_sex · 2× Male Cost",
        },
        "de": {
            "title": "Abbildung 1 · Project Karyon (V5): Diploider Karyotyp, Entwicklungs-Morphogenese & Versuchsmatrix",
            "sub": "Präregistrierung DOI 10.5281/zenodo.25094650 · 16 Arme × 100 Holdout-Welten (90.001–90.100) × 1.024 Individuen × 5.760 Generationen",
            "c1_h": "A. Diploider Karyotyp (2n: 4 × 16 = 64 Loci)",
            "c1_l1": "• Positionshomologie über alle Gründer (C=4, L=16)",
            "c1_l2": "• 52 aktive Gene: 8 TF, 10 LIG, 10 REC, 14 IN, 6 OUT, 4 PHY",
            "c1_l3": "• 12 verteilte Reserve-Slots {3, 8, 13} für Duplikationen",
            "c1_l4": "• Pro Allel: 3 diskrete Felder + 22 kontinuierliche Werte",
            "c1_l5": "• Meiose: n_c = min(15, 1 + Poisson(0,5)) Chiasmata/Paar",
            "c2_h": "B. Genregulation & Rezeptor-Ligand-Morphogenese",
            "c2_l1": "• T_dev = 6 Regulationsschritte auf 48 Gewebe-Neuronen",
            "c2_l2": "• Kacser-Burns-Hill-Dosierung: X = D² / (0,5² + D²)",
            "c2_l3": "• Kooperative Bindung (d²) + cis-Signal m_env Umkehr",
            "c2_l4": "• Latente Affinität W_tilde = g_W L Rᵀ (Rang ≤ 8) + Schwelle τ_W",
            "c2_l5": "• Kompression: 1.408 haploide Werte → 3.216 Netzparameter",
            "c3_h": "C. Vier Regime & Geschlossene FWER ≤ 0,05 Logik",
            "c3_l1": "• E0 Statisch: TOST-Äquivalenz in ±0,02425 (A02 vs A01)",
            "c3_l2": "• E1 Kombinatorik (P1): XOR + 8-Tick-Puls + Thermoband",
            "c3_l3": "• E2 Zwei-Achsen-Wechsel (P2): T₁=160, T₂=240 (Superzyklus 960)",
            "c3_l4": "• E1-Load (P3): irreversible Last (h_d=0,25, N_e h_d s_d≈4,9)",
            "c3_l5": "• Fehlerbudget: α₊=0,025 (IUT P₁..P₃) + α₋=0,025 (Schäden D₀..D₃)",
            "foot": "Kontrollen: 2n Apomixis (ohne Meiose) · 2n Linear (h_dom=0,5) · 1n Haploid (μ-gleich) · Freier Shuffle (r=0,5) · Modifier p_sex · 2× Kosten",
        },
        "zh": {
            "title": "图 1 · Project Karyon (V5)：二倍体染色体核型、发育形态发生与预注册实验矩阵",
            "sub": "预注册 DOI 10.5281/zenodo.25094650 · 16 组实验臂 × 100 个保留世界 (90,001–90,100) × 1,024 个体 × 5,760 代",
            "c1_h": "A. 二倍体染色体核型 (2n: 4 × 16 = 64 位点)",
            "c1_l1": "• 全体奠基者共享位置同源性 (C=4, L=16)",
            "c1_l2": "• 52 个活性基因：8 TF, 10 LIG, 10 REC, 14 IN, 6 OUT, 4 PHY",
            "c1_l3": "• 12 个均匀穿插静默位点 {3, 8, 13} 支持串联复制",
            "c1_l4": "• 每个等位基因含 3 个离散标签与 22 个连续参数",
            "c1_l5": "• 减数分裂：每对同源染色体 n_c = min(15, 1 + Poisson(0.5)) 交叉",
            "c2_h": "B. 基因调控与受体-配体神经发育映射",
            "c2_l1": "• 在 48 个空间神经元上执行 T_dev = 6 步转录调控",
            "c2_l2": "• Kacser–Burns 剂量饱和效应：X = D² / (0.5² + D²)",
            "c2_l3": "• 协同结合 (d²) 与顺式环境形态素 m_env 显性反转",
            "c2_l4": "• 潜在亲和矩阵 W_tilde = g_W L Rᵀ (秩 ≤ 8) 与软阈值 τ_W",
            "c2_l5": "• 基因组瓶颈压缩：1,408 单倍体参数 → 3,216 神经连接参数",
            "c3_h": "C. 四类生态机制与闭合族系误差控制 (FWER ≤ 0.05)",
            "c3_l1": "• E0 静态对照：±0.02425 范围内 TOST 等效检验 (A02 对 A01)",
            "c3_l2": "• E1 组合任务 (P1)：异或辨别 + 8 步脉冲记忆 + 热波调节",
            "c3_l3": "• E2 双轴周期切换 (P2)：T₁=160, T₂=240 (960 代超周期)",
            "c3_l4": "• E1-Load 负荷纯化 (P3)：不可逆部分隐性负荷 (h_d=0.25)",
            "c3_l5": "• 误差预算拆分：α₊=0.025 (证实 P₁..P₃) + α₋=0.025 (损害 D₀..D₃)",
            "foot": "因果对照：2n 无融合生殖 · 2n 线性共显性 (h_dom=0.5) · 1n 单倍体 · 自由洗牌 (r=0.5) · 可演化重组率 p_sex · 双倍雄性代价",
        },
    }[lang]

    e = html.escape
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 310" font-family="{FONT_STACK}">
  <rect x="0" y="0" width="1160" height="310" fill="#f8fafc" rx="10"/>
  <text x="580" y="28" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">{e(T['title'])}</text>
  <text x="580" y="48" text-anchor="middle" font-size="11.5" fill="#475569">{e(T['sub'])}</text>

  <rect data-card="1" x="18" y="64" width="364" height="198" rx="8" fill="#ffffff" stroke="#0f766e" stroke-width="1.5"/>
  <rect x="18" y="64" width="364" height="30" rx="8" fill="#ccfbf1"/>
  <text x="30" y="84" font-size="12.5" font-weight="700" fill="#134e4a">{e(T['c1_h'])}</text>
  <text x="28" y="114" font-size="10.8" fill="#1e293b">{e(T['c1_l1'])}</text>
  <text x="28" y="138" font-size="10.8" fill="#1e293b">{e(T['c1_l2'])}</text>
  <text x="28" y="162" font-size="10.8" fill="#1e293b">{e(T['c1_l3'])}</text>
  <text x="28" y="186" font-size="10.8" fill="#1e293b">{e(T['c1_l4'])}</text>
  <text x="28" y="210" font-size="10.8" fill="#1e293b">{e(T['c1_l5'])}</text>

  <rect data-card="1" x="398" y="64" width="364" height="198" rx="8" fill="#ffffff" stroke="#1d4ed8" stroke-width="1.5"/>
  <rect x="398" y="64" width="364" height="30" rx="8" fill="#dbeafe"/>
  <text x="410" y="84" font-size="12.5" font-weight="700" fill="#1e3a8a">{e(T['c2_h'])}</text>
  <text x="408" y="114" font-size="10.8" fill="#1e293b">{e(T['c2_l1'])}</text>
  <text x="408" y="138" font-size="10.8" fill="#1e293b">{e(T['c2_l2'])}</text>
  <text x="408" y="162" font-size="10.8" fill="#1e293b">{e(T['c2_l3'])}</text>
  <text x="408" y="186" font-size="10.8" fill="#1e293b">{e(T['c2_l4'])}</text>
  <text x="408" y="210" font-size="10.8" fill="#1e293b">{e(T['c2_l5'])}</text>

  <rect data-card="1" x="778" y="64" width="364" height="198" rx="8" fill="#ffffff" stroke="#7c3aed" stroke-width="1.5"/>
  <rect x="778" y="64" width="364" height="30" rx="8" fill="#ede9fe"/>
  <text x="790" y="84" font-size="12.5" font-weight="700" fill="#4c1d95">{e(T['c3_h'])}</text>
  <text x="788" y="114" font-size="10.8" fill="#1e293b">{e(T['c3_l1'])}</text>
  <text x="788" y="138" font-size="10.8" fill="#1e293b">{e(T['c3_l2'])}</text>
  <text x="788" y="162" font-size="10.8" fill="#1e293b">{e(T['c3_l3'])}</text>
  <text x="788" y="186" font-size="10.8" fill="#1e293b">{e(T['c3_l4'])}</text>
  <text x="788" y="210" font-size="10.8" fill="#1e293b">{e(T['c3_l5'])}</text>

  <rect data-card="1" x="18" y="272" width="1124" height="28" rx="6" fill="#f1f5f9" stroke="#cbd5e1"/>
  <text x="580" y="290" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">{e(T['foot'])}</text>
</svg>"""
    audit_svg_no_overlaps(f"fig0_{lang}", svg)
    return svg


def build_fig1_trajectories(lang: str) -> str:
    T = {
        "en": {
            "title": "Figure 2 · 5,760-Generation Evolutionary Trajectories & Meiotic Load Purging (k = 100 Worlds, ±1 SEM)",
            "p1_h": "A. Static E0 Equivalence & E1 Chromosomal Linkage Protection",
            "p2_h": "B. E1-Load Purging (Pillar P3: p_Holm = 2.90×10⁻⁷) & Ratchet k_min",
            "xlab": "Generation (0 – 5,760)",
            "ylab1": "Common-Garden Net Energy Y_CG",
            "ylab2": "Net Energy Y_CG (solid)  |  Scaled k_min Defects (dashed)",
            "l_a01": "A01 E0 Apomixis (+0.113)",
            "l_a02": "A02 E0 Sexual (+0.112, TOST p=0.046)",
            "l_a03": "A03 E1 Apomixis (+0.144)",
            "l_a04": "A04 E1 Sexual (+0.082)",
            "l_a05": "A05 E1 Free Shuffle (-0.010)",
            "l_a14": "A14 Load Sexual (-0.014, k_min=0.00)",
            "l_a13": "A13 Load Apomixis (-0.141, k_min=22.08)",
            "note_k": "Dashed curves: A13 k_min climbs 0 → 22.08 defects; A14 stays at 0.00 in 100/100 worlds",
        },
        "de": {
            "title": "Abbildung 2 · Evolutionsverläufe über 5.760 Generationen & Meiotische Lastreinigung (k = 100 Welten, ±1 SEM)",
            "p1_h": "A. Statische E0-Äquivalenz & Schutz durch Chromosomenkopplung (E1)",
            "p2_h": "B. E1-Load-Reinigung (Säule P3: p_Holm = 2,90×10⁻⁷) & Ratsche k_min",
            "xlab": "Generation (0 – 5.760)",
            "ylab1": "Common-Garden-Nettoenergie Y_CG",
            "ylab2": "Nettoenergie Y_CG (durchgezogen) | Skalierte Defekte k_min",
            "l_a01": "A01 E0 Apomixis (+0,113)",
            "l_a02": "A02 E0 Sexuell (+0,112, TOST p=0,046)",
            "l_a03": "A03 E1 Apomixis (+0,144)",
            "l_a04": "A04 E1 Sexuell (+0,082)",
            "l_a05": "A05 E1 Freier Shuffle (-0,010)",
            "l_a14": "A14 Load Sexuell (-0,014, k_min=0,00)",
            "l_a13": "A13 Load Apomixis (-0,141, k_min=22,08)",
            "note_k": "Gestrichelt: A13 k_min steigt 0 → 22,08 Defekte; A14 bleibt bei 0,00 in 100/100 Welten",
        },
        "zh": {
            "title": "图 2 · 5,760 代演化轨迹与减数分裂突变负荷纯化动态 (k = 100 保留世界，均值 ±1 SEM)",
            "p1_h": "A. 静态 E0 等效性与 E1 染色体连锁保护效应",
            "p2_h": "B. E1-Load 负荷纯化 (支柱 P3: p_Holm = 2.90×10⁻⁷) 与最小负荷类 k_min",
            "xlab": "演化代数 (0 – 5,760)",
            "ylab1": "同质园净代谢收益 Y_CG",
            "ylab2": "净收益 Y_CG (实线) | 缩放最小缺陷数 k_min (虚线)",
            "l_a01": "A01 E0 无融合 (+0.113)",
            "l_a02": "A02 E0 有性 (+0.112, TOST p=0.046)",
            "l_a03": "A03 E1 无融合 (+0.144)",
            "l_a04": "A04 E1 有性 (+0.082)",
            "l_a05": "A05 E1 自由洗牌 (-0.010)",
            "l_a14": "A14 负荷有性 (-0.014, k_min=0.00)",
            "l_a13": "A13 负荷无融合 (-0.141, k_min=22.08)",
            "note_k": "虚线：无融合生殖 A13 的 k_min 从 0 升至 22.08；有性生殖 A14 在 100/100 世界保持 0.00",
        },
    }[lang]

    def _traj(arm_id: str):
        tr = _load_arm(arm_id)["trajectory"]
        g = np.array([float(r["gen"]) for r in tr])
        m = np.array([float(r["mean_ycg"]) for r in tr])
        s = np.array([float(r["sd_ycg"]) / 10.0 for r in tr])  # SEM across k=100
        km = np.array([float(r["mean_k_min"]) for r in tr])
        return g, m, s, km

    def _poly_line(xs, ys, x0, x1, vmin, vmax, y0, y1) -> str:
        pts = [f"{_map_lin(gx, 0.0, 5760.0, x0, x1):.1f},{_map_lin(vy, vmin, vmax, y1, y0):.1f}" for gx, vy in zip(xs, ys)]
        return " ".join(pts)

    def _band_poly(xs, ms, ss, x0, x1, vmin, vmax, y0, y1) -> str:
        up = [f"{_map_lin(gx, 0.0, 5760.0, x0, x1):.1f},{_map_lin(min(vmax, vy+sy), vmin, vmax, y1, y0):.1f}" for gx, vy, sy in zip(xs, ms, ss)]
        dn = [f"{_map_lin(gx, 0.0, 5760.0, x0, x1):.1f},{_map_lin(max(vmin, vy-sy), vmin, vmax, y1, y0):.1f}" for gx, vy, sy in reversed(list(zip(xs, ms, ss)))]
        return " ".join(up + dn)

    e = html.escape
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 405" font-family="{FONT_STACK}">',
        '  <rect x="0" y="0" width="1120" height="405" fill="#f8fafc" rx="10"/>',
        f'  <text x="560" y="26" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">{e(T["title"])}</text>',
    ]

    # Left panel: E0 and E1 trajectories
    lx0, lx1, ly0, ly1 = 70.0, 525.0, 74.0, 322.0
    vmin1, vmax1 = -0.38, 0.24
    parts.append(f'  <rect data-card="1" x="18" y="42" width="526" height="346" rx="8" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'  <text x="281" y="62" text-anchor="middle" font-size="12.2" font-weight="700" fill="#0f172a">{e(T["p1_h"])}</text>')

    for yv in (-0.30, -0.15, 0.00, 0.15):
        py = _map_lin(yv, vmin1, vmax1, ly1, ly0)
        stroke = "#94a3b8" if abs(yv) < 1e-6 else "#e2e8f0"
        parts.append(f'  <line x1="{lx0}" y1="{py:.1f}" x2="{lx1}" y2="{py:.1f}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-6}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:+.2f}</text>')

    for gv in (0, 1920, 3840, 5760):
        px = _map_lin(float(gv), 0.0, 5760.0, lx0, lx1)
        parts.append(f'  <line x1="{px:.1f}" y1="{ly0}" x2="{px:.1f}" y2="{ly1}" stroke="#f1f5f9"/>')
        parts.append(f'  <text x="{px:.1f}" y="{ly1+15}" text-anchor="middle" font-size="10" fill="#475569">{gv}</text>')

    series_left = [
        ("A03", "#0f766e", "2.2", T["l_a03"]),
        ("A01", "#64748b", "1.8", T["l_a01"]),
        ("A02", "#2563eb", "1.8", T["l_a02"]),
        ("A04", "#d97706", "2.2", T["l_a04"]),
        ("A05", "#dc2626", "1.8", T["l_a05"]),
    ]
    for arm_id, col, sw, _lab in series_left:
        g, m, s, _ = _traj(arm_id)
        parts.append(f'  <polygon points="{_band_poly(g, m, s, lx0, lx1, vmin1, vmax1, ly0, ly1)}" fill="{col}" fill-opacity="0.13"/>')
        parts.append(f'  <polyline points="{_poly_line(g, m, lx0, lx1, vmin1, vmax1, ly0, ly1)}" fill="none" stroke="{col}" stroke-width="{sw}"/>')

    # Legend left panel (2 rows inside bottom of card)
    leg_left = [
        (32, 354, "#0f766e", T["l_a03"]),
        (205, 354, "#d97706", T["l_a04"]),
        (362, 354, "#dc2626", T["l_a05"]),
        (32, 374, "#64748b", T["l_a01"]),
        (235, 374, "#2563eb", T["l_a02"]),
    ]
    for lx_i, ly_i, col, lab in leg_left:
        parts.append(f'  <line x1="{lx_i}" y1="{ly_i-4}" x2="{lx_i+14}" y2="{ly_i-4}" stroke="{col}" stroke-width="2.4"/>')
        parts.append(f'  <text x="{lx_i+18}" y="{ly_i}" font-size="9.8" fill="#1e293b">{e(lab)}</text>')

    # Right panel: E1-Load P3 trajectories + k_min overlay
    rx0, rx1, ry0, ry1 = 622.0, 1054.0, 74.0, 314.0
    vmin2, vmax2 = -0.38, 0.12
    parts.append(f'  <rect data-card="1" x="562" y="42" width="540" height="346" rx="8" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'  <text x="832" y="62" text-anchor="middle" font-size="12.2" font-weight="700" fill="#0f172a">{e(T["p2_h"])}</text>')

    for yv in (-0.30, -0.20, -0.10, 0.00, 0.10):
        py = _map_lin(yv, vmin2, vmax2, ry1, ry0)
        stroke = "#94a3b8" if abs(yv) < 1e-6 else "#e2e8f0"
        parts.append(f'  <line x1="{rx0}" y1="{py:.1f}" x2="{rx1}" y2="{py:.1f}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-6}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:+.2f}</text>')

    # Right axis ticks for k_min (0..25 defects mapped to ry1..ry0)
    for kv in (0, 10, 20):
        pyk = _map_lin(float(kv), 0.0, 25.0, ry1, ry0)
        parts.append(f'  <text x="{rx1+6}" y="{pyk+4:.1f}" font-size="9.8" fill="#7c3aed">k={kv}</text>')

    for gv in (0, 1920, 3840, 5760):
        px = _map_lin(float(gv), 0.0, 5760.0, rx0, rx1)
        parts.append(f'  <line x1="{px:.1f}" y1="{ry0}" x2="{px:.1f}" y2="{ry1}" stroke="#f1f5f9"/>')
        parts.append(f'  <text x="{px:.1f}" y="{ry1+15}" text-anchor="middle" font-size="10" fill="#475569">{gv}</text>')

    g14, m14, s14, km14 = _traj("A14")
    g13, m13, s13, km13 = _traj("A13")
    parts.append(f'  <polygon points="{_band_poly(g14, m14, s14, rx0, rx1, vmin2, vmax2, ry0, ry1)}" fill="#0f766e" fill-opacity="0.16"/>')
    parts.append(f'  <polyline points="{_poly_line(g14, m14, rx0, rx1, vmin2, vmax2, ry0, ry1)}" fill="none" stroke="#0f766e" stroke-width="2.5"/>')
    parts.append(f'  <polygon points="{_band_poly(g13, m13, s13, rx0, rx1, vmin2, vmax2, ry0, ry1)}" fill="#dc2626" fill-opacity="0.15"/>')
    parts.append(f'  <polyline points="{_poly_line(g13, m13, rx0, rx1, vmin2, vmax2, ry0, ry1)}" fill="none" stroke="#dc2626" stroke-width="2.4"/>')

    # Overlay k_min dashed trajectories mapped onto [0..25]
    pts_k13 = " ".join(f"{_map_lin(gx, 0.0, 5760.0, rx0, rx1):.1f},{_map_lin(kv, 0.0, 25.0, ry1, ry0):.1f}" for gx, kv in zip(g13, km13))
    pts_k14 = " ".join(f"{_map_lin(gx, 0.0, 5760.0, rx0, rx1):.1f},{_map_lin(kv, 0.0, 25.0, ry1, ry0):.1f}" for gx, kv in zip(g14, km14))
    parts.append(f'  <polyline points="{pts_k13}" fill="none" stroke="#7c3aed" stroke-width="2.0" stroke-dasharray="5,4"/>')
    parts.append(f'  <polyline points="{pts_k14}" fill="none" stroke="#0284c7" stroke-width="2.0" stroke-dasharray="4,4"/>')

    parts.append(f'  <line x1="578" y1="344" x2="594" y2="344" stroke="#0f766e" stroke-width="2.5"/>')
    parts.append(f'  <text x="598" y="348" font-size="10" font-weight="600" fill="#0f172a">{e(T["l_a14"])}</text>')
    parts.append(f'  <line x1="836" y1="344" x2="852" y2="344" stroke="#dc2626" stroke-width="2.5"/>')
    parts.append(f'  <text x="856" y="348" font-size="10" font-weight="600" fill="#0f172a">{e(T["l_a13"])}</text>')
    parts.append(f'  <text x="832" y="372" text-anchor="middle" font-size="9.8" fill="#4c1d95">{e(T["note_k"])}</text>')

    parts.append("</svg>")
    svg = "\n".join(parts)
    audit_svg_no_overlaps(f"fig1_{lang}", svg)
    return svg


def build_fig2_contrasts_and_memory(lang: str) -> str:
    verdict = json.loads((HOLDOUT_DIR / "preregistered_truth_table_verdict.json").read_text(encoding="utf-8"))
    a08_cr = _load_arm("A08")["counter_regime_assay_g_end"]
    a09_cr = _load_arm("A09")["counter_regime_assay_g_end"]

    T = {
        "en": {
            "title": "Figure 3 · Paired Effect Forest Plot (95% Bootstrap CI) & E2 Counter-Regime Latent Memory Assay",
            "p1_h": "A. Primary & Secondary Paired Contrasts (k = 100 Worlds)",
            "p2_h": "B. E2 Four-Regime Memory Assay at G = 5,760 (±1 SEM)",
            "r_e0": "E0 Static (A02−A01, TOST)",
            "r_p1": "P1 Combinatorial (A04−A03)",
            "r_p2": "P2 Cyclic 2-Axis (A09−A08)",
            "r_p3": "P3 Load Purging (A14−A13)*",
            "r_s2": "S2 Linkage vs Shuffle (A04−A05)*",
            "r_s3": "S3 Dominance E1 (A04−A07)",
            "r_s4": "S4 Dominance E2 (A09−A12)",
            "r_s5": "S5b 2n Sex vs 1n E2 (A09−A11)*",
            "leg_a09": "A09 2n Sexual (Meiosis)",
            "leg_a08": "A08 2n Apomixis (Clonal)",
            "sub_cr": "R_mm active at G=5,760; R_pp, R_pm, R_mp are inactive counter-regimes",
            "foot": "*Significant after Holm correction (P3: +0.1269, p_Holm=2.90e-7; S2: +0.0917, p_Holm=0.0142; E0 W-TOST p=0.046, t-TOST p=0.074)",
        },
        "de": {
            "title": "Abbildung 3 · Gepaarte Effektstärken (95-%-Bootstrap-KI) & E2-Gegenregime-Gedächtnistest",
            "p1_h": "A. Primäre & Sekundäre Gepaarte Kontraste (k = 100 Welten)",
            "p2_h": "B. E2-Vier-Regime-Speichertest bei G = 5.760 (±1 SEM)",
            "r_e0": "E0 Statisch (A02−A01, TOST)",
            "r_p1": "P1 Kombinatorik (A04−A03)",
            "r_p2": "P2 Zyklisch 2-Achsen (A09−A08)",
            "r_p3": "P3 Lastreinigung (A14−A13)*",
            "r_s2": "S2 Kopplung vs Shuffle (A04−A05)*",
            "r_s3": "S3 Dominanz E1 (A04−A07)",
            "r_s4": "S4 Dominanz E2 (A09−A12)",
            "r_s5": "S5b 2n Sex vs 1n E2 (A09−A11)*",
            "leg_a09": "A09 2n Sexuell (Meiose)",
            "leg_a08": "A08 2n Apomixis (Klonal)",
            "sub_cr": "R_mm bei G=5.760 aktiv; R_pp, R_pm, R_mp sind inaktive Gegen-Regime",
            "foot": "*Signifikant nach Holm-Korrektur (P3: +0,1269, p_Holm=2,90e-7; S2: +0,0917, p_Holm=0,0142; E0 W-TOST p=0,046, t-TOST p=0,074)",
        },
        "zh": {
            "title": "图 3 · 配对效应森林图 (95% 自助法置信区间) 与 E2 反相环境潜在遗传记忆测试",
            "p1_h": "A. 主要与次要配对对比效应 (k = 100 保留世界)",
            "p2_h": "B. G = 5,760 时 E2 四类环境组合记忆测试 (±1 SEM)",
            "r_e0": "E0 静态对照 (A02−A01, TOST)",
            "r_p1": "P1 组合适应 (A04−A03)",
            "r_p2": "P2 双轴周期 (A09−A08)",
            "r_p3": "P3 负荷纯化 (A14−A13)*",
            "r_s2": "S2 连锁对自由洗牌 (A04−A05)*",
            "r_s3": "S3 显性效应 E1 (A04−A07)",
            "r_s4": "S4 显性效应 E2 (A09−A12)",
            "r_s5": "S5b 2n有性对1n E2 (A09−A11)*",
            "leg_a09": "A09 2n 有性生殖 (减数分裂)",
            "leg_a08": "A08 2n 无融合生殖 (克隆)",
            "sub_cr": "G=5,760 时 R_mm 为当前激活态；R_pp, R_pm, R_mp 为非激活反相环境",
            "foot": "*经 Holm 族系校正后显著 (P3: +0.1269, p_Holm=2.90e-7; S2: +0.0917, p_Holm=0.0142; E0 W-TOST p=0.046, t-TOST p=0.074)",
        },
    }[lang]

    ps = verdict["primary_subcontrasts"]
    sc = verdict["secondary_holm_005"]
    rows = [
        (T["r_p3"], ps["P3_main_A14_gt_A13"], "#0f766e"),
        (T["r_s2"], sc["S2_linkage_vs_free_shuffle_E1"], "#0284c7"),
        (T["r_e0"], ps["D0_E0_A02_lt_A01"], "#2563eb"),
        (T["r_s3"], sc["S3_dominance_contribution_E1"], "#64748b"),
        (T["r_s4"], sc["S4_dominance_contribution_E2"], "#64748b"),
        (T["r_p2"], ps["P2_main_A09_gt_A08"], "#64748b"),
        (T["r_p1"], ps["P1_main_A04_gt_A03"], "#d97706"),
        (T["r_s5"], sc["S5b_diploid_sex_vs_haploid_E2"], "#dc2626"),
    ]

    e = html.escape
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 395" font-family="{FONT_STACK}">',
        '  <rect x="0" y="0" width="1120" height="395" fill="#f8fafc" rx="10"/>',
        f'  <text x="560" y="26" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">{e(T["title"])}</text>',
    ]

    # Left card: Forest plot
    parts.append('  <rect data-card="1" x="18" y="42" width="600" height="308" rx="8" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'  <text x="318" y="62" text-anchor="middle" font-size="12.2" font-weight="700" fill="#0f172a">{e(T["p1_h"])}</text>')

    fx0, fx1 = 238.0, 520.0
    fmin, fmax = -0.18, 0.20
    zero_x = _map_lin(0.0, fmin, fmax, fx0, fx1)
    # Shaded TOST equivalence band [-0.02425, +0.02425]
    eq_l = _map_lin(-0.02425, fmin, fmax, fx0, fx1)
    eq_r = _map_lin(0.02425, fmin, fmax, fx0, fx1)
    parts.append(f'  <rect x="{eq_l:.1f}" y="76" width="{eq_r-eq_l:.1f}" height="236" fill="#dbeafe" fill-opacity="0.55"/>')
    parts.append(f'  <line x1="{zero_x:.1f}" y1="76" x2="{zero_x:.1f}" y2="312" stroke="#475569" stroke-width="1.3" stroke-dasharray="4,3"/>')

    for xv in (-0.15, -0.05, 0.00, 0.05, 0.15):
        px = _map_lin(xv, fmin, fmax, fx0, fx1)
        parts.append(f'  <text x="{px:.1f}" y="330" text-anchor="middle" font-size="9.8" fill="#475569">{xv:+.2f}</text>')

    for idx, (label, st, col) in enumerate(rows):
        ry = 94.0 + idx * 28.0
        md = float(st["mean_diff"])
        cl = max(fmin, float(st["ci95_low"]))
        ch = min(fmax, float(st["ci95_high"]))
        xm = _map_lin(md, fmin, fmax, fx0, fx1)
        xl = _map_lin(cl, fmin, fmax, fx0, fx1)
        xh = _map_lin(ch, fmin, fmax, fx0, fx1)
        parts.append(f'  <text x="230" y="{ry+4:.1f}" text-anchor="end" font-size="10.2" fill="#1e293b">{e(label)}</text>')
        parts.append(f'  <line x1="{xl:.1f}" y1="{ry:.1f}" x2="{xh:.1f}" y2="{ry:.1f}" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'  <circle cx="{xm:.1f}" cy="{ry:.1f}" r="4.2" fill="{col}"/>')
        parts.append(f'  <text x="528" y="{ry+4:.1f}" font-size="10" font-weight="600" fill="{col}">{md:+.4f}</text>')

    # Right card: E2 4-regime memory bar chart
    parts.append('  <rect data-card="1" x="634" y="42" width="468" height="308" rx="8" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'  <text x="868" y="62" text-anchor="middle" font-size="12.2" font-weight="700" fill="#0f172a">{e(T["p2_h"])}</text>')
    parts.append(f'  <text x="868" y="79" text-anchor="middle" font-size="9.8" fill="#475569">{e(T["sub_cr"])}</text>')

    bx0, bx1, by0, by1 = 688.0, 1080.0, 96.0, 294.0
    bmin, bmax = -0.24, 0.05
    y_zero = _map_lin(0.0, bmin, bmax, by1, by0)
    for yv in (-0.20, -0.15, -0.10, -0.05, 0.00):
        py = _map_lin(yv, bmin, bmax, by1, by0)
        st_col = "#64748b" if abs(yv) < 1e-6 else "#e2e8f0"
        parts.append(f'  <line x1="{bx0}" y1="{py:.1f}" x2="{bx1}" y2="{py:.1f}" stroke="{st_col}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0-6}" y="{py+4:.1f}" text-anchor="end" font-size="9.8" fill="#475569">{yv:+.2f}</text>')

    reg_keys = ["R_pp", "R_pm", "R_mp", "R_mm"]
    for r_i, rk in enumerate(reg_keys):
        cx = 738.0 + r_i * 92.0
        v09 = float(a09_cr[rk]["mean_ycg"])
        s09 = float(a09_cr[rk]["sd_ycg"]) / 10.0
        v08 = float(a08_cr[rk]["mean_ycg"])
        s08 = float(a08_cr[rk]["sd_ycg"]) / 10.0

        for off, val, sem, col in [(-15.0, v09, s09, "#0f766e"), (15.0, v08, s08, "#dc2626")]:
            yv = _map_lin(val, bmin, bmax, by1, by0)
            top = min(y_zero, yv)
            h_bar = max(1.5, abs(yv - y_zero))
            parts.append(f'  <rect x="{cx+off-12:.1f}" y="{top:.1f}" width="24" height="{h_bar:.1f}" fill="{col}" fill-opacity="0.85" rx="2"/>')
            e_top = _map_lin(min(bmax, val + sem), bmin, bmax, by1, by0)
            e_bot = _map_lin(max(bmin, val - sem), bmin, bmax, by1, by0)
            parts.append(f'  <line x1="{cx+off:.1f}" y1="{e_top:.1f}" x2="{cx+off:.1f}" y2="{e_bot:.1f}" stroke="#0f172a" stroke-width="1.3"/>')

        parts.append(f'  <text x="{cx:.1f}" y="312" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b">{rk}</text>')

    parts.append('  <rect x="696" y="326" width="12" height="10" fill="#0f766e" rx="2"/>')
    parts.append(f'  <text x="713" y="335" font-size="10" fill="#1e293b">{e(T["leg_a09"])}</text>')
    parts.append('  <rect x="886" y="326" width="12" height="10" fill="#dc2626" rx="2"/>')
    parts.append(f'  <text x="903" y="335" font-size="10" fill="#1e293b">{e(T["leg_a08"])}</text>')

    parts.append('  <rect data-card="1" x="18" y="358" width="1084" height="26" rx="6" fill="#f1f5f9" stroke="#cbd5e1"/>')
    parts.append(f'  <text x="560" y="375" text-anchor="middle" font-size="10.4" font-weight="600" fill="#334155">{e(T["foot"])}</text>')
    parts.append("</svg>")
    svg = "\n".join(parts)
    audit_svg_no_overlaps(f"fig2_{lang}", svg)
    return svg


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "de", "zh"):
        f0 = FIG_DIR / f"fig0_karyon_architecture_{lang}.svg"
        f1 = FIG_DIR / f"fig1_trajectories_and_purging_{lang}.svg"
        f2 = FIG_DIR / f"fig2_contrasts_and_mechanisms_{lang}.svg"
        f0.write_text(build_fig0_architecture(lang), encoding="utf-8")
        f1.write_text(build_fig1_trajectories(lang), encoding="utf-8")
        f2.write_text(build_fig2_contrasts_and_memory(lang), encoding="utf-8")
        print(f"[PASS] Generated & pixel-collision-audited 3 SVGs for '{lang}'")


if __name__ == "__main__":
    main()
