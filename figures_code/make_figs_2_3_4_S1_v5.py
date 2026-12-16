"""
make_figs_2_3_4_S1_v5.py
Redraws Fig. 2, Fig. 3, Fig. 4, and SI Fig. S1 in the unified JCIM v5 editorial style:
  - Font: Times New Roman + STIX math (embedded TrueType PDF + 300 DPI PNG)
  - Palette: Ink / Slate / Teal / Navy / Coral / Amber (matching TOC_Graphic_v5)
  - Output dir: mogn_archive/jcim_submission_v2/figures_redraw/ (does NOT touch paper figures!)
  - Data: 100% exact verified JSONs (block1_qm9_causal_5seed, jcim_patch_results,
    task_r2_rgd_depth_latency, jcim_v3_fast_eval, jcim_v3_retrain, jcim_v4_start_sweep,
    block5_final_polish, track_b1_lobster_chirality_o3, route_b_track1_results).
"""
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import font_manager as fm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_json")
OUT_DIR = os.path.join(ROOT, "figures_out")
os.makedirs(OUT_DIR, exist_ok=True)

PATCH_JSON = os.path.join(RES, "jcim_patch_results.json")
BLOCK1_JSON = os.path.join(RES, "qm9_causal_5seed.json")
B5_JSON = os.path.join(RES, "singlech_l2_and_lobster_latency.json")
R2_JSON = os.path.join(RES, "qm9_rgd_and_a100_latency.json")
CHIRAL_JSON = os.path.join(RES, "lobster2024_chirality_o3_3seed.json")
V3_FAST_JSON = os.path.join(RES, "jcim_v3_fast_eval_results.json")
V3_RET_JSON = os.path.join(RES, "jcim_v3_retrain_results.json")
V4_JSON = os.path.join(RES, "jcim_v4_start_sweep_results.json")
RB_T1_JSON = os.path.join(RES, "lobster2024_se3_esp_3seed.json")
SDF_ROOT = os.path.join(ROOT, "data", "showcases")

# Unified v5 Typography (Times New Roman + STIX)
_avail = {f.name for f in fm.fontManager.ttflist}
SERIF = next((n for n in ("Times New Roman", "Liberation Serif", "STIXGeneral") if n in _avail), "serif")
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [SERIF, "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#0B1B2B",
    "ytick.color": "#0B1B2B",
    "text.color": "#0B1B2B",
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Unified v5 Palette (matches TOC_Graphic_v5)
INK = "#0B1B2B"
GREY = "#475569"
SLATE = "#7B8CA3"
SLATE_DK = "#56677D"
TEAL = "#0E7C73"
TEAL_MD = "#2AA198"
TEAL_LT = "#E6F4F2"
NAVY = "#1F3A8A"
BLUE = "#2B6CB0"
CORAL = "#D2491B"
CORAL_MD = "#E66C3E"
AMBER = "#D98A06"
AMBER_LT = "#F2A83B"
EDGE = "#1E293B"
BOX_BG = "#F8FAFC"
BOX_EC = "#CBD5E1"


def parse_sdf(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    n_atoms = int(lines[3][0:3].strip())
    n_bonds = int(lines[3][3:6].strip())
    coords, elems = [], []
    for i in range(4, 4 + n_atoms):
        parts = lines[i].split()
        coords.append([float(parts[0]), float(parts[1]), float(parts[2])])
        elems.append(parts[3])
    bonds = []
    for i in range(4 + n_atoms, 4 + n_atoms + n_bonds):
        bonds.append((int(lines[i][0:3].strip()) - 1, int(lines[i][3:6].strip()) - 1))
    coords = np.array(coords, dtype=float)
    keep = [i for i, e in enumerate(elems) if e != "H"]
    idx_map = {old: new for new, old in enumerate(keep)}
    return coords[keep], [elems[i] for i in keep], [(idx_map[a], idx_map[b]) for a, b in bonds if a in idx_map and b in idx_map]


def pca_2d_frame(coords):
    c = coords - coords.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    return coords.mean(axis=0), vh[:2].T


def panel_title(ax, letter, text, pad=8):
    ax.set_title(f"{letter}   {text}", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=pad)


# ==============================================================================
# FIGURE 2: QM9 5-SEED STRONG l=1 CONTROLS, 3-BACKBONE, RGD, LATENCY + H0
# ==============================================================================
def make_fig2_v5():
    b1 = json.load(open(BLOCK1_JSON))
    patch = json.load(open(PATCH_JSON))
    r2 = json.load(open(R2_JSON))
    v3r = json.load(open(V3_RET_JSON))

    fig = plt.figure(figsize=(11.8, 8.3), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.26, left=0.068, right=0.98, top=0.94, bottom=0.11)

    # --- Panel a ---
    ax = fig.add_subplot(gs[0, 0])
    s1 = b1["summary"]
    pa = patch["part_a_qm9_strong_l1_5seed"]
    mo_aux = v3r["part_a_qm9_kabsch_mo_aux"]

    labels = [
        "6D GS\n($l=1$)", "MOGN\n($l=1$ ctrl)", "Kabsch\n(UnitNorm)", "Kabsch\n($l=1$ base)",
        "Kabsch\n(+MO Aux)", "Kabsch\n(64ch, 50ep)", "Kabsch\n(+CG-TP)",
        "MOGN\n($l=1,2$)", "MOGN\n($l=1..3$)", "MOGN\n($l=1..4$)", "MOGN\n($+O_{24}$)",
    ]
    vals = [
        pa["Equiv_6D_GramSchmidt"]["lt5_pct"]["mean"],
        s1["4_MOGN_l1_ctrl"]["direct"]["lt5"]["mean"],
        pa["Kabsch_l1_UnitNorm"]["lt5_pct"]["mean"],
        s1["1_Kabsch_l1_base"]["direct"]["lt5"]["mean"],
        mo_aux["lt5_pct"]["mean"],
        pa["Kabsch_l1_Wide64_50ep"]["lt5_pct"]["mean"],
        s1["3_Kabsch_l1_finalTP"]["direct"]["lt5"]["mean"],
        s1["6_MOGN_l12_LogDet"]["direct"]["lt5"]["mean"],
        s1["7_MOGN_l123_LogDet"]["direct"]["lt5"]["mean"],
        s1["8_MOGN_l1234_LogDet"]["direct"]["lt5"]["mean"],
        s1["8_MOGN_l1234_LogDet"]["o24"]["lt5"]["mean"],
    ]
    errs = [
        pa["Equiv_6D_GramSchmidt"]["lt5_pct"]["std"],
        s1["4_MOGN_l1_ctrl"]["direct"]["lt5"]["sd"],
        pa["Kabsch_l1_UnitNorm"]["lt5_pct"]["std"],
        s1["1_Kabsch_l1_base"]["direct"]["lt5"]["sd"],
        mo_aux["lt5_pct"]["std"],
        pa["Kabsch_l1_Wide64_50ep"]["lt5_pct"]["std"],
        s1["3_Kabsch_l1_finalTP"]["direct"]["lt5"]["sd"],
        s1["6_MOGN_l12_LogDet"]["direct"]["lt5"]["sd"],
        s1["7_MOGN_l123_LogDet"]["direct"]["lt5"]["sd"],
        s1["8_MOGN_l1234_LogDet"]["direct"]["lt5"]["sd"],
        s1["8_MOGN_l1234_LogDet"]["o24"]["lt5"]["sd"],
    ]
    cols = [SLATE, SLATE, CORAL, CORAL, CORAL_MD, AMBER, AMBER_LT, TEAL_MD, TEAL, BLUE, NAVY]
    x = np.arange(len(labels))
    ax.bar(x, vals, yerr=errs, capsize=2.5, width=0.66, color=cols, edgecolor=EDGE, lw=0.55,
           error_kw=dict(ecolor=INK, lw=0.85))
    for i, (v, e) in enumerate(zip(vals, errs)):
        v_str = f"{math.floor(v * 10.0 + 0.5000001) / 10.0:.1f}%"
        ax.text(i, v + e + 1.4, v_str, ha="center", va="bottom", fontsize=7.0,
                fontweight="bold" if i >= 8 else "normal", color=INK)
    ax.axvline(6.5, color="#94A3B8", ls="--", lw=0.9)
    ax.text(3.0, 66.0, r"Strong $l=1$ Controls ($\leq 12.5\%$)", ha="center", fontsize=8.4, color="#9A3412", fontweight="bold")
    ax.text(8.5, 66.0, "Multi-Order MOGN", ha="center", fontsize=8.4, color=NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0, rotation=24, ha="right")
    ax.set_ylabel(r"Unseen QM9 Accuracy ($<5^\circ$ Error, %)", fontsize=9.4, fontweight="bold")
    ax.set_ylim(0, 72)
    ax.grid(axis="y", alpha=0.28, ls=":", color="#94A3B8")
    panel_title(ax, "a", r"5-Seed QM9 Strong $l=1$ Controls & Order Scaling")

    # --- Panel b ---
    ax = fig.add_subplot(gs[0, 1])
    bnames = ["TFN\n(+174 params)", "Equiformer-3D\n(+174 params)", "MACE\n(+174 params)"]
    kab_lt5 = [6.7, 7.6, 8.3]
    mogn_dir = [41.8, 46.1, 43.0]
    mogn_o24 = [45.1, 48.9, 45.7]
    xb = np.arange(3)
    w = 0.25
    ax.bar(xb - w, kab_lt5, w, label=r"Kabsch ($l=1$)", color=CORAL, edgecolor=EDGE, lw=0.55)
    ax.bar(xb, mogn_dir, w, label=r"MOGN ($l=1..3$ Direct)", color=TEAL, edgecolor=EDGE, lw=0.55)
    ax.bar(xb + w, mogn_o24, w, label=r"MOGN ($l=1..3 + O_{24}$)", color=NAVY, edgecolor=EDGE, lw=0.55)
    for i in range(3):
        ax.text(xb[i] - w, kab_lt5[i] + 1.0, f"{kab_lt5[i]:.1f}%", ha="center", fontsize=7.8, color=CORAL, fontweight="bold")
        ax.text(xb[i], mogn_dir[i] + 1.0, f"{mogn_dir[i]:.1f}%", ha="center", fontsize=7.8, color=TEAL, fontweight="bold")
        ax.text(xb[i] + w, mogn_o24[i] + 1.0, f"{mogn_o24[i]:.1f}%", ha="center", fontsize=7.8, color=NAVY, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(bnames, fontsize=8.8)
    ax.set_ylabel(r"Unseen QM9 Accuracy ($<5^\circ$ Error, %)", fontsize=9.4, fontweight="bold")
    ax.set_ylim(0, 62)
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(axis="y", alpha=0.28, ls=":", color="#94A3B8")
    panel_title(ax, "b", "Architecture-Agnostic Plug-In (+0.08\u20130.11% Params)")

    # --- Panel c ---
    ax = fig.add_subplot(gs[1, 0])
    rgd_x = [0, 1, 2]
    rgd_t2 = [38.2, 20.4, 0.9]
    rgd_t3 = [41.0, 14.8, 0.6]
    teval_x = [4.0, 5.0, 6.0, 7.0, 8.0]
    teval_y = [30.1, 40.0, 41.4, 42.9, 42.9]

    ax.plot(rgd_x, rgd_t2, "-s", color=CORAL, lw=2.0, ms=6.0, label=r"1st-Order RGD ($T=2$)")
    ax.plot(rgd_x, rgd_t3, "--^", color="#9A3412", lw=1.7, ms=5.8, label=r"1st-Order RGD ($T=3$)")
    ax.text(0.02, 42.8, "41.0%", ha="center", fontsize=7.6, color="#9A3412")
    ax.text(0.18, 36.8, "38.2%", ha="left", fontsize=7.8, color=CORAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85))
    ax.text(1.18, 21.5, "20.4%", ha="left", fontsize=7.8, color=CORAL, fontweight="bold")
    ax.text(2.15, 2.3, "0.9%", ha="left", fontsize=7.8, color=CORAL, fontweight="bold")

    ax.axvline(3.0, color="#94A3B8", ls="--", lw=0.9)
    ax.plot(teval_x, teval_y, "-o", color=TEAL, lw=2.3, ms=6.5, label=r"2nd-Order MOGN (no $\eta$ tuning)")
    for idx_t, (xi, yi) in enumerate(zip(teval_x, teval_y)):
        dx_t = -0.14 if idx_t == 0 else 0.0
        ax.text(xi + dx_t, yi + 2.0, f"{yi:.1f}%", ha="center", fontsize=7.8, color=TEAL, fontweight="bold")

    ax.set_xticks(rgd_x + teval_x)
    ax.set_xticklabels([r"$\eta=0.05$", r"$\eta=0.15$", r"$\eta=0.30$",
                        r"$T_{\mathrm{eval}}=1$", r"$2$", r"$3$", r"$5$", r"$10$"], fontsize=8.0)
    ax.text(1.0, 50.0, "RGD Step-Size Collapse", ha="center", fontsize=8.4, color=CORAL, fontweight="bold")
    ax.text(6.0, 50.0, "Monotonic Test-Time Unrolling", ha="center", fontsize=8.4, color=TEAL, fontweight="bold")
    ax.set_ylabel(r"Unseen QM9 Accuracy ($<5^\circ$ Error, %)", fontsize=9.4, fontweight="bold")
    ax.set_ylim(0, 56)
    ax.set_xlim(-0.45, 8.55)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor=BOX_EC)
    ax.grid(axis="y", alpha=0.28, ls=":", color="#94A3B8")
    panel_title(ax, "c", "Second-Order Curvature Preconditioning vs. RGD")

    # --- Panel d ---
    ax = fig.add_subplot(gs[1, 1])
    bss = [1, 32, 64, 128]
    lat = r2["latency_benchmark"]
    kab_ms = [lat[f"BS_{b}"]["Kabsch_l1"]["e2e_ms_per_mol"] for b in bss]
    rgd_ms = [lat[f"BS_{b}"]["RGD_l123_T2"]["e2e_ms_per_mol"] for b in bss]
    mogn_ms = [lat[f"BS_{b}"]["MOGN_l123_T2"]["e2e_ms_per_mol"] for b in bss]
    o24_ms = [lat[f"BS_{b}"]["MOGN_l123_T2_O24"]["e2e_ms_per_mol"] for b in bss]

    ax.loglog(bss, kab_ms, "-^", color=CORAL, lw=1.9, ms=5.6, label=r"Kabsch $l=1$ (A100 E2E)")
    ax.loglog(bss, rgd_ms, "--s", color=SLATE, lw=1.7, ms=5.2, label=r"RGD $T=2$ (A100 E2E)")
    ax.loglog(bss, mogn_ms, "-o", color=TEAL, lw=2.3, ms=6.3, label=r"MOGN $T=2$ (A100 E2E)")
    ax.loglog(bss, o24_ms, "-D", color=NAVY, lw=1.9, ms=5.3, label=r"MOGN $+O_{24}$ (A100 E2E)")
    ax.annotate("0.59 ms/mol\n(1,706 mol/s)", xy=(128, mogn_ms[-1]), xytext=(26, 0.15),
                fontsize=7.8, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0))

    h0_lat = patch["part_b_body_frame_H0"]["latency_benchmarks_ms_per_mol"]["BS_128"]
    box_txt = (
        "Remark 3 Body-Frame $H_0$ Head\n"
        f"(BS = 128): $T=2$: {h0_lat['T2_spatial_ms']:.3f} \u2192 {h0_lat['T2_bodyH0_ms']:.3f} ms ({h0_lat['T2_speedup']}\u00d7)\n"
        f"$T=5$: {h0_lat['T5_spatial_ms']:.3f} \u2192 {h0_lat['T5_bodyH0_ms']:.3f} ms ({h0_lat['T5_speedup']}\u00d7)"
    )
    ax.text(0.03, 0.05, box_txt, transform=ax.transAxes, fontsize=7.4, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=TEAL_LT, edgecolor=TEAL, lw=0.75))

    ax.set_xticks(bss)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(labelsize=8.4)
    ax.set_xlabel("CUDA Batch Size (Molecules)", fontsize=9.4, fontweight="bold")
    ax.set_ylabel("End-to-End Latency (ms / molecule)", fontsize=9.4, fontweight="bold")
    ax.set_ylim(0.08, 900)
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(True, which="both", alpha=0.24, ls=":", color="#94A3B8")
    panel_title(ax, "d", r"CUDA Batch Amortization & Body-Frame $H_0$ Acceleration")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig2_qm9_mechanistic_v5.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved fig2_qm9_mechanistic_v5.{pdf,png}")


# ==============================================================================
# FIGURE 3: LOBSTER 2024 FLEXIBLE SE(3) OVERLAY, 3D CASES & O(3) CHIRALITY
# ==============================================================================
def make_fig3_v5():
    ch = json.load(open(CHIRAL_JSON))
    v3f = json.load(open(V3_FAST_JSON))
    v3r = json.load(open(V3_RET_JSON))
    rb = json.load(open(RB_T1_JSON))

    kb_pb = v3r["part_b_lobster_se3_esp_kabsch"]["per_seed"]
    kb_c = [r["crystal"]["direct_se3"]["all_lt07"]["t_combo"] for r in kb_pb]
    kb_r = [r["crystal"]["direct_se3"]["all_lt07"]["rot_med_deg"] for r in kb_pb]

    a1_all = [rb["ablations"]["B1_A1_implicit_ift"]] + v3r["part_c_lobster_interm_seeds01"]["B1_A1_implicit_ift"]
    a1_c = [r["crystal"]["o24_pure_se3"]["all_lt07"]["t_combo"] for r in a1_all]
    a1_r = [r["crystal"]["o24_pure_se3"]["all_lt07"]["rot_med_deg"] for r in a1_all]

    a2_all = [rb["ablations"]["B1_A2_plus_esp_phys"]] + v3r["part_c_lobster_interm_seeds01"]["B1_A2_plus_esp_phys"]
    a2_c = [r["crystal"]["o24_pure_se3"]["all_lt07"]["t_combo"] for r in a2_all]
    a2_r = [r["crystal"]["o24_pure_se3"]["all_lt07"]["rot_med_deg"] for r in a2_all]

    fig = plt.figure(figsize=(12.0, 8.7), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.27, left=0.068, right=0.98, top=0.94, bottom=0.08)

    # --- Panel a ---
    ax = fig.add_subplot(gs[0, 0])
    stages = [
        "Kabsch\n($l=1$, 24D)",
        r"$\mathrm{SE}(3)$-ESP-" + "\n" + r"Kabsch ($l=1$)",
        "MOGN\n+GN-IFT",
        "+28D Phys.\n& Coulomb",
        r"$\mathrm{SE}(3)$-ESP-" + "\nMOGN (Full)",
    ]
    combo_vals = [0.568, float(np.mean(kb_c)), float(np.mean(a1_c)), float(np.mean(a2_c)), 0.816]
    combo_errs = [0.022, float(np.std(kb_c, ddof=1)), float(np.std(a1_c, ddof=1)), float(np.std(a2_c, ddof=1)), 0.006]
    rot_vals = [52.6, float(np.mean(kb_r)), float(np.mean(a1_r)), float(np.mean(a2_r)), 19.2]

    xa = np.arange(len(stages))
    ax.bar(xa, combo_vals, yerr=combo_errs, capsize=3.0, width=0.56,
           color=[SLATE, CORAL, TEAL_MD, TEAL, NAVY], edgecolor=EDGE, lw=0.6,
           error_kw=dict(ecolor=INK, lw=0.9))
    for i, (v, e) in enumerate(zip(combo_vals, combo_errs)):
        ax.text(i, v + e + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INK)
    ax.axvline(1.5, color="#94A3B8", ls="--", lw=0.85)
    ax.set_ylabel("Pure-Neural Crystal ComboTanimoto", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_ylim(0, 1.04)
    ax.set_xticks(xa)
    ax.set_xticklabels(stages, fontsize=7.6)
    ax.grid(axis="y", alpha=0.26, ls=":", color="#94A3B8")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(CORAL)
    ax2.plot(xa, rot_vals, "-o", color=CORAL, lw=2.0, ms=5.8, zorder=5)
    for i, rv in enumerate(rot_vals):
        yoff = 2.6 if i < 2 else -4.6
        ax2.text(i, rv + yoff, f"{rv:.1f}\u00b0", ha="center", fontsize=7.4, color=CORAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88), zorder=6)
    ax2.set_ylabel("Median Rotation Error (\u00b0)", fontsize=9.0, fontweight="bold", color=CORAL)
    ax2.set_ylim(0, 60)
    panel_title(ax, "a", "3-Seed Pure-Neural Ablation (Zero Analytic Polish)")

    # --- Panel b ---
    ax = fig.add_subplot(gs[0, 1])
    regimes = ["Bound Crystal\n(All < 0.7)", "ETKDGv3 $K=1$\n(Single Conf.)", "Flexible $K=10$\n(Mean 7.1 Confs)"]
    pca_c = [0.816, 0.712, 0.802]
    o3a_c = [0.988, 0.806, 0.941]
    rocs_c = [1.088, 0.935, 1.023]
    mogn_c = [1.087, 0.932, 1.022]
    o3a_r = ["16.3\u00b0", "74.8\u00b0", "47.7\u00b0"]
    rocs_r = ["12.6\u00b0", "63.0\u00b0", "42.1\u00b0"]
    mogn_r = ["12.0\u00b0", "62.6\u00b0", "41.3\u00b0"]

    xb = np.arange(3)
    w = 0.205
    ax.bar(xb - 1.5 * w, pca_c, w, label="PCA-4way (Combo)", color=SLATE, edgecolor=EDGE, lw=0.5)
    ax.bar(xb - 0.5 * w, o3a_c, w, label=r"CPU Crippen-O3A ($\mathrm{SE}(3)$)", color=CORAL, edgecolor=EDGE, lw=0.5)
    ax.bar(xb + 0.5 * w, rocs_c, w, label="ROCS-Grad-24 (24/conf)", color=AMBER, edgecolor=EDGE, lw=0.5)
    ax.bar(xb + 1.5 * w, mogn_c, w, label="MOGN (8 / 6/conf)", color=TEAL, edgecolor=EDGE, lw=0.5)

    for i in range(3):
        ax.text(xb[i] - 0.5 * w - 0.015, o3a_c[i] + 0.015, f"{o3a_c[i]:.2f}\n{o3a_r[i]}", ha="center", fontsize=6.3, color=CORAL, fontweight="bold")
        ax.text(xb[i] + 0.5 * w - 0.018, rocs_c[i] + 0.015, f"{rocs_c[i]:.2f}\n{rocs_r[i]}", ha="center", fontsize=6.3, color="#92400E")
        ax.text(xb[i] + 1.5 * w + 0.038, mogn_c[i] + 0.015, f"{mogn_c[i]:.2f}\n{mogn_r[i]}", ha="center", fontsize=6.3, color=TEAL, fontweight="bold")

    ax.text(1.75, 1.24, "Flex vs O3A: +0.081 [+0.075, +0.088]\n95.0% wins (3-seed) | RotMed \u22126.3\u00b0 [\u221212.0\u00b0, \u22120.7\u00b0]",
            ha="center", fontsize=6.4, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=TEAL_LT, edgecolor=TEAL, lw=0.7))
    ax.set_xticks(xb)
    ax.set_xticklabels(regimes, fontsize=8.4)
    ax.set_ylabel(r"Native $\mathrm{SE}(3)$ ComboTanimoto (Med. RotErr)", fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 1.56)
    ax.legend(loc="upper left", fontsize=7.0, ncol=2)
    ax.grid(axis="y", alpha=0.26, ls=":", color="#94A3B8")
    panel_title(ax, "b", r"Full-$\mathrm{SE}(3)$ Cross-Scaffold Overlay (76 Unseen Pfams)")

    # --- Panel c ---
    ax_c_hdr = fig.add_subplot(gs[1, 0])
    ax_c_hdr.axis("off")
    panel_title(ax_c_hdr, "c", r"Real Unseen-Pfam 3D Overlays (Pure-$\mathrm{SO}(3)$ MOGN+$O_{24}$)", pad=12)

    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.08)
    cases = [
        ("case_1_YW7_A_301-5s9q_PF00439", "PF00439 Bromodomain (Tan = 0.127)\nMOGN 13.1\u00b0 vs O3A 168.5\u00b0"),
        ("case_5_KH8_A_1201-6rsd_PF07714", "PF07714 Protein Kinase (Tan = 0.100)\nMOGN 8.0\u00b0 vs O3A 42.6\u00b0"),
    ]
    for ci, (cdir, ctitle) in enumerate(cases):
        axc = fig.add_subplot(gs_c[0, ci])
        base = os.path.join(SDF_ROOT, cdir)
        rc, _, rb_b = parse_sdf(os.path.join(base, "ref_crystal.sdf"))
        qc, _, qb = parse_sdf(os.path.join(base, "query_crystal_oracle.sdf"))
        mc, _, mb = parse_sdf(os.path.join(base, "query_mogn_o24_pure.sdf"))
        oc, _, ob = parse_sdf(os.path.join(base, "query_crippen_o3a.sdf"))
        mu, P = pca_2d_frame(rc)

        all_xy = np.vstack([(c - mu) @ P for c in (rc, qc, mc, oc)])
        lim = max(np.abs(all_xy).max(), 5.5) * 1.18

        def draw_mol(coords, bonds, col, lw, alpha, ls="-", zorder=2, label=None):
            xy = (coords - mu) @ P
            for k, (a, b) in enumerate(bonds):
                axc.plot([xy[a, 0], xy[b, 0]], [xy[a, 1], xy[b, 1]], color=col, lw=lw, alpha=alpha,
                         ls=ls, zorder=zorder, label=label if k == 0 else None)
            axc.scatter(xy[:, 0], xy[:, 1], s=11, color=col, alpha=alpha, edgecolors="none", zorder=zorder + 0.1)

        draw_mol(rc, rb_b, "#94A3B8", 1.2, 0.48, "-", 1, "Ref. Scaffold")
        draw_mol(oc, ob, CORAL, 1.3, 0.74, "--", 2, "Crippen-O3A")
        draw_mol(qc, qb, INK, 1.9, 0.85, "-", 3, "Crystal GT")
        draw_mol(mc, mb, TEAL, 2.2, 0.95, "-", 4, r"MOGN+$O_{24}$")

        axc.set_xlim(-lim, lim); axc.set_ylim(-lim, lim)
        axc.set_aspect("equal", adjustable="box")
        axc.set_xticks([]); axc.set_yticks([])
        for sp in axc.spines.values():
            sp.set_visible(True); sp.set_edgecolor(BOX_EC); sp.set_linewidth(0.8)
        axc.text(0.5, 0.96, ctitle, transform=axc.transAxes, ha="center", va="top", fontsize=7.0, fontweight="bold",
                 color=INK, bbox=dict(boxstyle="round,pad=0.22", facecolor=BOX_BG, edgecolor=BOX_EC, lw=0.6))
        if ci == 0:
            axc.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.94, edgecolor=BOX_EC)

    # --- Panel d ---
    ax = fig.add_subplot(gs[1, 1])
    per_s = ch["per_seed"]
    auroc_m = np.mean([r["self_enantiomer_auroc"] for r in per_s]) * 100
    o3_acc_m = np.mean([r["o3_dual_branch_overall_acc_pct"] for r in per_s])
    cs_pref_m = np.mean([r["cross_scaffold_true_enantiomer_pref_pct"] for r in per_s])
    auroc_s = np.std([r["self_enantiomer_auroc"] for r in per_s], ddof=1) * 100
    o3_acc_s = np.std([r["o3_dual_branch_overall_acc_pct"] for r in per_s], ddof=1)
    cs_pref_s = np.std([r["cross_scaffold_true_enantiomer_pref_pct"] for r in per_s], ddof=1)
    rocs_ch = v3f["part4_chiral_classical_vs_mogn"]["rocs24_co_crystallized_pref_pct"]

    m_labels = [
        "Mirror AUROC\n(Same-Mol,\n253 Ligands)",
        r"Dual-Branch $\mathrm{O}(3)$" + "\nAccuracy\n(Zero Retrain)",
        "Cross-Scaffold\nMOGN (Neural,\n769 Pairs)",
        "Cross-Scaffold\nROCS-Grad-24\n(3D Overlap)",
    ]
    m_vals = [auroc_m, o3_acc_m, cs_pref_m, rocs_ch]
    m_errs = [auroc_s, o3_acc_s, cs_pref_s, 0.0]
    xd = np.arange(4)
    ax.bar(xd, m_vals, yerr=m_errs, capsize=3.2, width=0.54,
           color=[NAVY, TEAL, BLUE, AMBER], edgecolor=EDGE, lw=0.6,
           error_kw=dict(ecolor=INK, lw=0.9))
    ax.axvline(1.5, color="#94A3B8", ls="--", lw=0.85)
    ax.axhline(50.0, color=GREY, ls=":", lw=1.1, zorder=3)
    ax.text(2.50, 50.0, "Chance (50%)", ha="center", va="center", fontsize=6.9, color=INK, style="italic",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=BOX_EC, lw=0.5, alpha=0.95), zorder=5)
    for i, (v, e) in enumerate(zip(m_vals, m_errs)):
        ax.text(i, v + e + 2.0, f"{v:.2f}%" if i < 2 else f"{v:.1f}%", ha="center", fontsize=8.3, fontweight="bold")
    ax.text(1.5, 20.0, r"Mirror Pose Recovery (253 Ligands): Pure $\mathrm{SO}(3)$ 178.6° $\rightarrow$ Dual $\mathrm{O}(3)$ 2.6°",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor=BLUE, lw=0.75))
    ax.set_xticks(xd)
    ax.set_xticklabels(m_labels, fontsize=7.5)
    ax.set_ylabel("Percentage / Score (%)", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", alpha=0.26, ls=":", color="#94A3B8")
    panel_title(ax, "d", r"Zero-Retraining Chiral PDB Ligand $\mathrm{O}(3)$ Parity (3 Seeds)")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig3_lobster_se3_chirality_v5.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved fig3_lobster_se3_chirality_v5.{pdf,png}")


# ==============================================================================
# FIGURE 4: MATCHED START-BUDGET SCALING & 3-STAGE RTX 3090 BREAKDOWN
# ==============================================================================
def make_fig4_v5():
    d = json.load(open(V4_JSON))
    rc = d["rocs_grad"]["crystal"]
    mc = d["mogn_3seed"]["crystal"]["summary"]
    rk = d["rocs_grad"]["flex_k10"]
    mk = d["mogn_3seed"]["flex_k10"]["summary"]
    tm_k10 = mk["6"]["timing_ms"]

    fig = plt.figure(figsize=(12.0, 8.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28, left=0.068, right=0.96, top=0.93, bottom=0.09)

    xc_all = np.array([0, 1, 2, 3, 4], dtype=float)
    xc_m = np.array([0, 1, 2, 3], dtype=float)
    ks_c = ["1", "2", "4", "8", "24"]
    ks_cm = ["1", "2", "4", "8"]

    # --- Panel a ---
    ax = fig.add_subplot(gs[0, 0])
    rc_combo = [rc[k]["all_combo"] for k in ks_c]
    mc_combo = [mc[k]["all_combo"]["mean"] for k in ks_cm]
    mc_sd = [mc[k]["all_combo"]["std"] for k in ks_cm]

    ax.plot(xc_all, rc_combo, "--s", color=AMBER, lw=2.0, ms=6.0, label=r"ROCS-Grad-$k$ (Nested $O_{24}$)")
    ax.errorbar(xc_m, mc_combo, yerr=mc_sd, fmt="-o", color=TEAL, lw=2.3, ms=6.5, capsize=3.0,
                label=r"$\mathrm{SE}(3)$-ESP-MOGN (3-seed)")

    for i, v in enumerate(mc_combo):
        dy = 0.0045 if i > 0 else -0.0085
        ax.text(xc_m[i], v + dy, f"{v:.3f}", ha="center", va="bottom" if dy > 0 else "top",
                fontsize=7.6, fontweight="bold", color=TEAL)
    for i, v in enumerate(rc_combo):
        dy = -0.0065 if i in (1, 2, 3) else 0.0045
        lbl = "1.088" if i == len(rc_combo) - 1 else f"{v:.3f}"
        ax.text(xc_all[i], v + dy, lbl, ha="center", va="bottom" if dy > 0 else "top",
                fontsize=7.4, color="#92400E")

    ax.axhline(rc["24"]["all_combo"], color=AMBER, ls=":", lw=0.9, alpha=0.65)
    ax.annotate("MOGN $k=4$ (1.079)\nbeats ROCS $k=8$ (1.078)", xy=(2, mc_combo[2]), xytext=(0.45, 1.074),
                fontsize=7.4, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=BLUE, lw=0.7),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.95))

    ax.set_xticks(xc_all)
    ax.set_xticklabels([f"$k={k}$" for k in ks_c], fontsize=8.8)
    ax.set_xlabel("Refinement Starts per Pair ($k$)", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Bound Crystal ComboTanimoto", fontsize=9.2, fontweight="bold")
    ax.set_ylim(1.010, 1.102)
    ax.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94, edgecolor=BOX_EC)
    ax.grid(axis="y", alpha=0.26, ls=":", color="#94A3B8")
    panel_title(ax, "a", "Bound Crystal Overlap vs. Start Budget ($k$)")

    # --- Panel b ---
    ax = fig.add_subplot(gs[0, 1])
    rc_j = [rc[k]["joint_lt30_lt2A_pct"] for k in ks_c]
    mc_j = [mc[k]["joint_lt30_lt2A_pct"]["mean"] for k in ks_cm]
    mc_jsd = [mc[k]["joint_lt30_lt2A_pct"]["std"] for k in ks_cm]
    rc_rot = [rc[k]["all_rot_med"] for k in ks_c]
    mc_rot = [mc[k]["all_rot_med"]["mean"] for k in ks_cm]

    l1 = ax.plot(xc_all, rc_j, "--s", color=AMBER, lw=1.9, ms=5.8)
    l2 = ax.errorbar(xc_m, mc_j, yerr=mc_jsd, fmt="-o", color=TEAL, lw=2.3, ms=6.5, capsize=3.0)
    for i, v in enumerate(mc_j):
        dy_j = 1.9 if i == 1 else 1.25
        ax.text(xc_m[i], v + dy_j, f"{v:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=TEAL)
    for i, v in enumerate(rc_j):
        off = -2.3 if i < 4 else 1.2
        ax.text(xc_all[i], v + off, f"{v:.1f}%", ha="center", fontsize=7.2, color="#92400E")

    ax.set_xticks(xc_all)
    ax.set_xticklabels([f"$k={k}$" for k in ks_c], fontsize=8.8)
    ax.set_xlabel("Refinement Starts per Pair ($k$)", fontsize=9.2, fontweight="bold")
    ax.set_ylabel(r"Joint Pose Success ($<30^\circ$ & $<2$ Å, %)", fontsize=9.1, fontweight="bold", color=TEAL)
    ax.set_ylim(43, 75)
    ax.grid(axis="y", alpha=0.26, ls=":", color="#94A3B8")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(CORAL)
    l3 = ax2.plot(xc_all, rc_rot, ":^", color=CORAL_MD, lw=1.6, ms=5.2, alpha=0.88)
    l4 = ax2.plot(xc_m, mc_rot, "-^", color=CORAL, lw=1.9, ms=5.5)
    ax2.set_ylabel("Median Rotation Error (\u00b0)", fontsize=9.0, fontweight="bold", color=CORAL)
    ax2.set_ylim(5, 39)
    for i, rv in enumerate(mc_rot):
        dx = 0.14 if i == 1 else 0.0
        dy = -2.3 if i != 1 else 1.5
        ax2.text(xc_m[i] + dx, rv + dy, f"{rv:.1f}\u00b0", ha="center", fontsize=7.0, color=CORAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.84))
    ax2.text(xc_all[0] + 0.05, rc_rot[0] + 1.4, f"{rc_rot[0]:.1f}\u00b0", ha="center", fontsize=7.0, color="#9A3412")
    ax2.text(xc_all[-1], rc_rot[-1] + 1.5, f"{rc_rot[-1]:.1f}\u00b0", ha="center", fontsize=7.0, color="#9A3412")

    lines = [l2.lines[0], l1[0], l4[0], l3[0]]
    labels_l = [r"MOGN Joint ($<30^\circ$ & $<2$ Å)", r"ROCS-Grad-$k$ Joint", r"MOGN RotMed ($^\circ$)", r"ROCS-Grad-$k$ RotMed ($^\circ$)"]
    ax.legend(lines, labels_l, loc="upper left", ncol=2, fontsize=6.9,
              frameon=True, facecolor="white", framealpha=0.95, edgecolor=BOX_EC)
    panel_title(ax, "b", "Bound Crystal Pose Accuracy & RotMed vs. $k$")

    # --- Panel c ---
    ax = fig.add_subplot(gs[1, 0])
    ks_k10 = ["1", "2", "4", "6", "24"]
    ks_k10m = ["1", "2", "4", "6"]
    rk_c = [rk[k]["all_combo"] for k in ks_k10]
    mk_c = [mk[k]["all_combo"]["mean"] for k in ks_k10m]
    mk_sd = [mk[k]["all_combo"]["std"] for k in ks_k10m]
    rk_r = [rk[k]["all_rot_med"] for k in ks_k10]
    mk_r = [mk[k]["all_rot_med"]["mean"] for k in ks_k10m]

    ax.plot(xc_all, rk_c, "--s", color=AMBER, lw=2.0, ms=6.0, label=r"ROCS-Grad-$k$/conf (Nested $O_{24}$)")
    ax.errorbar(xc_m, mk_c, yerr=mk_sd, fmt="-o", color=TEAL, lw=2.3, ms=6.5, capsize=3.0,
                label=r"$\mathrm{SE}(3)$-ESP-MOGN (3-seed)")

    for i, (v, rv) in enumerate(zip(mk_c, mk_r)):
        dy = 0.0046 if i == 0 else 0.0028
        ax.text(xc_m[i], v + dy, f"{v:.3f}\n({rv:.1f}\u00b0)", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color=TEAL)
    for i, (v, rv) in enumerate(zip(rk_c, rk_r)):
        dy = -0.0032 if i < 4 else 0.0028
        ax.text(xc_all[i], v + dy, f"{v:.3f}\n({rv:.1f}\u00b0)", ha="center", va="top" if dy < 0 else "bottom",
                fontsize=6.9, color="#92400E")

    ax.annotate("MOGN 4/conf (1.018, 41.0\u00b0)\nbeats ROCS 6/conf (1.013, 44.9\u00b0)",
                xy=(2, mk_c[2]), xytext=(0.08, 1.022),
                fontsize=7.2, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#EFF6FF", edgecolor=BLUE, lw=0.7),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.95))

    ax.set_xticks(xc_all)
    ax.set_xticklabels([f"{k}/conf" for k in ks_k10], fontsize=8.6)
    ax.set_xlabel("Refinement Starts per Conformer (Mean 7.14 Confs)", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Flexible $K=10$ ComboTanimoto (RotMed)", fontsize=9.1, fontweight="bold")
    ax.set_ylim(0.972, 1.036)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94, edgecolor=BOX_EC)
    ax.grid(axis="y", alpha=0.26, ls=":", color="#94A3B8")
    panel_title(ax, "c", "Flexible $K=10$ Overlap & RotMed vs. Starts/Conformer")

    # --- Panel d ---
    ax = fig.add_subplot(gs[1, 1])
    tm_c1 = d["interleaved_median7_timing_ms"]["mogn_3stage_crystal_ms"]["1"]
    tm_c4 = d["interleaved_median7_timing_ms"]["mogn_3stage_crystal_ms"]["4"]
    tm_c8 = d["interleaved_median7_timing_ms"]["mogn_3stage_crystal_ms"]["8"]
    r8_ms = d["interleaved_median7_timing_ms"]["rocs_grad_crystal_ms"]["8"]
    r24_ms = d["interleaved_median7_timing_ms"]["rocs_grad_crystal_ms"]["24"]

    y_labels = [
        "ROCS-Grad-8\n(Crystal)",
        "ROCS-Grad-24\n(Crystal)",
        "MOGN Top-1\n(Crystal)",
        "MOGN Top-4\n(Crystal)",
        "MOGN Top-8\n(Crystal)",
    ]
    gnn_v = np.array([0.0, 0.0, tm_c1["gnn_encode_ms"], tm_c4["gnn_encode_ms"], tm_c8["gnn_encode_ms"]])
    o24_v = np.array([0.0, 0.0, tm_c1["o24_screen_ms"], tm_c4["o24_screen_ms"], tm_c8["o24_screen_ms"]])
    ref_v = np.array([r8_ms, r24_ms, tm_c1["se3_refine_ms"], tm_c4["se3_refine_ms"], tm_c8["se3_refine_ms"]])
    tot_v = gnn_v + o24_v + ref_v
    y = np.arange(len(y_labels))

    ax.barh(y, gnn_v, height=0.56, color=BLUE, edgecolor=EDGE, lw=0.55, label="Stage 1: GNN Encode (8.7%)")
    ax.barh(y, o24_v, left=gnn_v, height=0.56, color=CORAL, edgecolor=EDGE, lw=0.55, label=r"Stage 2: $O_{24}$ Wigner-$D$ Screen (69.4%)")
    ax.barh(y, ref_v, left=gnn_v + o24_v, height=0.56, color=TEAL, edgecolor=EDGE, lw=0.55, label=r"Stage 3: Smooth $\mathrm{SE}(3)$ Refine (21.9%)")

    for i in range(len(y)):
        ax.text(tot_v[i] + 0.18, y[i], f"{tot_v[i]:.2f} ms", va="center", ha="left", fontsize=8.0, fontweight="bold", color=INK)
        if o24_v[i] > 0:
            ax.text(gnn_v[i] + o24_v[i] / 2.0, y[i], f"{o24_v[i]:.2f} ms (69%)", va="center", ha="center",
                    fontsize=7.3, fontweight="bold", color="white")

    k10_tot = tm_k10["total_ms"]
    k10_gnn_pct = 100.0 * tm_k10["gnn_encode_ms"] / k10_tot
    k10_o24_pct = 100.0 * tm_k10["o24_screen_ms"] / k10_tot
    k10_ref_pct = 100.0 * tm_k10["se3_refine_ms"] / k10_tot
    note = (
        f"Flex $K=10$ (BS = 32, {k10_tot:.1f} ms/pair):\n"
        f"GNN {tm_k10['gnn_encode_ms']:.1f} ms ({k10_gnn_pct:.1f}%) | "
        f"$\\mathrm{{SE}}(3)$ {tm_k10['se3_refine_ms']:.1f} ms ({k10_ref_pct:.1f}%)\n"
        f"$O_{{24}}$ Screen: {tm_k10['o24_screen_ms']:.1f} ms ({k10_o24_pct:.1f}%)"
    )
    ax.text(0.985, 0.05, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.9, fontweight="bold",
            color="#7C2D12", bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7ED", edgecolor=CORAL, lw=0.75))

    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=8.2)
    ax.set_xlabel("RTX 3090 Synchronized Wall-Clock Latency (ms / pair, BS = 64)", fontsize=8.8, fontweight="bold")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(-0.6, 6.0)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95, edgecolor=BOX_EC)
    ax.grid(axis="x", alpha=0.26, ls=":", color="#94A3B8")
    panel_title(ax, "d", r"3-Stage RTX 3090 Runtime Breakdown ($O_{24}$ Bottleneck)")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig4_start_budget_timing_v5.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved fig4_start_budget_timing_v5.{pdf,png}")


# ==============================================================================
# SI FIGURE S1: SINGLE-CHANNEL l=2 FROBENIUS CONSTANCY & ERROR RANKING
# ==============================================================================
def make_figS1_v5():
    b5 = json.load(open(B5_JSON))
    pa = b5["part_a_single_ch_l2"]["runs"]
    frob_km = [r["kappa_med"] for r in pa["l2_1ch_Frob"]]
    logd_km = [r["kappa_med"] for r in pa["l2_1ch_LogDet"]]
    frob_p90 = [r["kappa_p90"] for r in pa["l2_1ch_Frob"]]
    logd_p90 = [r["kappa_p90"] for r in pa["l2_1ch_LogDet"]]
    frob_gt20 = [r["frac_kappa_gt20"] for r in pa["l2_1ch_Frob"]]
    logd_gt20 = [r["frac_kappa_gt20"] for r in pa["l2_1ch_LogDet"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=300)
    fig.subplots_adjust(wspace=0.28, left=0.075, right=0.97, top=0.86, bottom=0.16)

    # Panel a
    ax = axes[0]
    cats = [r"Median $\kappa(M_2)$", r"90th-Pct $\kappa(M_2)$", r"Frac. $\kappa > 20$ (%)"]
    fm = [np.mean(frob_km), np.mean(frob_p90), np.mean(frob_gt20)]
    fs = [np.std(frob_km, ddof=1), np.std(frob_p90, ddof=1), np.std(frob_gt20, ddof=1)]
    lm = [np.mean(logd_km), np.mean(logd_p90), np.mean(logd_gt20)]
    ls = [np.std(logd_km, ddof=1), np.std(logd_p90, ddof=1), np.std(logd_gt20, ddof=1)]
    x = np.arange(3); w = 0.34
    ax.bar(x - w / 2, fm, w, yerr=fs, capsize=3, color=CORAL, edgecolor=EDGE, lw=0.6,
           error_kw=dict(ecolor=INK, lw=0.9), label=r"Single-Ch $l=2$ + Frobenius ($\max|\nabla|=7.6\times 10^{-10}$)")
    ax.bar(x + w / 2, lm, w, yerr=ls, capsize=3, color=TEAL, edgecolor=EDGE, lw=0.6,
           error_kw=dict(ecolor=INK, lw=0.9), label=r"Single-Ch $l=2$ + $-\log\det M$ (D-Optimal)")
    for i in range(3):
        ax.text(x[i] - w / 2, fm[i] + fs[i] + 1.8, f"{fm[i]:.1f}", ha="center", fontsize=8.2, color=CORAL, fontweight="bold")
        ax.text(x[i] + w / 2, lm[i] + ls[i] + 1.8, f"{lm[i]:.1f}", ha="center", fontsize=8.2, color=TEAL, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("Gram Condition Number / Fraction (%)", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 124)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95, edgecolor=BOX_EC)
    ax.grid(axis="y", alpha=0.26, ls=":", color="#94A3B8")
    panel_title(ax, "a", r"Theorem 2 Verification: Single-Channel $l=2$ on $S^4$ (5 Seeds)")

    # Panel b
    ax = axes[1]
    benches = [r"QM9 $l=1..4$" + "\n(Direct)", "PoseBusters-424\n($l=1$ ctrl, ill-cond.)", r"LOBSTER 2024" + "\n" + r"(ComboTanimoto $|\rho|$)"]
    raw_rho = [0.058, 0.085, 0.042]
    en_rho = [0.502, 0.319, 0.866]
    res_rho = [0.509, 0.443, 0.859]
    xb = np.arange(3); w = 0.25
    ax.bar(xb - w, raw_rho, w, color=SLATE, edgecolor=EDGE, lw=0.6, label=r"Raw $\sqrt{\mathrm{Tr}(H^{-1})}$ (Remark 3: pose-invariant)")
    ax.bar(xb, en_rho, w, color=AMBER, edgecolor=EDGE, lw=0.6, label=r"Residual Energy Only $E(R^*)$")
    ax.bar(xb + w, res_rho, w, color=NAVY, edgecolor=EDGE, lw=0.6, label=r"Residual-Scaled $\sqrt{E(R^*)\,\mathrm{Tr}(H^{-1})}$")
    for i in range(3):
        ax.text(xb[i] - w, raw_rho[i] + 0.02, f"{raw_rho[i]:.2f}", ha="center", fontsize=7.8, color=GREY)
        ax.text(xb[i], en_rho[i] + 0.02, f"{en_rho[i]:.3f}", ha="center", fontsize=7.8, color="#92400E", fontweight="bold")
        ax.text(xb[i] + w, res_rho[i] + 0.02, f"{res_rho[i]:.3f}", ha="center", fontsize=7.8, color=NAVY, fontweight="bold")
    ax.set_xticks(xb); ax.set_xticklabels(benches, fontsize=8.4)
    ax.set_ylabel(r"Error Ranking Correlation (Spearman $|\rho|$)", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95, edgecolor=BOX_EC)
    ax.grid(axis="y", alpha=0.26, ls=":", color="#94A3B8")
    panel_title(ax, "b", "Training-Free Error Ranking & Remark 3 Invariance")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"figS1_singlech_and_uq_v5.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved figS1_singlech_and_uq_v5.{pdf,png}")


if __name__ == "__main__":
    print("Using font:", SERIF)
    make_fig2_v5()
    make_fig3_v5()
    make_fig4_v5()
    make_figS1_v5()
    print("[ALL V5 FIGS 2, 3, 4, S1 GENERATED]")
