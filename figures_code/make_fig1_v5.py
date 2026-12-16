"""
make_fig1_v5.py
Redraws Fig. 1 (fig1_gram_geometry_v5.{pdf,png}) in the unified JCIM v5 Serif Editorial style:
  - Font: Times New Roman + STIX math (TrueType embedded, pdf.fonttype=42)
  - Harmonized v5 Coral / Teal / Navy / Amber palette matching TOC_Graphic_v5 and Figs. 2-4 & S1
  - Data: 100% genuine real QM9 model outputs + high-res (120x80) analytical real spherical harmonics
          from data/fig1_qm9_real_data.npz
Does NOT modify any original source files or existing paper figures.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ_PATH = os.path.join(ROOT, "data", "fig1_qm9_real_data.npz")
OUT_DIR = os.path.join(ROOT, "figures_out")
os.makedirs(OUT_DIR, exist_ok=True)


def pick_serif_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"):
        if cand in available:
            return cand
    return "serif"


SERIF_FONT = pick_serif_font()
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [SERIF_FONT, "Times New Roman", "Liberation Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 9.8,
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Harmonized v5 Editorial Palette
INK = "#0B1B2B"
GREY = "#475569"
SLATE = "#7B8CA3"
TEAL = "#0E7C73"
TEAL_MD = "#2AA198"
TEAL_LT = "#E6F4F2"
NAVY = "#1F3A8A"
BLUE = "#2B6CB0"
CORAL = "#D2491B"
CORAL_MD = "#E66C3E"
AMBER = "#D98A06"
GOLD = "#F59E0B"
BOX_EC = "#CBD5E1"

# Harmonized diverging colormaps for 3D spherical harmonic surfaces
CMAP_L1 = LinearSegmentedColormap.from_list(
    "v5_l1", ["#16345C", "#3B719F", "#EDF2F7", "#E66C3E", "#9E2A15"]
)
CMAP_L2 = LinearSegmentedColormap.from_list(
    "v5_l2", ["#1B2A6B", "#3B65B0", "#F1F5F9", "#E59819", "#9A4A06"]
)
CMAP_L3 = LinearSegmentedColormap.from_list(
    "v5_l3", ["#162E68", "#2B6CB0", "#F1F5F9", "#2AA198", "#0A5C55"]
)

# Harmonized sequential colormaps for SO(3) energy landscapes
CMAP_ENERGY_L1 = LinearSegmentedColormap.from_list(
    "v5_el1", ["#FFFDF7", "#FDE8B0", "#F4A259", "#D2491B", "#7F1D1D", "#35080D"]
)
CMAP_ENERGY_MO = LinearSegmentedColormap.from_list(
    "v5_emo", ["#F7FEFC", "#A7E8DC", "#2AA198", "#1E6091", "#1B346E", "#0B1B2B"]
)


def plot_sh_surface(ax, nx, ny, nz, vals, ev, vecs, cmap, panel_letter, title_main, elev=22, azim=38, align_blind_to_z=False):
    r = np.abs(vals)
    r = r / (r.max() + 1e-8)
    X, Y, Z = r * nx, r * ny, r * nz
    b_axis = vecs[:, 0].copy()

    if align_blind_to_z and ev[0] < 1e-3:
        # Rotate frame so the blind axis b_axis lies strictly along +z (clean vertical dipole)
        b_u = b_axis / (np.linalg.norm(b_axis) + 1e-12)
        z_u = np.array([0.0, 0.0, 1.0])
        v_cr = np.cross(b_u, z_u)
        s = np.linalg.norm(v_cr)
        c = float(np.dot(b_u, z_u))
        if s > 1e-8:
            K = np.array([
                [0.0, -v_cr[2], v_cr[1]],
                [v_cr[2], 0.0, -v_cr[0]],
                [-v_cr[1], v_cr[0], 0.0],
            ])
            R_al = np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))
            pts = np.stack([X, Y, Z], axis=-1) @ R_al.T
            X, Y, Z = pts[..., 0], pts[..., 1], pts[..., 2]
            b_axis = R_al @ b_u
        elif c < 0:
            X, Y, Z = -X, Y, -Z
            b_axis = z_u

    norm_vals = 0.5 + 0.5 * (vals / (np.abs(vals).max() + 1e-8))
    colors = cmap(norm_vals)

    ax.plot_surface(
        X, Y, Z, facecolors=colors, rstride=1, cstride=1,
        linewidth=0.0, antialiased=True, shade=True, alpha=0.95
    )

    if ev[0] < 1e-3:
        b = b_axis
        if b[2] < 0:
            b = -b
        ax.plot(
            [-1.08 * b[0], 1.08 * b[0]],
            [-1.08 * b[1], 1.08 * b[1]],
            [-1.08 * b[2], 1.08 * b[2]],
            color=CORAL, linewidth=2.5, linestyle="--", zorder=20
        )
        ax.annotate(
            "Blind axis",
            xy=(0.515, 0.875), xycoords="axes fraction",
            xytext=(0.68, 0.89), textcoords="axes fraction",
            color=CORAL, fontsize=10.5, fontweight="bold", ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=CORAL, lw=1.0, shrinkA=2, shrinkB=2)
        )

    ax.set_xlim(-0.76, 0.76)
    ax.set_ylim(-0.76, 0.76)
    ax.set_zlim(-0.76, 0.76)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elev, azim=azim)
    ax.axis("off")

    kappa = ev[-1] / ev[0] if ev[0] > 1e-4 else float("inf")
    k_str = rf"$\kappa={kappa:.2f}$" if np.isfinite(kappa) else r"$\kappa=\infty$ (Blind Axis)"
    ev_s = f"[{ev[0]:.1f}, {ev[1]:.1f}, {ev[2]:.1f}]"
    ax.set_title(
        f"{title_main}\n" + rf"$\lambda(M)={ev_s}$, {k_str}",
        fontsize=12.0, pad=10, color=INK, fontweight="bold"
    )
    ax.text2D(-0.08, 1.15, panel_letter, transform=ax.transAxes,
              fontsize=14.0, fontweight="bold", color=INK, va="top", ha="left")


def plot_molecule_3d(ax, P_gt, P_kab, P_mogn, err_kab, err_mogn, pick):
    def draw_bonds(pts, color, lw, alpha, ls="-", zorder=2):
        N = pts.shape[0]
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        for i in range(N):
            for j in range(i + 1, N):
                if 0.05 < dmat[i, j] < 0.85:
                    ax.plot(
                        [pts[i, 0], pts[j, 0]],
                        [pts[i, 1], pts[j, 1]],
                        [pts[i, 2], pts[j, 2]],
                        color=color, lw=lw, alpha=alpha, linestyle=ls, zorder=zorder
                    )

    draw_bonds(P_kab, CORAL, lw=1.35, alpha=0.55, ls="--", zorder=1)
    draw_bonds(P_gt, INK, lw=2.8, alpha=0.82, ls="-", zorder=2)
    draw_bonds(P_mogn, TEAL_MD, lw=1.8, alpha=0.95, ls="-", zorder=3)

    ax.scatter(
        P_gt[:, 0], P_gt[:, 1], P_gt[:, 2],
        s=66, color=INK, edgecolors="white", linewidths=0.5, alpha=0.92,
        label="Ground Truth", zorder=4
    )
    ax.scatter(
        P_kab[:, 0], P_kab[:, 1], P_kab[:, 2],
        s=32, color=CORAL, marker="^", edgecolors="white", linewidths=0.35, alpha=0.78,
        label=rf"Kabsch $l=1$ ({err_kab:.1f}$^\circ$)", zorder=3
    )
    ax.scatter(
        P_mogn[:, 0], P_mogn[:, 1], P_mogn[:, 2],
        s=34, color=TEAL_MD, marker="o", edgecolors=INK, linewidths=0.35, alpha=0.96,
        label=rf"MOGN $l=1,2,3$ ({err_mogn:.1f}$^\circ$)", zorder=5
    )

    lim = float(np.abs(P_gt).max()) * 1.08
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=22, azim=35)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#CBD5E1")
        axis.line.set_color("#94A3B8")
        axis.line.set_linewidth(0.6)

    ax.legend(
        loc="upper left", frameon=True, facecolor="white",
        framealpha=0.94, edgecolor=BOX_EC, fontsize=9.6, borderpad=0.35
    )
    ax.set_title(
        f"Unseen Real QM9 Molecule #{pick}\n3D Heavy-Atom Registration Overlay",
        fontsize=11.8, fontweight="bold", color=INK, pad=6
    )
    ax.text2D(-0.08, 1.14, "f", transform=ax.transAxes,
              fontsize=14.0, fontweight="bold", color=INK, va="top", ha="left")


def main():
    d = np.load(NPZ_PATH)
    nx, ny, nz = d["nx"], d["ny"], d["nz"]
    sh1, sh2, sh3 = d["sh1"], d["sh2"], d["sh3"]
    ev1, ev2, ev3 = d["ev1"], d["ev2"], d["ev3"]
    vecs1, vecs2, vecs3 = d["vecs1"], d["vecs2"], d["vecs3"]
    gx, gy = d["gx"], d["gy"]
    Z_l1_n, Z_mo_n = d["Z_l1_n"], d["Z_mo_n"]
    traj_xy = d["traj_xy"]
    P_gt, P_kab, P_mogn = d["P_gt"], d["P_kab"], d["P_mogn"]
    pick = int(d["pick"])
    err_kab = float(d["err_kab"])
    err_init = float(d["err_init"])
    err_mogn = float(d["err_mogn"])

    fig = plt.figure(figsize=(14.0, 7.5), dpi=300)
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        height_ratios=[0.92, 1.18],
        hspace=0.14, wspace=0.36,
        left=0.060, right=0.975, top=0.915, bottom=0.085
    )

    # Top row: analytical 3D real spherical harmonics
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    plot_sh_surface(ax1, nx, ny, nz, sh1, ev1, vecs1, CMAP_L1, "a", r"$l=1$ Dipole Irrep", elev=16, azim=32, align_blind_to_z=True)

    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    plot_sh_surface(ax2, nx, ny, nz, sh2, ev2, vecs2, CMAP_L2, "b", r"$l=2$ Optimal Biaxial (LogDet)", elev=28, azim=35)

    ax3 = fig.add_subplot(gs[0, 2], projection="3d")
    plot_sh_surface(ax3, nx, ny, nz, sh3, ev3, vecs3, CMAP_L3, "c", r"$l=3$ Anti-Coherent Tetrahedral", elev=22, azim=34)

    # Bottom-left (d): Real QM9 l=1 energy landscape
    ax4 = fig.add_subplot(gs[1, 0])
    levels = np.linspace(0.0, 1.0, 21)
    cf1 = ax4.contourf(gx, gy, Z_l1_n, levels=levels, cmap=CMAP_ENERGY_L1)
    ax4.contour(gx, gy, Z_l1_n, levels=np.linspace(0.05, 0.95, 10), colors="white", linewidths=0.45, alpha=0.55)
    ax4.scatter([0], [0], s=135, marker="*", color=TEAL_MD, edgecolors=INK, linewidths=0.75, zorder=5,
                label=r"Ground Truth $R^*$")
    min_i = np.unravel_index(np.argmin(Z_l1_n), Z_l1_n.shape)
    ax4.scatter([gx[min_i]], [gy[min_i]], s=72, marker="X", color=CORAL, edgecolors="white", linewidths=0.8, zorder=6,
                label=r"$l=1$ Minimum (Drifted)")
    ax4.set_xlabel(r"Tangent Angle $\theta_1$ ($^\circ$)", fontsize=11.5, fontweight="bold", color=INK)
    ax4.set_ylabel(r"Tangent Angle $\theta_2$ ($^\circ$)", fontsize=11.5, fontweight="bold", color=INK)
    ax4.set_xlim(-45, 45)
    ax4.set_ylim(-45, 45)
    ax4.set_aspect("equal", adjustable="box")
    ax4.set_title(
        r"Real QM9 $\mathrm{SO}(3)$ Energy: Baseline Kabsch ($l=1$)" + "\nAnisotropic Valley, Drifted Minimum",
        fontsize=11.6, fontweight="bold", color=INK, pad=7
    )
    ax4.text(-0.17, 1.16, "d", transform=ax4.transAxes, fontsize=14.0, fontweight="bold", color=INK, va="top")
    ax4.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, edgecolor=BOX_EC, fontsize=9.6)
    cb1 = plt.colorbar(cf1, ax=ax4, fraction=0.046, pad=0.035, ticks=[0.0, 0.25, 0.50, 0.75, 1.0])
    cb1.ax.tick_params(labelsize=9.6)
    cb1.set_label("Normalized Energy", fontsize=10.0, color=GREY, labelpad=3)

    # Bottom-mid (e): Real QM9 MOGN l=1,2,3 energy landscape + 3-step GN trajectory
    ax5 = fig.add_subplot(gs[1, 1])
    cf2 = ax5.contourf(gx, gy, Z_mo_n, levels=levels, cmap=CMAP_ENERGY_MO)
    ax5.contour(gx, gy, Z_mo_n, levels=np.linspace(0.05, 0.95, 10), colors="white", linewidths=0.45, alpha=0.50)
    ax5.scatter([0], [0], s=135, marker="*", color=GOLD, edgecolors=INK, linewidths=0.75, zorder=6,
                label=r"Ground Truth $R^*$")
    tx = traj_xy[:, 0]
    ty = traj_xy[:, 1]
    ax5.plot(tx, ty, "-o", color=GOLD, linewidth=2.3, markersize=5.8, markeredgecolor=INK,
             markeredgewidth=0.75, zorder=7, label="MOGN 3-Step Trajectory")
    for k in range(len(tx) - 1):
        ax5.annotate(
            "", xy=(tx[k + 1], ty[k + 1]), xytext=(tx[k], ty[k]),
            arrowprops=dict(arrowstyle="->", color=GOLD, lw=2.0, shrinkA=3, shrinkB=4),
            zorder=8
        )

    # Clean non-overlapping callout pills for Init and Step 3
    init_x, init_y = float(tx[0]), float(ty[0])
    end_x, end_y = float(tx[-1]), float(ty[-1])
    init_tx = min(max(init_x + 4.0, -34.0), 16.0)
    init_ty = init_y + 12.0 if init_y < 24.0 else init_y - 14.0
    ax5.annotate(
        rf"Init ({err_init:.1f}$^\circ$)",
        xy=(init_x, init_y), xytext=(init_tx - 3.0, init_ty + 2.0),
        color="white", fontsize=9.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=INK, edgecolor=GOLD, lw=0.8, alpha=0.90),
        arrowprops=dict(arrowstyle="-", color=GOLD, lw=1.1),
        zorder=9
    )
    end_tx = max(end_x + 4.0, 4.0)
    end_ty = end_y - 18.0 if end_y > -22.0 else end_y + 15.0
    ax5.annotate(
        rf"Step 3 ({err_mogn:.1f}$^\circ$)",
        xy=(end_x, end_y), xytext=(end_tx, end_ty),
        color=TEAL, fontsize=9.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=TEAL, lw=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=1.1),
        zorder=9
    )

    ax5.set_xlabel(r"Tangent Angle $\theta_1$ ($^\circ$)", fontsize=11.5, fontweight="bold", color=INK)
    ax5.set_ylabel(r"Tangent Angle $\theta_2$ ($^\circ$)", fontsize=11.5, fontweight="bold", color=INK)
    ax5.set_xlim(-45, 45)
    ax5.set_ylim(-45, 45)
    ax5.set_aspect("equal", adjustable="box")
    ax5.set_title(
        r"Real QM9 $\mathrm{SO}(3)$ Energy: MOGN ($l=1,2,3$)" + "\nSharp Isotropic Gram-Hessian Bowl",
        fontsize=11.6, fontweight="bold", color=INK, pad=7
    )
    ax5.text(-0.17, 1.16, "e", transform=ax5.transAxes, fontsize=14.0, fontweight="bold", color=INK, va="top")
    ax5.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, edgecolor=BOX_EC, fontsize=9.6)
    cb2 = plt.colorbar(cf2, ax=ax5, fraction=0.046, pad=0.035, ticks=[0.0, 0.25, 0.50, 0.75, 1.0])
    cb2.ax.tick_params(labelsize=9.6)
    cb2.set_label("Normalized Energy", fontsize=10.0, color=GREY, labelpad=3)

    # Bottom-right (f): 3D heavy-atom registration overlay
    ax6 = fig.add_subplot(gs[1, 2], projection="3d")
    plot_molecule_3d(ax6, P_gt, P_kab, P_mogn, err_kab, err_mogn, pick)

    for ext in ("pdf", "png"):
        out_p = os.path.join(OUT_DIR, f"fig1_gram_geometry_v5.{ext}")
        fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Using font: {SERIF_FONT}")
    print(f"Saved fig1_gram_geometry_v5.{{pdf,png}} (pick=#{pick}, kab={err_kab:.1f} deg, init={err_init:.1f} deg, mogn={err_mogn:.1f} deg)")


if __name__ == "__main__":
    main()
