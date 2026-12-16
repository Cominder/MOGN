"""
make_toc_v5_planB.py  --  Plan B variant of JCIM Table-of-Contents Graphic (chemist-friendly spherical harmonic orbitals).
Does NOT modify make_toc_v5.py, TOC_Graphic_v5.*, or any original paper figure/code.

Plan B visual change (center panel top):
  - Left:  l=1 p_z dipole (+ Coral / - Navy lobes) with vertical dashed symmetry axis
           and curved axial-rotation arrow showing unobservable axial spin (Blind axis, kappa=inf).
  - Right: l=3 tetrahedral spherical harmonic (Y_{3,-2} ~ xyz, alternating Teal / Navy 3D-projected lobes)
           inscribed inside a dashed isotropic sensitivity sphere (Isotropic, kappa=1).

Spec (ACS / JCIM): 3.25 x 1.75 in (8.25 x 4.45 cm), >= 300 dpi raster + vector PDF, min font >= 6 pt.
Outputs: TOC_Graphic_v5_planB.{pdf,png,_300dpi.tiff,_600dpi.tiff} in figures_redraw/.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Arc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "figures_out")
V4_JSON = os.path.join(ROOT, "results_json", "jcim_v4_start_sweep_results.json")
SDF_DIR = os.path.join(ROOT, "data", "showcases", "case_5_KH8_A_1201-6rsd_PF07714")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- typography
_avail = {f.name for f in fm.fontManager.ttflist}
SERIF = next((n for n in ("Times New Roman", "Liberation Serif", "STIXGeneral") if n in _avail), "serif")
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [SERIF, "STIXGeneral"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 1.6,
    "ytick.major.size": 1.6,
})
print("Using font:", SERIF)

# ---------------------------------------------------------------- palette
INK = "#0B1B2B"
GREY = "#475569"
SLATE = "#7B8CA3"
TEAL = "#0E7C73"
TEAL_MD = "#2AA198"
TEAL_HI = "#81D4CC"
CORAL = "#D2491B"
CORAL_MD = "#E66C3E"
CORAL_HI = "#F6B094"
AMBER = "#D98A06"
NAVY = "#1F3A8A"
BLUE = "#2B6CB0"
BLUE_HI = "#7FB3E0"
BOX_EDGE = "#C5CEDB"

W, H = 3.25, 1.75
FS = 6.2
FS_H = 6.9

fig = plt.figure(figsize=(W, H), dpi=300)
fig.patch.set_facecolor("white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def inset(x0, y0, w, h, **kw):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)


def panel(x0, y0, w, h, edge=BOX_EDGE, lw=0.7, face="white"):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=1))


def teardrop_poly(cx, cy, dx, dy, length, width_ratio=0.52, n=48):
    """Smooth vector teardrop lobe anchored at (cx, cy) pointing along unit (dx, dy)."""
    t = np.linspace(0, np.pi, n)
    # Polar rose-like smooth orbital lobe: r(t) = length * sin(t)^1.05
    u = length * (np.sin(t) ** 1.0) * np.sin(t)         # along axis [0, length]
    v = length * width_ratio * (np.sin(t) ** 1.25) * np.cos(t)  # perpendicular
    # Build closed contour: top half (+v) then bottom half (-v)
    u_full = np.concatenate([u, u[::-1]])
    v_full = np.concatenate([v, -v[::-1]])
    # Perpendicular unit vector
    px, py = -dy, dx
    xs = cx + u_full * dx + v_full * px
    ys = cy + u_full * dy + v_full * py
    return np.column_stack([xs, ys])


# ---------------------------------------------------------------- molecule helpers
def parse_sdf(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    n_atoms = int(lines[3][0:3]); n_bonds = int(lines[3][3:6])
    xyz, el = [], []
    for i in range(4, 4 + n_atoms):
        p = lines[i].split()
        xyz.append([float(p[0]), float(p[1]), float(p[2])]); el.append(p[3])
    bonds = [(int(lines[i][0:3]) - 1, int(lines[i][3:6]) - 1) for i in range(4 + n_atoms, 4 + n_atoms + n_bonds)]
    xyz = np.array(xyz)
    keep = [i for i, e in enumerate(el) if e != "H"]
    mp = {o: n for n, o in enumerate(keep)}
    return xyz[keep], [el[i] for i in keep], [(mp[a], mp[b]) for a, b in bonds if a in mp and b in mp]


def rot_axis_angle(axis, deg):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def draw_mol(a, xy, z, bonds, color, lw=0.9, alpha=1.0, dot=5.0):
    zn = (z - z.min()) / (np.ptp(z) + 1e-9)
    for (i, j) in bonds:
        d_ = 0.5 * (zn[i] + zn[j])
        a.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=color, lw=lw * (0.75 + 0.55 * d_),
               alpha=alpha * (0.55 + 0.45 * d_), solid_capstyle="round", zorder=2)
    a.scatter(xy[:, 0], xy[:, 1], s=dot * (0.6 + 0.8 * zn), color=color, alpha=alpha, edgecolors="none", zorder=3)


# ---------------------------------------------------------------- load real ligands (LOBSTER PF07714 kinase case)
ref_x, ref_e, ref_b = parse_sdf(os.path.join(SDF_DIR, "ref_crystal.sdf"))
q_gt_x, q_e, q_b = parse_sdf(os.path.join(SDF_DIR, "query_crystal_oracle.sdf"))
q_mogn_x, _, _ = parse_sdf(os.path.join(SDF_DIR, "query_mogn_o24_pure.sdf"))

mu = ref_x.mean(0)
_, _, vh = np.linalg.svd(ref_x - mu, full_matrices=False)
P = vh[:3].T
VIEW = rot_axis_angle([1, 0.3, 0], 28)


def proj(x, center):
    r = ((x - center) @ P) @ VIEW.T
    return r[:, :2], r[:, 2]


rng = np.random.default_rng(7)
ref_xy0, _ = proj(ref_x, mu)
ref_area = np.prod(np.ptp(ref_xy0, axis=0))
best = None
for _ in range(400):
    Rr = rand_rot(rng)
    ang = np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
    if ang < 110:
        continue
    xyc, _ = proj((q_gt_x - q_gt_x.mean(0)) @ Rr.T + mu, mu)
    area = np.prod(np.ptp(xyc, axis=0))
    score = abs(area - 1.05 * ref_area)
    if best is None or score < best[0]:
        best = (score, Rr, ang)
R_rand = best[1]

# =========================================================================== TITLE
ax.text(W / 2, 1.675, "Multi-order Gram\u2013Hessian decoding for cross-scaffold ligand overlay",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK, zorder=5)

Y0, HH = 0.06, 1.50
YHDR = Y0 + HH - 0.095

X1, W1 = 0.05, 0.80
X2, W2 = X1 + W1 + 0.13, 1.05
X3, W3 = X2 + W2 + 0.13, 1.06

# =========================================================================== PANEL 1  (input)
panel(X1, Y0, W1, HH)
ax.text(X1 + W1 / 2, YHDR, "Input ligands", ha="center", va="center", fontsize=FS_H, fontweight="bold", color=NAVY, zorder=5)

lim = 1.12 * max(np.abs(ref_xy0).max(), 1)
XL, YL = lim * 1.30, lim * 0.80

a_ref = inset(X1 + 0.04, 0.80, W1 - 0.08, 0.56)
a_ref.axis("off")
xy, z = proj(ref_x, mu)
draw_mol(a_ref, xy, z, ref_b, SLATE, lw=1.05, dot=5.5)
a_ref.set_xlim(-XL, XL); a_ref.set_ylim(-YL, YL); a_ref.set_aspect("equal")
ax.text(X1 + W1 / 2, 0.745, "Reference scaffold", ha="center", va="center", fontsize=FS, color=GREY, zorder=5)

q_rand = (q_gt_x - q_gt_x.mean(0)) @ R_rand.T + mu
a_q = inset(X1 + 0.04, 0.215, W1 - 0.08, 0.56)
a_q.axis("off")
xyq, zq = proj(q_rand, mu)
draw_mol(a_q, xyq, zq, q_b, CORAL, lw=1.05, dot=5.5)
a_q.set_xlim(-XL, XL); a_q.set_ylim(-YL, YL); a_q.set_aspect("equal")
ax.text(X1 + W1 / 2, 0.145, "Query, random pose", ha="center", va="center", fontsize=FS, color=GREY, zorder=5)

# =========================================================================== PANEL 2  (method -- PLAN B)
panel(X2, Y0, W2, HH, edge=TEAL, lw=1.0)
ax.text(X2 + W2 / 2, YHDR, "MOGN head", ha="center", va="center", fontsize=FS_H, fontweight="bold", color=TEAL, zorder=5)

cxL, cxR = X2 + 0.27, X2 + W2 - 0.27
gy = 1.180

# --- Plan B Left: p_z Dipole (+ Coral / - Navy lobes) + vertical dashed symmetry axis + clean waist spin arrow ---
# Vertical dashed blind axis (piercing cleanly through dipole)
ax.plot([cxL, cxL], [gy - 0.140, gy + 0.145], color=CORAL, lw=0.85, ls=(0, (2.2, 1.4)), zorder=2)

# Back half of smooth perspective spin loop around the equatorial waist (behind the dipole)
rx_s, ry_s = 0.110, 0.030
th_back = np.linspace(np.radians(15), np.radians(165), 60)
ax.plot(cxL + rx_s * np.cos(th_back), gy + ry_s * np.sin(th_back),
        color=GREY, lw=0.65, ls=(0, (1.8, 1.2)), zorder=2.4)

# Upper +p_z lobe (Coral with subtle highlight for 3D depth)
L_p = 0.116
poly_up = teardrop_poly(cxL, gy, 0.0, 1.0, L_p, width_ratio=0.72)
ax.add_patch(Polygon(poly_up, closed=True, facecolor=CORAL_MD, edgecolor=CORAL, lw=0.65, zorder=3))
ax.add_patch(Circle((cxL - 0.012, gy + 0.068), 0.021, facecolor=CORAL_HI, edgecolor="none", alpha=0.55, zorder=3.2))

# Lower -p_z lobe (Blue-Navy with subtle highlight)
poly_dn = teardrop_poly(cxL, gy, 0.0, -1.0, L_p, width_ratio=0.72)
ax.add_patch(Polygon(poly_dn, closed=True, facecolor=BLUE, edgecolor=NAVY, lw=0.65, zorder=3))
ax.add_patch(Circle((cxL - 0.012, gy - 0.065), 0.021, facecolor=BLUE_HI, edgecolor="none", alpha=0.45, zorder=3.2))

# Front half of smooth spin loop crossing cleanly across the pinched equatorial waist + crisp vector arrowhead!
th_front = np.linspace(np.radians(190), np.radians(345), 80)
fx = cxL + rx_s * np.cos(th_front)
fy = gy + ry_s * np.sin(th_front)
ax.plot(fx, fy, color=INK, lw=0.85, solid_capstyle="round", zorder=4.5)
# Exact tangent vector at front end for crisp triangular arrowhead (zero FancyArrowPatch shrink distortion)
tx_v = fx[-1] - fx[-3]
ty_v = fy[-1] - fy[-3]
tn = np.hypot(tx_v, ty_v) + 1e-12
tx_u, ty_u = tx_v / tn, ty_v / tn
nx_u, ny_u = -ty_u, tx_u
ah_len, ah_w = 0.026, 0.013
tip = np.array([fx[-1] + 0.008 * tx_u, fy[-1] + 0.008 * ty_u])
base_c = tip - ah_len * np.array([tx_u, ty_u])
tri = np.vstack([tip, base_c + ah_w * np.array([nx_u, ny_u]), base_c - ah_w * np.array([nx_u, ny_u])])
ax.add_patch(Polygon(tri, closed=True, facecolor=INK, edgecolor="none", zorder=5))

# --- Plan B Right: l=3 Tetrahedral Harmonic (Y_{3,-2} ~ xyz, 8 projected 3D lobes) + dashed isotropic sphere ---
# Dashed isotropic sphere envelope (kappa = 1)
R_env = 0.138
ax.add_patch(Circle((cxR, gy), R_env, facecolor="#EFFAF8", edgecolor=TEAL,
                    lw=0.75, ls=(0, (2.2, 1.4)), zorder=2))

# 8 tetrahedral/octant directions (+/-1, +/-1, +/-1)/sqrt(3) with sign = x*y*z
R_v3 = rot_axis_angle([0, 1, 0], 26) @ rot_axis_angle([1, 0, 0], -22)
lobe_specs = []
for sx in (-1, 1):
    for sy in (-1, 1):
        for sz in (-1, 1):
            v3 = np.array([sx, sy, sz], float) / np.sqrt(3.0)
            vp = R_v3 @ v3
            sgn = sx * sy * sz
            lobe_specs.append((vp[2], vp[0], vp[1], sgn))

# Painter's algorithm: draw back lobes first, front lobes on top
lobe_specs.sort(key=lambda t: t[0])
for depth_z, px, py, sgn in lobe_specs:
    proj_len = np.hypot(px, py)
    if proj_len < 1e-4:
        continue
    ux, uy = px / proj_len, py / proj_len
    # Lobe visual length scales cleanly with foreshortening
    L_lobe = R_env * (0.34 + 0.62 * proj_len)
    w_rat = 0.44 + 0.18 * (1.0 - proj_len)
    is_front = depth_z >= 0.0
    if sgn > 0:
        fc = TEAL_MD if is_front else "#67BFB7"
        ec = TEAL if is_front else "#3E9189"
        hi = TEAL_HI
    else:
        fc = BLUE if is_front else "#6C95C8"
        ec = NAVY if is_front else "#4A6FA0"
        hi = BLUE_HI
    al = 0.96 if is_front else 0.72
    zord = 3.6 if is_front else 2.7
    poly_l = teardrop_poly(cxR, gy, ux, uy, L_lobe, width_ratio=w_rat, n=36)
    ax.add_patch(Polygon(poly_l, closed=True, facecolor=fc, edgecolor=ec, lw=0.48, alpha=al, zorder=zord))
    if is_front:
        ax.add_patch(Circle((cxR + 0.56 * L_lobe * ux, gy + 0.56 * L_lobe * uy), 0.015,
                            facecolor=hi, edgecolor="none", alpha=0.45, zorder=zord + 0.1))

# Subtle center node
ax.plot(cxR, gy, "o", color=INK, ms=1.2, zorder=4.2)

ax.text(cxL, 0.985, r"$l=1$ ($\kappa\!=\!\infty$)", ha="center", va="center", fontsize=6.0, color=CORAL, fontweight="bold", zorder=5)
ax.text(cxR, 0.985, r"$l=3,4$ ($\kappa\!=\!1$)", ha="center", va="center", fontsize=6.0, color=TEAL, fontweight="bold", zorder=5)
ax.text(cxL, 0.895, "Blind axis", ha="center", va="center", fontsize=6.0, color=GREY, zorder=5)
ax.text(cxR, 0.895, "Isotropic", ha="center", va="center", fontsize=6.0, color=GREY, zorder=5)

# --- loss landscapes with Gauss-Newton trajectory ---
cmapL = LinearSegmentedColormap.from_list("cl", ["#E26B3F", "#F2A27E", "#F9D3C0", "#FDF0E9", "#FFFFFF"])
cmapR = LinearSegmentedColormap.from_list("cr", ["#2C9C91", "#6FC4BB", "#A9DDD7", "#DDF2EF", "#FFFFFF"])
g = np.linspace(-1, 1, 200)
XX, YY = np.meshgrid(g, g)
LEV = np.array([0.0, 0.03, 0.08, 0.16, 0.30, 0.50, 0.80, 1.20, 1.80, 2.6])


def landscape(a, Z, cmap, edge, traj, end_marker):
    a.contourf(XX, YY, Z, levels=LEV, cmap=cmap, extend="max")
    a.contour(XX, YY, Z, levels=LEV[1:], colors=edge, linewidths=0.25, alpha=0.5)
    tx, ty = zip(*traj)
    a.plot(tx, ty, "-", color=INK, lw=0.7, zorder=4)
    a.plot(tx[:-1], ty[:-1], "o", color="#F5B400", ms=1.9, mec=INK, mew=0.3, zorder=5)
    if end_marker:
        a.plot(tx[-1], ty[-1], marker="X", color=CORAL, ms=3.3, mec=INK, mew=0.35, zorder=6, ls="none")
    a.set_xticks([]); a.set_yticks([]); a.set_xlim(-1, 1); a.set_ylim(-1, 1)
    for sp in a.spines.values():
        sp.set_edgecolor(edge); sp.set_linewidth(0.6)


th = np.radians(32)
u = XX * np.cos(th) + YY * np.sin(th); v = -XX * np.sin(th) + YY * np.cos(th)
Z_L = (u / 1.35) ** 2 + (v / 0.36) ** 2
traj_L = [(-0.74, 0.60), (-0.26, 0.60), (-0.38, 0.22), (0.10, 0.30), (0.02, -0.04), (0.38, -0.12)]
CW, CH = 0.47, 0.40
aL = inset(X2 + 0.03, 0.375, CW, CH)
landscape(aL, Z_L, cmapL, CORAL, traj_L, True)
aL.plot(0, 0, marker="*", color="white", ms=4.6, mec=INK, mew=0.35, zorder=6)

Z_R = XX ** 2 + YY ** 2
traj_R = [(-0.70, 0.60), (-0.10, 0.07), (0.0, 0.0)]
aR = inset(X2 + W2 - 0.03 - CW, 0.375, CW, CH)
landscape(aR, Z_R, cmapR, TEAL, traj_R, False)
aR.plot(0, 0, marker="*", color="white", ms=5.0, mec=INK, mew=0.35, zorder=6)

ax.text(X2 + W2 / 2, 0.265, r"$H(R)=R\,H_{0}R^{\top}$", ha="center", va="center", fontsize=7.0, color=INK, zorder=5)
ax.text(X2 + W2 / 2, 0.140, r"GN-IFT $\cdot$ $O_{24}$ $\cdot$ $\mathrm{O}(3)$ parity", ha="center", va="center",
        fontsize=FS, color=GREY, zorder=5)

# =========================================================================== PANEL 3  (result)
panel(X3, Y0, W3, HH)
ax.text(X3 + W3 / 2, YHDR, "Aligned overlay", ha="center", va="center", fontsize=FS_H, fontweight="bold", color=NAVY, zorder=5)

a_ov = inset(X3 + 0.05, 0.945, W3 - 0.10, 0.42)
a_ov.axis("off")
xr, zr = proj(ref_x, mu)
xa, za = proj(q_mogn_x, mu)
draw_mol(a_ov, xr, zr, ref_b, SLATE, lw=1.0, alpha=0.95, dot=4.5)
draw_mol(a_ov, xa, za, q_b, TEAL, lw=1.2, alpha=1.0, dot=5.5)
_all = np.vstack([xr, xa]); _c = 0.5 * (_all.min(0) + _all.max(0)); _h = 0.5 * (_all.max(0) - _all.min(0)) * 1.08
a_ov.set_xlim(_c[0] - _h[0], _c[0] + _h[0]); a_ov.set_ylim(_c[1] - _h[1], _c[1] + _h[1]); a_ov.set_aspect("equal", adjustable="box")

# --- start-budget curve (real data) ---
d = json.load(open(V4_JSON))
rc = d["rocs_grad"]["crystal"]; mc = d["mogn_3seed"]["crystal"]["summary"]
ks_r = ["1", "2", "4", "8", "24"]; ks_m = ["1", "2", "4", "8"]
yr = [rc[k]["all_combo"] for k in ks_r]
ym = [mc[k]["all_combo"]["mean"] for k in ks_m]
xs = np.arange(5)

lx = X3 + 0.07
ax.plot([lx, lx + 0.10], [0.885, 0.885], "-o", color=TEAL, lw=1.25, ms=2.2, zorder=5)
ax.text(lx + 0.135, 0.885, "MOGN", color=TEAL, fontsize=FS, fontweight="bold", ha="left", va="center", zorder=5)
lx2 = X3 + 0.60
ax.plot([lx2, lx2 + 0.10], [0.885, 0.885], "--s", color=AMBER, lw=0.9, ms=2.0, zorder=5)
ax.text(lx2 + 0.135, 0.885, "ROCS", color=AMBER, fontsize=FS, fontweight="bold", ha="left", va="center", zorder=5)

a_pl = inset(X3 + 0.255, 0.425, W3 - 0.35, 0.405)
a_pl.set_facecolor("none")
a_pl.plot(xs, yr, "--s", color=AMBER, lw=0.9, ms=2.2, zorder=3)
a_pl.plot(xs[:4], ym, "-o", color=TEAL, lw=1.25, ms=2.5, zorder=4)
a_pl.plot([2, 3], [ym[2], yr[3]], ":", color=NAVY, lw=0.8, zorder=2)
a_pl.set_xticks(xs); a_pl.set_xticklabels(ks_r, fontsize=6.0)
a_pl.set_yticks([1.03, 1.06, 1.09]); a_pl.set_yticklabels(["1.03", "1.06", "1.09"], fontsize=6.0)
a_pl.set_ylim(1.018, 1.099); a_pl.set_xlim(-0.35, 4.35)
a_pl.grid(axis="y", lw=0.25, alpha=0.5, color="#B8C2D0")
for s in ("top", "right"):
    a_pl.spines[s].set_visible(False)
a_pl.tick_params(pad=1.0, length=1.6)
a_pl.text(4.35, 1.036, r"MOGN $k\!=\!4$" "\n" r"$>\!$ ROCS $k\!=\!8$", color=NAVY, fontsize=6.0,
          ha="right", va="center", linespacing=1.02)

ax.text(X3 + W3 / 2, 0.268, r"Crystal Combo vs. $k$", ha="center", va="center", fontsize=FS, color=GREY, zorder=5)
ax.text(X3 + W3 / 2, 0.128, r"95% wins vs. O3A (flex.)", ha="center", va="center", fontsize=FS, color=INK, fontweight="bold",
        zorder=5)

# =========================================================================== flow arrows
for (xa0, xa1) in ((X1 + W1 + 0.006, X2 - 0.006), (X2 + W2 + 0.006, X3 - 0.006)):
    ax.add_patch(FancyArrowPatch((xa0, 0.80), (xa1, 0.80), arrowstyle="-|>", mutation_scale=7, lw=1.0,
                                 color=GREY, zorder=6, shrinkA=0, shrinkB=0))

# =========================================================================== save
base = os.path.join(OUT_DIR, "TOC_Graphic_v5_planB")
fig.savefig(base + ".pdf", dpi=300)
fig.savefig(base + ".png", dpi=300)
fig.savefig(base + "_600dpi.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(base + "_300dpi.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)

from PIL import Image
for p, dpi in ((base + ".png", 300), (base + "_300dpi.tiff", 300), (base + "_600dpi.tiff", 600)):
    im = Image.open(p)
    print(os.path.basename(p), im.size, "px ->", round(im.size[0] / dpi, 3), "x", round(im.size[1] / dpi, 3), "in")
print("Saved ->", OUT_DIR)
