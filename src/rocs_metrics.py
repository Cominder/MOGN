"""
rocs_metrics.py — Exact Grant & Pickup (ROCS) Analytical Gaussian 3D Shape Tanimoto,
6D Pharmacophore Color Tanimoto, ROCS ComboTanimoto, and PCA-Inertia (4-way) Baseline.
"""
import math
import numpy as np
import torch


P_SHAPE = 2.7
ALPHA_COLOR = 1.0
P_COLOR = 1.0

# 4 proper right-handed sign-flip matrices in SO(3) for PCA principal axes (Klein 4-group V_4)
SIGN_FLIPS_4 = np.array([
    [[ 1.0,  0.0,  0.0], [ 0.0,  1.0,  0.0], [ 0.0,  0.0,  1.0]],
    [[ 1.0,  0.0,  0.0], [ 0.0, -1.0,  0.0], [ 0.0,  0.0, -1.0]],
    [[-1.0,  0.0,  0.0], [ 0.0,  1.0,  0.0], [ 0.0,  0.0, -1.0]],
    [[-1.0,  0.0,  0.0], [ 0.0, -1.0,  0.0], [ 0.0,  0.0,  1.0]],
], dtype=np.float64)


def vdw_to_alpha(radii: np.ndarray, p: float = P_SHAPE) -> np.ndarray:
    """Grant & Pickup (1995) Gaussian exponent: alpha_i = pi * (3 p / (4 pi r_i^3))^(2/3)."""
    r = np.asarray(radii, dtype=np.float64)
    return math.pi * np.power(3.0 * p / (4.0 * math.pi * (r ** 3)), 2.0 / 3.0)


def gaussian_shape_overlap_np(pos_a: np.ndarray, alpha_a: np.ndarray,
                              pos_b: np.ndarray, alpha_b: np.ndarray,
                              p: float = P_SHAPE) -> float:
    """
    Exact Grant & Pickup analytical Gaussian volume overlap:
      V_AB = sum_{i in A, j in B} p^2 * (pi / (alpha_i + alpha_j))^(3/2)
             * exp(-(alpha_i * alpha_j / (alpha_i + alpha_j)) * ||x_i - y_j||^2)
    """
    xa = np.asarray(pos_a, dtype=np.float64)
    xb = np.asarray(pos_b, dtype=np.float64)
    aa = np.asarray(alpha_a, dtype=np.float64)[:, None]  # (Na, 1)
    ab = np.asarray(alpha_b, dtype=np.float64)[None, :]  # (1, Nb)

    diff = xa[:, None, :] - xb[None, :, :]  # (Na, Nb, 3)
    d2 = np.sum(diff * diff, axis=-1)       # (Na, Nb)
    asum = aa + ab
    pref = (p * p) * np.power(math.pi / asum, 1.5)
    expo = np.exp(-(aa * ab / asum) * d2)
    return float(np.sum(pref * expo))


def shape_tanimoto_np(pos_a: np.ndarray, alpha_a: np.ndarray,
                      pos_b: np.ndarray, alpha_b: np.ndarray,
                      vaa: float = None, vbb: float = None) -> float:
    """Exact ROCS analytical 3D Shape Tanimoto in [0, 1]."""
    if vaa is None:
        vaa = gaussian_shape_overlap_np(pos_a, alpha_a, pos_a, alpha_a)
    if vbb is None:
        vbb = gaussian_shape_overlap_np(pos_b, alpha_b, pos_b, alpha_b)
    vab = gaussian_shape_overlap_np(pos_a, alpha_a, pos_b, alpha_b)
    denom = vaa + vbb - vab
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(vab / denom, 0.0, 1.0))


def gaussian_color_overlap_np(cpos_a: np.ndarray, ctype_a: np.ndarray,
                              cpos_b: np.ndarray, ctype_b: np.ndarray,
                              alpha_c: float = ALPHA_COLOR, p_c: float = P_COLOR) -> float:
    """Exact Gaussian overlap over matched 6D pharmacophore feature types."""
    if len(cpos_a) == 0 or len(cpos_b) == 0:
        return 0.0
    xa = np.asarray(cpos_a, dtype=np.float64)
    xb = np.asarray(cpos_b, dtype=np.float64)
    ta = np.asarray(ctype_a, dtype=np.int64)[:, None]
    tb = np.asarray(ctype_b, dtype=np.int64)[None, :]
    match = (ta == tb)
    if not np.any(match):
        return 0.0
    diff = xa[:, None, :] - xb[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    pref = (p_c * p_c) * math.pow(math.pi / (2.0 * alpha_c), 1.5)
    expo = np.exp(-0.5 * alpha_c * d2) * match
    return float(pref * np.sum(expo))


def color_tanimoto_np(cpos_a: np.ndarray, ctype_a: np.ndarray,
                      cpos_b: np.ndarray, ctype_b: np.ndarray,
                      caa: float = None, cbb: float = None) -> float:
    """Exact 3D Pharmacophore (Color) Tanimoto in [0, 1]."""
    if len(cpos_a) == 0 and len(cpos_b) == 0:
        return 0.0
    if caa is None:
        caa = gaussian_color_overlap_np(cpos_a, ctype_a, cpos_a, ctype_a)
    if cbb is None:
        cbb = gaussian_color_overlap_np(cpos_b, ctype_b, cpos_b, ctype_b)
    cab = gaussian_color_overlap_np(cpos_a, ctype_a, cpos_b, ctype_b)
    denom = caa + cbb - cab
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(cab / denom, 0.0, 1.0))


def combo_tanimoto_np(pos_a, alpha_a, cpos_a, ctype_a,
                      pos_b, alpha_b, cpos_b, ctype_b,
                      vaa=None, vbb=None, caa=None, cbb=None):
    """Returns (T_shape, T_color, T_combo)."""
    ts = shape_tanimoto_np(pos_a, alpha_a, pos_b, alpha_b, vaa=vaa, vbb=vbb)
    tc = color_tanimoto_np(cpos_a, ctype_a, cpos_b, ctype_b, caa=caa, cbb=cbb)
    return ts, tc, ts + tc


def rotation_error_deg_np(R_pred: np.ndarray, R_true: np.ndarray) -> float:
    """Exact SO(3) geodesic rotation error in degrees."""
    rel = R_pred.T @ R_true
    tr = float(np.trace(rel))
    cos_t = float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def _principal_axes_right_handed(pos: np.ndarray) -> np.ndarray:
    """
    Compute sorted principal axes of the covariance/inertia tensor as columns of U in SO(3).
    pos is assumed centered (N, 3). Eigenvalues sorted descending (largest variance = axis 0).
    """
    X = np.asarray(pos, dtype=np.float64)
    X0 = X - X.mean(axis=0, keepdims=True)
    cov = (X0.T @ X0) / max(len(X0), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending by eigenvalue (equivalent to ascending principal moment of inertia)
    order = np.argsort(eigvals)[::-1]
    U = eigvecs[:, order]
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1.0
    return U


def pca_inertia_4way_align(pos_query: np.ndarray, alpha_query: np.ndarray,
                           pos_ref: np.ndarray, alpha_ref: np.ndarray,
                           vaa: float = None, vbb: float = None):
    """
    Exact PCA-Inertia (4-way) unlearned geometric l=2 baseline:
    Aligns principal axes of query to reference, evaluates all 4 right-handed sign flips,
    and selects the proper rotation R in SO(3) maximizing analytical 3D Shape Tanimoto!
    Returns: (best_R (3,3), best_T_shape).
    """
    Uq = _principal_axes_right_handed(pos_query)
    Ur = _principal_axes_right_handed(pos_ref)
    if vaa is None:
        vaa = gaussian_shape_overlap_np(pos_query, alpha_query, pos_query, alpha_query)
    if vbb is None:
        vbb = gaussian_shape_overlap_np(pos_ref, alpha_ref, pos_ref, alpha_ref)

    best_R = None
    best_ts = -1.0
    for S in SIGN_FLIPS_4:
        R = Ur @ S @ Uq.T  # maps query -> ref: x_al = x_q @ R.T
        pos_al = pos_query @ R.T
        ts = shape_tanimoto_np(pos_al, alpha_query, pos_ref, alpha_ref, vaa=vaa, vbb=vbb)
        if ts > best_ts:
            best_ts = ts
            best_R = R
    return best_R.astype(np.float32), float(best_ts)


@torch.no_grad()
def batched_combo_tanimoto_torch(pos_a: torch.Tensor, alpha_a: torch.Tensor, mask_a: torch.Tensor,
                                 cpos_a: torch.Tensor, ctype_a: torch.Tensor, cmask_a: torch.Tensor,
                                 pos_b: torch.Tensor, alpha_b: torch.Tensor, mask_b: torch.Tensor,
                                 cpos_b: torch.Tensor, ctype_b: torch.Tensor, cmask_b: torch.Tensor):
    """
    Fast batched GPU/CPU exact Grant & Pickup T_shape, T_color, T_combo.
    pos_a, pos_b: (B, N, 3), alpha_*: (B, N), mask_*: (B, N) in {0,1}
    cpos_*: (B, M, 3), ctype_*: (B, M) int, cmask_*: (B, M) in {0,1}
    """
    def _shape_ov(xa, aa, ma, xb, ab, mb):
        diff = xa.unsqueeze(2) - xb.unsqueeze(1)            # (B, Na, Nb, 3)
        d2 = (diff * diff).sum(dim=-1)                      # (B, Na, Nb)
        asum = (aa.unsqueeze(2) + ab.unsqueeze(1)).clamp(min=1e-6)
        aprod = aa.unsqueeze(2) * ab.unsqueeze(1)
        pref = (P_SHAPE ** 2) * torch.pow(math.pi / asum, 1.5)
        expo = torch.exp(-(aprod / asum) * d2)
        pair_m = ma.unsqueeze(2) * mb.unsqueeze(1)
        return (pref * expo * pair_m).sum(dim=(-1, -2))

    vaa = _shape_ov(pos_a, alpha_a, mask_a, pos_a, alpha_a, mask_a)
    vbb = _shape_ov(pos_b, alpha_b, mask_b, pos_b, alpha_b, mask_b)
    vab = _shape_ov(pos_a, alpha_a, mask_a, pos_b, alpha_b, mask_b)
    t_shape = (vab / (vaa + vbb - vab).clamp(min=1e-12)).clamp(0.0, 1.0)

    def _color_ov(xa, ta, ma, xb, tb, mb):
        diff = xa.unsqueeze(2) - xb.unsqueeze(1)
        d2 = (diff * diff).sum(dim=-1)
        match = (ta.unsqueeze(2) == tb.unsqueeze(1)).float()
        pair_m = ma.unsqueeze(2) * mb.unsqueeze(1) * match
        pref = (P_COLOR ** 2) * math.pow(math.pi / (2.0 * ALPHA_COLOR), 1.5)
        return (pref * torch.exp(-0.5 * ALPHA_COLOR * d2) * pair_m).sum(dim=(-1, -2))

    caa = _color_ov(cpos_a, ctype_a, cmask_a, cpos_a, ctype_a, cmask_a)
    cbb = _color_ov(cpos_b, ctype_b, cmask_b, cpos_b, ctype_b, cmask_b)
    cab = _color_ov(cpos_a, ctype_a, cmask_a, cpos_b, ctype_b, cmask_b)
    denom_c = caa + cbb - cab
    t_color = torch.where(denom_c > 1e-12, (cab / denom_c.clamp(min=1e-12)).clamp(0.0, 1.0),
                          torch.zeros_like(t_shape))
    return t_shape, t_color, t_shape + t_color
