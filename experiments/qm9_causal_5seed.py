"""
block1_qm9_causal_5seed.py
Route-A Block 1: QM9 Causal Controls, 5-Seed Statistics, Classical Baselines (PCA+ICP, SO(3) Grid Ceiling),
and O(3) Chirality/Mirror-Reflection Discrimination Experiment.

Addresses Peer-Review Critiques #1, #3, #4, #5, #7 directly on the exact Task R1 QM9 variable-size benchmark:
  - 3,000 train -> 2,000 unseen test molecules (9-29 atoms, pure 3D geometry, sigma=0.08, seed=42/999)
  - Classical zero-correspondence baselines: PCA-4way (Chamfer), PCA-4way + ICP, O24 + ICP
  - 5 seeds (0..4) across 8 neural configs:
      1_Kabsch_l1_base      : original linear l=1 Kabsch
      2_Kabsch_l1_aux       : Kabsch l=1 + EQUAL 0.25 cosine aux loss
      3_Kabsch_l1_finalTP   : Kabsch l=1 + final-layer CG TensorProduct (2x2->1, 2x3->1, 3x4->1) + aux loss
      4_MOGN_l1_ctrl        : MOGN l=1 only (Direct + O24!)
      5_MOGN_l12_Frob_Sym   : MOGN l=1,2 + Frobenius anisotropy on EXACT SAME matrices as LogDet
      6_MOGN_l12_LogDet     : MOGN l=1,2 + LogDet
      7_MOGN_l123_LogDet    : MOGN l=1..3 + LogDet
      8_MOGN_l1234_LogDet   : MOGN l=1..4 + LogDet (+ SO(3)-576 global energy ceiling)
  - Chirality / O(3) mirror-reflection discrimination test on chiral held-out QM9 molecules.
"""
import argparse
import json
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from torch_geometric.datasets import QM9

from mogn_head import (
    MOGNRegistrationHead,
    crlb_residual_scaled_deg,
    crlb_uncertainty_deg,
    geodesic_angle_deg,
    get_octahedral_O24,
    gram_cond_number,
    gram_logdet_loss,
    rotation_gram_matrix,
    svd_procrustes,
    wigner_D_gpu,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def random_so3_batch(B: int, device, gen=None) -> torch.Tensor:
    M = torch.randn(B, 3, 3, device=device, generator=gen)
    Q, R = torch.linalg.qr(M)
    d = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    d = torch.where(d == 0, torch.ones_like(d), d)
    Q = Q * d.unsqueeze(-2)
    det = torch.linalg.det(Q)
    Q[det < 0, :, 0] *= -1
    return Q


def load_full_variable_qm9(data_root: str, n_train: int = 3000, n_test: int = 2000,
                           max_atoms: int = 29, seed: int = 42):
    ds = QM9(root=data_root)
    z_map = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4}
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(ds), size=min(len(ds), (n_train + n_test) * 2), replace=False)
    pos_list, z_list, mask_list = [], [], []
    for idx in indices:
        data = ds[int(idx)]
        N = data.pos.shape[0]
        if N < 9 or N > max_atoms:
            continue
        p = data.pos.numpy().astype(np.float64)
        p = p - p.mean(axis=0, keepdims=True)
        p = p / (np.linalg.norm(p, axis=1).mean() + 1e-8)
        z = np.array([z_map.get(int(zi), 0) for zi in data.z.numpy()], dtype=np.int64)

        p_pad = np.zeros((max_atoms, 3), dtype=np.float32)
        z_pad = np.zeros((max_atoms,), dtype=np.int64)
        m_pad = np.zeros((max_atoms,), dtype=np.float32)
        p_pad[:N] = p.astype(np.float32)
        z_pad[:N] = z
        m_pad[:N] = 1.0
        pos_list.append(p_pad)
        z_list.append(z_pad)
        mask_list.append(m_pad)
        if len(pos_list) >= n_train + n_test:
            break

    pos_all = torch.tensor(np.stack(pos_list), dtype=torch.float32)
    z_all = torch.tensor(np.stack(z_list), dtype=torch.long)
    mask_all = torch.tensor(np.stack(mask_list), dtype=torch.float32)
    print(f"[QM9] Loaded {pos_all.shape[0]} variable-size molecules (avg atoms={mask_all.sum(1).mean():.1f})", flush=True)
    return (
        (pos_all[:n_train], z_all[:n_train], mask_all[:n_train]),
        (pos_all[n_train:], z_all[n_train:], mask_all[n_train:]),
    )


def make_qm9_test_pairs(te, noise_std: float = 0.08, seed: int = 999):
    pos, z, mask = te
    g = torch.Generator(device="cpu").manual_seed(seed)
    B, N, _ = pos.shape
    R0 = random_so3_batch(B, device="cpu", gen=g)
    R_rel = random_so3_batch(B, device="cpu", gen=g)
    ps = torch.einsum("bij,bnj->bni", R0, pos)
    pt = torch.einsum("bij,bnj->bni", R_rel, ps)
    ps = (ps + torch.randn(ps.shape, generator=g) * (noise_std * 0.5)) * mask.unsqueeze(-1)
    pt = (pt + torch.randn(pt.shape, generator=g) * noise_std) * mask.unsqueeze(-1)
    cnt = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
    ps = (ps - ps.sum(dim=1, keepdim=True) / cnt) * mask.unsqueeze(-1)
    pt = (pt - pt.sum(dim=1, keepdim=True) / cnt) * mask.unsqueeze(-1)
    return ps, z, mask, pt, z, mask, R_rel


# ==============================================================================
# Part A: Classical Correspondence-Free Baselines (PCA-4way, PCA+ICP, O24+ICP)
# ==============================================================================
SIGN_FLIPS_4 = np.array([
    [[ 1,  0,  0], [ 0,  1,  0], [ 0,  0,  1]],
    [[ 1,  0,  0], [ 0, -1,  0], [ 0,  0, -1]],
    [[-1,  0,  0], [ 0,  1,  0], [ 0,  0, -1]],
    [[-1,  0,  0], [ 0, -1,  0], [ 0,  0,  1]],
], dtype=np.float64)


def _principal_axes_rh(P: np.ndarray) -> np.ndarray:
    P0 = P - P.mean(axis=0, keepdims=True)
    cov = (P0.T @ P0) / max(len(P0), 1)
    ev, U = np.linalg.eigh(cov)
    U = U[:, np.argsort(ev)[::-1]]
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1.0
    return U


def _chamfer_sq(A: np.ndarray, B: np.ndarray) -> float:
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1)
    return float(0.5 * (d2.min(axis=1).mean() + d2.min(axis=0).mean()))


def _icp_from_init(P: np.ndarray, Q: np.ndarray, R0: np.ndarray, max_iter: int = 30) -> tuple:
    R = R0.copy()
    for _ in range(max_iter):
        Pr = P @ R.T
        d2 = ((Pr[:, None, :] - Q[None, :, :]) ** 2).sum(axis=-1)
        nn_idx = d2.argmin(axis=1)
        Q_nn = Q[nn_idx]
        H = Q_nn.T @ P
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(U @ Vt)
        S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
        R_new = U @ S @ Vt
        if np.linalg.norm(R_new - R) < 1e-5:
            R = R_new
            break
        R = R_new
    return R, _chamfer_sq(P @ R.T, Q)


def run_classical_baselines_qm9(ps, ms, pt, mt, R_rel, device):
    t0 = time.time()
    B = ps.shape[0]
    O24 = get_octahedral_O24(torch.device("cpu"), torch.float64).numpy()
    err_pca, err_pca_icp, err_o24_icp = [], [], []
    ps_np, pt_np, ms_np, R_np = ps.numpy(), pt.numpy(), ms.numpy(), R_rel.numpy()

    def _ang(Rp, Rt):
        tr = float(np.trace(Rp.T @ Rt))
        return math.degrees(math.acos(float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))

    for i in range(B):
        n = int(ms_np[i].sum())
        P = ps_np[i, :n].astype(np.float64)
        Q = pt_np[i, :n].astype(np.float64)
        Rt = R_np[i].astype(np.float64)

        Up = _principal_axes_rh(P)
        Uq = _principal_axes_rh(Q)
        # 1. PCA-4way (Chamfer)
        best_c, best_R = 1e9, np.eye(3)
        pca_Rs = []
        for S in SIGN_FLIPS_4:
            R = Uq @ S @ Up.T
            pca_Rs.append(R)
            c = _chamfer_sq(P @ R.T, Q)
            if c < best_c:
                best_c, best_R = c, R
        err_pca.append(_ang(best_R, Rt))

        # 2. PCA-4way + ICP (30 iters)
        best_c2, best_R2 = 1e9, np.eye(3)
        for R0 in pca_Rs:
            R_ref, c_ref = _icp_from_init(P, Q, R0, max_iter=30)
            if c_ref < best_c2:
                best_c2, best_R2 = c_ref, R_ref
        err_pca_icp.append(_ang(best_R2, Rt))

        # 3. O24 + ICP (24 starts x 20 iters)
        best_c3, best_R3 = 1e9, np.eye(3)
        for k in range(24):
            R_ref, c_ref = _icp_from_init(P, Q, O24[k], max_iter=20)
            if c_ref < best_c3:
                best_c3, best_R3 = c_ref, R_ref
        err_o24_icp.append(_ang(best_R3, Rt))

    def _sum(arr):
        a = np.array(arr, dtype=np.float64)
        return {
            "mean_deg": float(a.mean()),
            "med_deg": float(np.median(a)),
            "lt5": float((a < 5.0).mean() * 100.0),
            "lt10": float((a < 10.0).mean() * 100.0),
            "gt90": float((a > 90.0).mean() * 100.0),
            "gt150": float((a > 150.0).mean() * 100.0),
        }

    out = {
        "PCA_4way_Chamfer": _sum(err_pca),
        "PCA_4way_ICP": _sum(err_pca_icp),
        "O24_ICP": _sum(err_o24_icp),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[Classical QM9 Baselines] ({out['elapsed_s']}s):", json.dumps(out, indent=2), flush=True)
    return out


# ==============================================================================
# Backbone + Neural Heads (Matched ~103.4k params + Final-TP Control)
# ==============================================================================
class MaskedEquivRMSNorm(nn.Module):
    def __init__(self, irreps: o3.Irreps, eps: float = 1e-5):
        super().__init__()
        self.irreps = irreps
        self.eps = eps
        self.weights = nn.ParameterList([nn.Parameter(torch.ones(mul)) for mul, _ in irreps])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts, idx = [], 0
        for (mul, ir), w in zip(self.irreps, self.weights):
            dim = mul * ir.dim
            seg = x[..., idx:idx + dim].reshape(*x.shape[:-1], mul, ir.dim)
            if ir.l == 0:
                rms = torch.sqrt(seg.pow(2).mean(dim=-2, keepdim=True) + self.eps)
            else:
                rms = torch.sqrt(seg.pow(2).sum(dim=-1, keepdim=True).mean(dim=-2, keepdim=True) / ir.dim + self.eps)
            seg_n = (seg / rms) * w.view(*([1] * (x.ndim - 1)), mul, 1)
            parts.append(seg_n.reshape(*x.shape[:-1], dim))
            idx += dim
        return torch.cat(parts, dim=-1)


class VariableMolEquivBlock(nn.Module):
    def __init__(self, irreps_in: o3.Irreps, irreps_sh: o3.Irreps, irreps_out: o3.Irreps,
                 r_dim: int = 16, use_residual: bool = True):
        super().__init__()
        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        self.use_residual = use_residual and (irreps_in == irreps_out)
        self.norm = MaskedEquivRMSNorm(irreps_in) if self.use_residual else nn.Identity()

        self.tp = o3.FullyConnectedTensorProduct(irreps_in, irreps_sh, irreps_out, shared_weights=False)
        self.rad_mlp = nn.Sequential(nn.Linear(r_dim, 64), nn.SiLU(), nn.Linear(64, self.tp.weight_numel))
        self.s_in = sum(mul for mul, ir in irreps_in if ir.l == 0)
        self.attn_mlp = nn.Sequential(nn.Linear(self.s_in * 2 + r_dim, 32), nn.SiLU(), nn.Linear(32, 1))
        self.self_lin = o3.Linear(irreps_in, irreps_out)
        self.vec_biases = nn.ParameterList([nn.Parameter(torch.zeros(mul)) for mul, ir in irreps_out if ir.l >= 1])

    def forward(self, h: torch.Tensor, knn_idx: torch.Tensor, edge_valid: torch.Tensor,
                sh: torch.Tensor, rbf: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        B, N, K = knn_idx.shape
        x = self.norm(h)
        flat_idx = knn_idx.reshape(B, N * K, 1).expand(-1, -1, x.shape[-1])
        x_j = torch.gather(x, 1, flat_idx).reshape(B, N, K, -1)

        s_i = x[..., :self.s_in].unsqueeze(2).expand(B, N, K, -1)
        s_j = x_j[..., :self.s_in]
        logits = self.attn_mlp(torch.cat([s_i, s_j, rbf], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(edge_valid == 0, -1e9)
        attn = F.softmax(logits, dim=-1) * edge_valid

        w = self.rad_mlp(rbf)
        m = self.tp(x_j.reshape(B * N * K, -1), sh.reshape(B * N * K, -1), w.reshape(B * N * K, -1))
        m = m.reshape(B, N, K, -1)
        agg = torch.einsum("bnk,bnkd->bnd", attn, m)
        out = agg + self.self_lin(x)

        parts, idx, vi = [], 0, 0
        for mul, ir in self.irreps_out:
            dim = mul * ir.dim
            seg = out[..., idx:idx + dim]
            if ir.l == 0:
                parts.append(F.silu(seg))
            else:
                seg_r = seg.reshape(B, N, mul, ir.dim)
                norm = torch.linalg.norm(seg_r, dim=-1, keepdim=True)
                gate = torch.sigmoid(norm + self.vec_biases[vi].view(1, 1, mul, 1))
                parts.append((seg_r * gate).reshape(B, N, dim))
                vi += 1
            idx += dim
        upd = torch.cat(parts, dim=-1) * node_mask.unsqueeze(-1)
        return (h + upd) if self.use_residual else upd


class FinalTPKabschHead(nn.Module):
    """
    Strong l=1 control: applies a final-layer Clebsch-Gordan self-tensor-product
    (explicitly coupling 2e x 3o -> 1o, 3o x 4e -> 1o, 1o x 2e -> 1o, 0e x 1o -> 1o)
    BEFORE linear Kabsch SVD readout! Also exposes normalized l=1 vectors for equal aux cosine loss.
    """
    def __init__(self, irreps_in: o3.Irreps, c_kabsch: int = 8):
        super().__init__()
        self.active_ls = ()
        self.c_kabsch = c_kabsch
        out_ir = o3.Irreps(f"{c_kabsch}x1o")
        self.lin = o3.Linear(irreps_in, out_ir)
        self.final_tp = o3.FullyConnectedTensorProduct(irreps_in, irreps_in, out_ir, shared_weights=True)

    def extract_k1(self, g: torch.Tensor) -> torch.Tensor:
        return (self.lin(g) + self.final_tp(g, g)).reshape(g.shape[0], self.c_kabsch, 3)

    def forward(self, g_src: torch.Tensor, g_tgt: torch.Tensor):
        k1_s = self.extract_k1(g_src)
        k1_t = self.extract_k1(g_tgt)
        M = torch.einsum("bci,bcj->bij", k1_t, k1_s)
        R_init = svd_procrustes(M)
        return R_init, {"R_init": R_init, "k1_s": k1_s, "k1_t": k1_t}


class FullQM9EquivRegNet(nn.Module):
    def __init__(self, active_ls=(1, 2, 3), k_nn: int = 8, n_layers: int = 2,
                 use_atom_type: bool = False, gn_steps: int = 2,
                 use_final_tp_kabsch: bool = False, device=None):
        super().__init__()
        self.k_nn = k_nn
        self.use_atom_type = use_atom_type
        self.use_final_tp_kabsch = use_final_tp_kabsch
        self.r_dim = 16
        self.register_buffer("rbf_centers", torch.linspace(0.0, 3.0, self.r_dim))
        self.irreps_sh = o3.Irreps.spherical_harmonics(4)
        self.in_s_dim = 7 if use_atom_type else 2
        self.irreps_in = o3.Irreps(f"{self.in_s_dim}x0e")
        self.irreps_hid = o3.Irreps("12x0e + 8x1o + 6x2e + 4x3o + 2x4e")

        self.blocks = nn.ModuleList([
            VariableMolEquivBlock(self.irreps_in if i == 0 else self.irreps_hid,
                                  self.irreps_sh, self.irreps_hid, r_dim=self.r_dim, use_residual=(i > 0))
            for i in range(n_layers)
        ])
        self.s_hid = 12
        self.pool_attn = nn.Sequential(nn.Linear(self.s_hid, 32), nn.SiLU(), nn.Linear(32, 1))
        if use_final_tp_kabsch:
            self.head = FinalTPKabschHead(irreps_in=self.irreps_hid, c_kabsch=8)
        else:
            self.head = MOGNRegistrationHead(
                irreps_in=self.irreps_hid,
                active_ls=active_ls,
                c_per_l=4,
                c_kabsch=8,
                gn_steps=gn_steps,
                device=device,
            )

    def encode(self, pos: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = pos.shape
        dist_mat = torch.cdist(pos, pos)
        invalid_j = (1.0 - mask).unsqueeze(1).expand(B, N, N)
        eye = torch.eye(N, device=pos.device).unsqueeze(0)
        dist_masked = dist_mat + (invalid_j + eye) * 1e5
        knn_d, knn_idx = torch.topk(dist_masked, k=self.k_nn, dim=-1, largest=False)
        edge_valid = (knn_d < 1e4).float() * mask.unsqueeze(-1)

        flat_idx = knn_idx.reshape(B, N * self.k_nn, 1).expand(-1, -1, 3)
        pos_j = torch.gather(pos, 1, flat_idx).reshape(B, N, self.k_nn, 3)
        diff = (pos.unsqueeze(2) - pos_j) * edge_valid.unsqueeze(-1)
        rbf = torch.exp(-((knn_d.clamp(max=10.0).unsqueeze(-1) - self.rbf_centers) ** 2) / (2 * 0.30 ** 2)) * edge_valid.unsqueeze(-1)
        sh = o3.spherical_harmonics(self.irreps_sh, diff, normalize=True, normalization="component") * edge_valid.unsqueeze(-1)

        r_norm = torch.linalg.norm(pos, dim=-1, keepdim=True)
        d_mean = (knn_d.clamp(max=10.0) * edge_valid).sum(dim=-1, keepdim=True) / edge_valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        if self.use_atom_type:
            z_oh = F.one_hot(z, num_classes=5).float()
            h = torch.cat([r_norm, d_mean, z_oh], dim=-1) * mask.unsqueeze(-1)
        else:
            h = torch.cat([r_norm, d_mean], dim=-1) * mask.unsqueeze(-1)

        for blk in self.blocks:
            h = blk(h, knn_idx, edge_valid, sh, rbf, mask)

        logits = self.pool_attn(h[..., :self.s_hid]).squeeze(-1).masked_fill(mask == 0, -1e9)
        w_pool = F.softmax(logits, dim=-1) * mask
        return torch.einsum("bn,bnd->bd", w_pool, h)

    def forward(self, pos_s, z_s, m_s, pos_t, z_t, m_t):
        g_s = self.encode(pos_s, z_s, m_s)
        g_t = self.encode(pos_t, z_t, m_t)
        if self.use_final_tp_kabsch:
            return self.head(g_s, g_t)
        R_pred, extra = self.head(g_s, g_t)
        # Also expose k1_s, k1_t for Kabsch+aux control
        k1_s = self.head.readout_kabsch(g_s).reshape(g_s.shape[0], self.head.c_kabsch, 3)
        k1_t = self.head.readout_kabsch(g_t).reshape(g_t.shape[0], self.head.c_kabsch, 3)
        extra["k1_s"] = k1_s
        extra["k1_t"] = k1_t
        return R_pred, extra


def frobenius_gram_loss(M: torch.Tensor) -> torch.Tensor:
    tr = (M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]).clamp(min=1e-6)
    M_tilde = M / (tr / 3.0).unsqueeze(-1).unsqueeze(-1)
    I = torch.eye(3, device=M.device, dtype=M.dtype)
    return ((M_tilde - I) ** 2).sum(dim=(-1, -2)).mean()


def symmetric_frob_gram_loss(head: MOGNRegistrationHead, extra: dict, R_true: torch.Tensor) -> torch.Tensor:
    """
    Strictly symmetric Frobenius anisotropy loss applied to the EXACT SAME matrices
    (H_src + 0.5 * H_last + 0.3 * mean_{l>=2} M_w^{(l)}) as gram_logdet_loss!
    """
    H_src = torch.zeros(R_true.shape[0], 3, 3, device=R_true.device, dtype=R_true.dtype)
    loss_ch, n_ch = 0.0, 0
    for l in head.active_ls:
        M_w = rotation_gram_matrix(extra["ws"][l], head._gen(l))
        H_src = H_src + M_w.sum(dim=1)
        if l >= 2:
            loss_ch = loss_ch + frobenius_gram_loss(M_w)
            n_ch += 1
    loss_g = frobenius_gram_loss(H_src) + 0.5 * frobenius_gram_loss(extra["H_last"])
    if n_ch > 0:
        loss_g = loss_g + 0.3 * (loss_ch / n_ch)
    return loss_g


def make_so3_grid_576(device: torch.device) -> torch.Tensor:
    """Deterministic 576-point near-uniform SO(3) Hopf/Super-Fibonacci grid."""
    n = 576
    phi = math.sqrt(2.0)
    psi = 1.533751168755204288118041
    qs = []
    for i in range(n):
        s = i + 0.5
        t = s / n
        d = 2.0 * math.pi * s
        r = math.sqrt(t)
        R = math.sqrt(1.0 - t)
        alpha = d / phi
        beta = d / psi
        qs.append([r * math.sin(alpha), r * math.cos(alpha), R * math.sin(beta), R * math.cos(beta)])
    q = torch.tensor(qs, device=device, dtype=torch.float32)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    return o3.quaternion_to_matrix(q)


@torch.no_grad()
def global_so3_grid_decode(head: MOGNRegistrationHead, R_init: torch.Tensor, ws: dict, vs: dict,
                           grid_R: torch.Tensor, topk: int = 4, gn_steps: int = 4):
    """Evaluate exact energy E(R) across all 576 global SO(3) orientations + GN refinement of top-k."""
    B = R_init.shape[0]
    G = grid_R.shape[0]
    # Precompute D^{(l)} on the fixed 576 grid ONCE for fast batched energy evaluation!
    E_all = torch.zeros(G, B, device=R_init.device, dtype=R_init.dtype)
    for l in head.active_ls:
        alpha = F.softplus(head.log_weights[str(l)])  # (C,)
        D_grid = wigner_D_gpu(grid_R, head._gen(l))   # (G, 2l+1, 2l+1)
        # u: (G, B, C, 2l+1) -> compute via dot product: 0.5*||u-v||^2 = 1 - u.v (unit vectors!)
        # Actually use exact squared diff:
        # w_rot: (G, B, C, M) = einsum('gij,bcj->gbci', D_grid, ws[l])
        # inner product with vs[l]: (G, B, C) = einsum('gij,bcj,bci->gbc', D_grid, ws[l], vs[l])
        # since ws, vs are unit-norm, 0.5*||u - v||^2 = 1 - <u, v>
        ws_l = ws[l]  # (B, C, M)
        vs_l = vs[l]  # (B, C, M)
        # (B, M, M) weighted cross-correlation: sum_c alpha_c v_{b,c,i} w_{b,c,j}
        C_mat = torch.einsum("c,bci,bcj->bij", alpha, vs_l, ws_l)  # (B, M, M)
        dot = torch.einsum("gij,bij->gb", D_grid, C_mat)          # (G, B)
        E_all = E_all + (alpha.sum() - dot)

    top_idx = torch.topk(E_all, k=topk, dim=0, largest=False).indices  # (topk, B)
    best_E = torch.full((B,), float("inf"), device=R_init.device, dtype=R_init.dtype)
    best_R = R_init.clone()
    best_H = None
    for j in range(topk):
        Rj_0 = grid_R[top_idx[j]]
        Rj, Hj = head.gn_refine(Rj_0, ws, vs, steps=gn_steps)
        Ej = head.eval_energy(Rj, ws, vs)
        better = Ej < best_E
        best_E = torch.where(better, Ej, best_E)
        best_R = torch.where(better.view(B, 1, 1), Rj, best_R)
        best_H = Hj if best_H is None else torch.where(better.view(B, 1, 1), Hj, best_H)
    return best_R, best_H, best_E


@torch.no_grad()
def evaluate_chirality_o3(model: FullQM9EquivRegNet, te, device: torch.device, noise_std: float = 0.08):
    """
    Chirality / O(3) Mirror-Reflection Discrimination Test on held-out QM9 molecules.
    1. Identifies genuinely chiral 3D molecules in the 2,000 test set (best proper-SO(3) RMSD between P and -P > 0.25).
    2. For each chiral molecule, creates a Proper pair (P_s, R P_s) and a Mirror/Enantiomer pair (P_s, -R P_s).
    3. Tests:
       (a) Pure SO(3) MOGN alignment energy E_SO3(R*) as a mirror-mismatch detector (AUROC)
       (b) Explicit O(3) Parity-Aware MOGN: compares min_{R in SO(3)} E(R; w, v) vs min_{R in SO(3)} E(R; P w, v)
           where parity operator P flips sign of odd-l polar irreps (l=1, 3) and keeps even-l (l=2, 4) invariant!
    """
    pos, z, mask = te
    B = pos.shape[0]
    # Identify genuinely chiral 3D conformers (non-superimposable with inversion -P under SO(3))
    chiral_idx = []
    p_np, m_np = pos.numpy(), mask.numpy()
    for i in range(B):
        n = int(m_np[i].sum())
        P = p_np[i, :n].astype(np.float64)
        Pm = -P
        Up, Um = _principal_axes_rh(P), _principal_axes_rh(Pm)
        best_c = 1e9
        for S in SIGN_FLIPS_4:
            R0 = Um @ S @ Up.T
            _, c = _icp_from_init(P, Pm, R0, max_iter=15)
            if c < best_c:
                best_c = c
        if math.sqrt(max(best_c, 0.0)) > 0.25:
            chiral_idx.append(i)

    chiral_idx = np.array(chiral_idx[:500], dtype=np.int64)
    n_ch = len(chiral_idx)
    if n_ch < 20:
        return {"n_chiral": int(n_ch), "error": "too few chiral"}

    idx_t = torch.from_numpy(chiral_idx)
    p0 = pos[idx_t].to(device)
    z0 = z[idx_t].to(device)
    m0 = mask[idx_t].to(device)
    g = torch.Generator(device="cpu").manual_seed(2026)
    R0 = random_so3_batch(n_ch, device="cpu", gen=g).to(device)
    R_rel = random_so3_batch(n_ch, device="cpu", gen=g).to(device)
    ps_base = torch.einsum("bij,bnj->bni", R0, p0)
    pt_proper = torch.einsum("bij,bnj->bni", R_rel, ps_base)
    pt_mirror = -pt_proper  # Exact enantiomer / spatial inversion (det = -1)

    ps_in = (ps_base + torch.randn(ps_base.shape, generator=g).to(device) * (noise_std * 0.5)) * m0.unsqueeze(-1)
    pt_prop_in = (pt_proper + torch.randn(pt_proper.shape, generator=g).to(device) * noise_std) * m0.unsqueeze(-1)
    pt_mirr_in = (pt_mirror + torch.randn(pt_mirror.shape, generator=g).to(device) * noise_std) * m0.unsqueeze(-1)

    model.eval()
    def _eval_batch_o3(p_src, p_tgt):
        E_so3_list, E_inv_list, err_so3_list, err_o3_list = [], [], [], []
        for s in range(0, n_ch, 128):
            e = min(n_ch, s + 128)
            g_s = model.encode(p_src[s:e], z0[s:e], m0[s:e])
            g_t = model.encode(p_tgt[s:e], z0[s:e], m0[s:e])
            k1_s, ws = model.head.extract_descriptors(g_s)
            k1_t, vs = model.head.extract_descriptors(g_t)

            # Branch 1: Proper SO(3) branch (det = +1)
            R_init_p = svd_procrustes(torch.einsum("bci,bcj->bij", k1_t, k1_s))
            R_p, _, E_p, _, _ = model.head.multistart_O24_decode(R_init_p, ws, vs, topk=4, gn_steps=4, return_candidates=True)

            # Branch 2: Improper O(3) inversion branch (det = -1): apply parity P(l) = (-1)^l to source descriptors
            k1_s_inv = -k1_s
            ws_inv = {l: (-w if (l % 2 == 1) else w) for l, w in ws.items()}
            R_init_m = svd_procrustes(torch.einsum("bci,bcj->bij", k1_t, k1_s_inv))
            R_m, _, E_m, _, _ = model.head.multistart_O24_decode(R_init_m, ws_inv, vs, topk=4, gn_steps=4, return_candidates=True)

            E_so3_list.append(E_p.cpu().numpy())
            E_inv_list.append(E_m.cpu().numpy())
            err_so3_list.append(geodesic_angle_deg(R_p, R_rel[s:e]).cpu().numpy())
            err_o3_list.append(geodesic_angle_deg(R_m, R_rel[s:e]).cpu().numpy())
        return (
            np.concatenate(E_so3_list),
            np.concatenate(E_inv_list),
            np.concatenate(err_so3_list),
            np.concatenate(err_o3_list),
        )

    Ep_prop, Em_prop, err_prop_so3, _ = _eval_batch_o3(ps_in, pt_prop_in)
    Ep_mirr, Em_mirr, err_mirr_so3, err_mirr_o3 = _eval_batch_o3(ps_in, pt_mirr_in)

    # AUROC of pure SO(3) energy E_SO3 separating mirror vs proper
    y_true = np.concatenate([np.zeros(n_ch), np.ones(n_ch)])
    scores = np.concatenate([Ep_prop, Ep_mirr])
    # Mann-Whitney U -> exact AUROC
    ranks = np.argsort(np.argsort(scores)) + 1.0
    auroc_so3_energy = float((ranks[n_ch:].sum() - n_ch * (n_ch + 1) / 2.0) / (n_ch * n_ch))

    # O(3) Parity-Aware classifier: predicts proper if E_proper < E_inv, mirror if E_inv < E_proper
    acc_proper = float((Ep_prop < Em_prop).mean() * 100.0)
    acc_mirror = float((Em_mirr < Ep_mirr).mean() * 100.0)
    acc_o3_total = 0.5 * (acc_proper + acc_mirror)

    return {
        "n_chiral_tested": int(n_ch),
        "pure_SO3_energy_proper_med": float(np.median(Ep_prop)),
        "pure_SO3_energy_mirror_med": float(np.median(Ep_mirr)),
        "pure_SO3_enantiomer_AUROC": auroc_so3_energy,
        "O3_parity_proper_acc_pct": acc_proper,
        "O3_parity_mirror_acc_pct": acc_mirror,
        "O3_parity_overall_acc_pct": acc_o3_total,
        "proper_SO3_rot_med_deg": float(np.median(err_prop_so3)),
        "mirror_SO3_rot_med_deg_unaware": float(np.median(err_mirr_so3)),
        "mirror_O3_rot_med_deg_recovered": float(np.median(err_mirr_o3)),
        "mirror_O3_lt5_pct": float((err_mirr_o3 < 5.0).mean() * 100.0),
    }


def compute_uq_metrics(errs: np.ndarray, unc: np.ndarray, d_eff: int = None) -> dict:
    rho_res = spearmanr(errs, unc)
    r_res = pearsonr(errs, unc)
    ord_u = np.argsort(unc)
    n = len(errs)
    out = {
        "spearman_rho": float(rho_res.statistic),
        "pearson_r": float(r_res.statistic),
        "med_score": float(np.median(unc)),
        "med_err": float(np.median(errs)),
        "cov_1x": float((errs <= unc).mean() * 100.0),
    }
    if d_eff is not None:
        scaled = unc * math.sqrt(2.0 / d_eff)
        out["dof_scaled_med"] = float(np.median(scaled))
        out["dof_cov_1x"] = float((errs <= scaled).mean() * 100.0)
        out["dof_cov_2x"] = float((errs <= 2.0 * scaled).mean() * 100.0)
    for cov in (80, 50, 25):
        k = max(1, int((cov / 100.0) * n))
        sub = errs[ord_u[:k]]
        out[f"lt5_at_{cov}pct"] = float((sub < 5.0).mean() * 100.0)
        out[f"med_at_{cov}pct"] = float(np.median(sub))
    return out


def compute_hessian_at_R(head: MOGNRegistrationHead, R: torch.Tensor, ws: dict) -> torch.Tensor:
    H = torch.zeros(R.shape[0], 3, 3, device=R.device, dtype=R.dtype)
    for l in head.active_ls:
        gl = head._gen(l)
        alpha = F.softplus(head.log_weights[str(l)])
        D = wigner_D_gpu(R, gl)
        u = torch.einsum("bij,bcj->bci", D, ws[l])
        Lu = torch.einsum("aij,ncj->ncai", gl, u)
        H = H + torch.einsum("c,ncai,ncbi->nab", alpha, Lu, Lu)
    return H


def run_one_config_seed(cfg_name: str, active_ls, mode: str, tr, te_pairs,
                        device: torch.device, seed: int, epochs: int = 25,
                        batch_size: int = 128, noise_std: float = 0.08,
                        grid_576: torch.Tensor = None, do_chirality: bool = False, te_raw=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.time()

    use_final_tp = (mode == "kabsch_final_tp")
    model = FullQM9EquivRegNet(
        active_ls=active_ls, k_nn=8, n_layers=2, use_atom_type=False,
        gn_steps=2, use_final_tp_kabsch=use_final_tp, device=device
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_pos, tr_z, tr_m = [x.to(device) for x in tr]
    N_tr = tr_pos.shape[0]

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, batch_size):
            idx = perm[i:i + batch_size]
            p0, z0, m0 = tr_pos[idx], tr_z[idx], tr_m[idx]
            B = p0.shape[0]
            R0 = random_so3_batch(B, device=device)
            R_rel = random_so3_batch(B, device=device)
            ps = (torch.einsum("bij,bnj->bni", R0, p0) + torch.randn_like(p0) * (noise_std * 0.5)) * m0.unsqueeze(-1)
            pt = (torch.einsum("bij,bnj->bni", R_rel, torch.einsum("bij,bnj->bni", R0, p0)) + torch.randn_like(p0) * noise_std) * m0.unsqueeze(-1)
            cnt = m0.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
            ps = (ps - ps.sum(dim=1, keepdim=True) / cnt) * m0.unsqueeze(-1)
            pt = (pt - pt.sum(dim=1, keepdim=True) / cnt) * m0.unsqueeze(-1)

            opt.zero_grad(set_to_none=True)
            R_pred, extra = model(ps, z0, m0, pt, z0, m0)
            loss = ((R_pred - R_rel) ** 2).sum(dim=(-1, -2)).mean()

            if mode in ("kabsch_aux", "kabsch_final_tp"):
                # Equal 0.25 cosine auxiliary supervision on l=1 Kabsch vectors!
                k1_s_n = F.normalize(extra["k1_s"], dim=-1, eps=1e-6)
                k1_t_n = F.normalize(extra["k1_t"], dim=-1, eps=1e-6)
                u1 = torch.einsum("bij,bcj->bci", R_rel, k1_s_n)
                loss = loss + 0.25 * (1.0 - (k1_t_n * u1).sum(dim=-1)).mean()
            elif mode == "logdet":
                loss = loss + model.head.compute_aux_and_gram_loss(extra, R_rel, gram_reg_w=0.05)
            elif mode == "none":
                loss = loss + model.head.compute_aux_and_gram_loss(extra, R_rel, gram_reg_w=0.0)
            elif mode == "frob_sym":
                loss = loss + model.head.compute_aux_and_gram_loss(extra, R_rel, gram_reg_w=0.0)
                loss = loss + 0.05 * symmetric_frob_gram_loss(model.head, extra, R_rel)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    train_s = time.time() - t0

    # Evaluation
    model.eval()
    ps_te, zs_te, ms_te, pt_te, zt_te, mt_te, R_rel_te = te_pairs
    N_te = ps_te.shape[0]
    errs_dir, errs_o24, errs_grid = [], [], []
    kappas, raw_crlb, res_crlb, e_res_list = [], [], [], []
    has_mo = (not use_final_tp) and (len(active_ls) > 0)

    with torch.no_grad():
        for i in range(0, N_te, batch_size):
            ps_b = ps_te[i:i + batch_size].to(device)
            zs_b = zs_te[i:i + batch_size].to(device)
            ms_b = ms_te[i:i + batch_size].to(device)
            pt_b = pt_te[i:i + batch_size].to(device)
            zt_b = zt_te[i:i + batch_size].to(device)
            mt_b = mt_te[i:i + batch_size].to(device)
            Rt_b = R_rel_te[i:i + batch_size].to(device)

            R_pred, extra = model(ps_b, zs_b, ms_b, pt_b, zt_b, mt_b)
            errs_dir.append(geodesic_angle_deg(R_pred, Rt_b).cpu().numpy())

            if has_mo:
                H_fin = compute_hessian_at_R(model.head, R_pred, extra["ws"])
                E_fin = model.head.eval_energy(R_pred, extra["ws"], extra["vs"])
                kappas.append(gram_cond_number(H_fin).cpu().numpy())
                raw_crlb.append(crlb_uncertainty_deg(H_fin).cpu().numpy())
                res_crlb.append(crlb_residual_scaled_deg(H_fin, E_fin).cpu().numpy())
                e_res_list.append(E_fin.cpu().numpy())

                R_o24, _, _, _, _ = model.head.multistart_O24_decode(
                    extra["R_init"], extra["ws"], extra["vs"], topk=4, gn_steps=3, return_candidates=True
                )
                errs_o24.append(geodesic_angle_deg(R_o24, Rt_b).cpu().numpy())

                if grid_576 is not None and active_ls == (1, 2, 3, 4):
                    R_g, _, _ = global_so3_grid_decode(
                        model.head, extra["R_init"], extra["ws"], extra["vs"], grid_576, topk=4, gn_steps=4
                    )
                    errs_grid.append(geodesic_angle_deg(R_g, Rt_b).cpu().numpy())

    ed = np.concatenate(errs_dir)
    res = {
        "config": cfg_name,
        "seed": seed,
        "params": n_params,
        "train_s": round(train_s, 1),
        "direct": {
            "mean_deg": float(ed.mean()),
            "med_deg": float(np.median(ed)),
            "lt5": float((ed < 5.0).mean() * 100.0),
            "lt10": float((ed < 10.0).mean() * 100.0),
            "gt90": float((ed > 90.0).mean() * 100.0),
            "gt150": float((ed > 150.0).mean() * 100.0),
        },
    }
    if has_mo:
        eo = np.concatenate(errs_o24)
        kp = np.concatenate(kappas)
        rc = np.concatenate(raw_crlb)
        sc = np.concatenate(res_crlb)
        er = np.concatenate(e_res_list)
        d_eff = sum(4 * (2 * l + 1) for l in active_ls) - 3
        res["kappa_med"] = float(np.median(kp))
        res["kappa_err_rho"] = float(spearmanr(kp, ed).statistic)
        res["o24"] = {
            "mean_deg": float(eo.mean()),
            "med_deg": float(np.median(eo)),
            "lt5": float((eo < 5.0).mean() * 100.0),
            "lt10": float((eo < 10.0).mean() * 100.0),
            "gt90": float((eo > 90.0).mean() * 100.0),
        }
        res["uq"] = {
            "raw_crlb": compute_uq_metrics(ed, rc),
            "energy_only": compute_uq_metrics(ed, er),
            "res_crlb": compute_uq_metrics(ed, sc, d_eff=d_eff),
        }
        if len(errs_grid) > 0:
            eg = np.concatenate(errs_grid)
            res["so3_grid_576"] = {
                "mean_deg": float(eg.mean()),
                "med_deg": float(np.median(eg)),
                "lt5": float((eg < 5.0).mean() * 100.0),
                "lt10": float((eg < 10.0).mean() * 100.0),
            }
        if do_chirality and te_raw is not None:
            res["chirality_o3"] = evaluate_chirality_o3(model, te_raw, device, noise_std=noise_std)

    o24_str = f" | +O24 <5={res['o24']['lt5']:.1f}% med={res['o24']['med_deg']:.2f}" if "o24" in res else ""
    grid_str = f" | Grid576 <5={res['so3_grid_576']['lt5']:.1f}%" if "so3_grid_576" in res else ""
    print(
        f"  [{cfg_name:22s} | s={seed}] params={n_params:,} | Dir Mean={ed.mean():.2f} Med={np.median(ed):.2f} "
        f"<5={res['direct']['lt5']:.1f}% <10={res['direct']['lt10']:.1f}%{o24_str}{grid_str} ({train_s:.0f}s)",
        flush=True,
    )
    return res, ed


def aggregate_seeds(runs: list) -> dict:
    def _ms(vals):
        a = np.array(vals, dtype=np.float64)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0}

    out = {"n_seeds": len(runs), "params": runs[0]["params"]}
    for branch in ("direct", "o24", "so3_grid_576"):
        if branch in runs[0]:
            out[branch] = {k: _ms([r[branch][k] for r in runs]) for k in runs[0][branch].keys()}
    if "kappa_med" in runs[0]:
        out["kappa_med"] = _ms([r["kappa_med"] for r in runs])
        out["kappa_err_rho"] = _ms([r["kappa_err_rho"] for r in runs])
    if "uq" in runs[0]:
        out["uq"] = {}
        for uq_k in runs[0]["uq"]:
            out["uq"][uq_k] = {
                m: _ms([r["uq"][uq_k][m] for r in runs])
                for m in runs[0]["uq"][uq_k]
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/home/huosimin/mogn_route_a/block1_qm9/data_qm9")
    parser.add_argument("--out_dir", type=str, default="/home/huosimin/mogn_route_a/block1_qm9/results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Block 1 QM9 Causal 5-Seed Suite on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===", flush=True)

    tr, te = load_full_variable_qm9(args.data_root, n_train=3000, n_test=2000, max_atoms=29, seed=42)
    te_pairs = make_qm9_test_pairs(te, noise_std=0.08, seed=999)
    grid_576 = make_so3_grid_576(device)

    out_json = os.path.join(args.out_dir, "block1_qm9_causal_5seed.json")
    all_out = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "seeds": args.seeds,
        "epochs": args.epochs,
        "classical_baselines": None,
        "per_run": {},
        "summary": {},
        "paired_tests": {},
        "chirality_o3": None,
    }
    if os.path.exists(out_json):
        try:
            with open(out_json) as f:
                all_out = json.load(f)
            print(f"Resuming from existing {out_json}", flush=True)
        except Exception:
            pass

    # Part A: Classical correspondence-free baselines
    if all_out.get("classical_baselines") is None:
        all_out["classical_baselines"] = run_classical_baselines_qm9(
            te_pairs[0], te_pairs[2], te_pairs[3], te_pairs[5], te_pairs[6], device
        )
        with open(out_json, "w") as f:
            json.dump(all_out, f, indent=2)

    configs = [
        ("1_Kabsch_l1_base",    (),           "kabsch_base"),
        ("2_Kabsch_l1_aux",     (),           "kabsch_aux"),
        ("3_Kabsch_l1_finalTP", (),           "kabsch_final_tp"),
        ("4_MOGN_l1_ctrl",      (1,),         "none"),
        ("5_MOGN_l12_Frob_Sym", (1, 2),       "frob_sym"),
        ("6_MOGN_l12_LogDet",   (1, 2),       "logdet"),
        ("7_MOGN_l123_LogDet",  (1, 2, 3),    "logdet"),
        ("8_MOGN_l1234_LogDet", (1, 2, 3, 4), "logdet"),
    ]

    for cfg_name, active_ls, mode in configs:
        if cfg_name not in all_out["per_run"]:
            all_out["per_run"][cfg_name] = []
        done_seeds = {r["seed"] for r in all_out["per_run"][cfg_name]}
        for s in args.seeds:
            if s in done_seeds:
                print(f"  [SKIP] {cfg_name} seed={s} already done", flush=True)
                continue
            do_ch = (cfg_name == "8_MOGN_l1234_LogDet" and s == args.seeds[0])
            res, _ = run_one_config_seed(
                cfg_name, active_ls, mode, tr, te_pairs, device,
                seed=s, epochs=args.epochs, batch_size=args.batch_size,
                noise_std=0.08, grid_576=grid_576, do_chirality=do_ch, te_raw=te
            )
            if do_ch and "chirality_o3" in res:
                all_out["chirality_o3"] = res["chirality_o3"]
                print("  [Chirality O(3) Test]:", json.dumps(res["chirality_o3"], indent=2), flush=True)
            all_out["per_run"][cfg_name].append(res)
            all_out["summary"][cfg_name] = aggregate_seeds(all_out["per_run"][cfg_name])
            with open(out_json, "w") as f:
                json.dump(all_out, f, indent=2)

    # Paired t-tests across seeds for key causal hypotheses
    def _paired(cA, cB, branch="direct", metric="lt5"):
        a = [r[branch][metric] for r in sorted(all_out["per_run"][cA], key=lambda x: x["seed"])]
        b = [r[branch][metric] for r in sorted(all_out["per_run"][cB], key=lambda x: x["seed"])]
        if len(a) >= 2 and len(a) == len(b):
            t_stat, p_val = ttest_rel(a, b)
            return {
                "A_mean": float(np.mean(a)), "B_mean": float(np.mean(b)),
                "diff_mean": float(np.mean(np.array(a) - np.array(b))),
                "t_stat": float(t_stat), "p_val": float(p_val),
            }
        return {}

    all_out["paired_tests"] = {
        "LogDet_vs_FrobSym_l12_lt5": _paired("6_MOGN_l12_LogDet", "5_MOGN_l12_Frob_Sym", "direct", "lt5"),
        "LogDet_vs_FrobSym_l12_mean": _paired("6_MOGN_l12_LogDet", "5_MOGN_l12_Frob_Sym", "direct", "mean_deg"),
        "LogDet_vs_FrobSym_l12_o24_lt5": _paired("6_MOGN_l12_LogDet", "5_MOGN_l12_Frob_Sym", "o24", "lt5"),
        "MOGN_l1234_vs_Kabsch_finalTP_lt5": _paired("8_MOGN_l1234_LogDet", "3_Kabsch_l1_finalTP", "direct", "lt5"),
        "MOGN_l1234_vs_Kabsch_aux_lt5": _paired("8_MOGN_l1234_LogDet", "2_Kabsch_l1_aux", "direct", "lt5"),
        "MOGN_l1234_o24_vs_l1_ctrl_o24_lt5": _paired("8_MOGN_l1234_LogDet", "4_MOGN_l1_ctrl", "o24", "lt5"),
    }
    with open(out_json, "w") as f:
        json.dump(all_out, f, indent=2)
    print("\n=== BLOCK 1 COMPLETE! Summary saved to", out_json, "===", flush=True)


if __name__ == "__main__":
    main()
