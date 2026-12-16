"""
Experiment A: Backbone-Agnostic Plug-In Generalization across 3 Distinct 3D Equivariant Architectures
Evaluated on 2,000 completely unseen variable-size real QM9 molecules (Pure 3D geometry, noise=0.08):
  1) TFN_e3nn      (Tensor Field Network — DiffDock / DiffDock-PP / FlowDock core conv)
  2) Equiformer3D  (3D Equivariant Transformer — Multi-head QKV scalar attention + EquivRMSNorm)
  3) MACE_ManyBody (Many-Body Symmetric Tensor-Product Node Contraction — MACE / NequIP family)
For EACH backbone, compares identical weights budget with:
  - Kabsch l=1 Head (Standard)
  - MOGN (l=1,2,3) + LogDet GramReg (+ O24 zero-retraining multi-start)
"""
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from torch_geometric.datasets import QM9

from mogn_head import (
    MOGNRegistrationHead,
    geodesic_angle_deg,
    gram_cond_number,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def random_so3_batch(B: int, device=device, gen=None) -> torch.Tensor:
    M = torch.randn(B, 3, 3, device=device, generator=gen)
    Q, R = torch.linalg.qr(M)
    d = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    d = torch.where(d == 0, torch.ones_like(d), d)
    Q = Q * d.unsqueeze(-2)
    det = torch.linalg.det(Q)
    Q[det < 0, :, 0] *= -1
    return Q


def load_qm9_variable(n_train: int = 3000, n_test: int = 2000, max_atoms: int = 29, seed: int = 42):
    ds = QM9(root="/content/mogn_plugin/data/QM9")
    z_map = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4}
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(ds), size=min(len(ds), (n_train + n_test) * 2), replace=False)
    pos_l, z_l, m_l = [], [], []
    for idx in indices:
        data = ds[int(idx)]
        N = data.pos.shape[0]
        if N < 9 or N > max_atoms:
            continue
        p = data.pos.numpy().astype(np.float64)
        p -= p.mean(axis=0, keepdims=True)
        p /= (np.linalg.norm(p, axis=1).mean() + 1e-8)
        z = np.array([z_map.get(int(zi), 0) for zi in data.z.numpy()], dtype=np.int64)
        pp = np.zeros((max_atoms, 3), dtype=np.float32); pp[:N] = p.astype(np.float32)
        zz = np.zeros((max_atoms,), dtype=np.int64); zz[:N] = z
        mm = np.zeros((max_atoms,), dtype=np.float32); mm[:N] = 1.0
        pos_l.append(pp); z_l.append(zz); m_l.append(mm)
        if len(pos_l) >= n_train + n_test:
            break
    P = torch.tensor(np.stack(pos_l), dtype=torch.float32)
    Z = torch.tensor(np.stack(z_l), dtype=torch.long)
    M = torch.tensor(np.stack(m_l), dtype=torch.float32)
    return (P[:n_train], Z[:n_train], M[:n_train]), (P[n_train:], Z[n_train:], M[n_train:])


def build_knn_graph(pos, mask, k_nn, rbf_centers, irreps_sh):
    B, N, _ = pos.shape
    dist_mat = torch.cdist(pos, pos)
    invalid_j = (1.0 - mask).unsqueeze(1).expand(B, N, N)
    eye = torch.eye(N, device=pos.device).unsqueeze(0)
    knn_d, knn_idx = torch.topk(dist_mat + (invalid_j + eye) * 1e5, k=k_nn, dim=-1, largest=False)
    edge_valid = (knn_d < 1e4).float() * mask.unsqueeze(-1)
    flat_idx = knn_idx.reshape(B, N * k_nn, 1).expand(-1, -1, 3)
    pos_j = torch.gather(pos, 1, flat_idx).reshape(B, N, k_nn, 3)
    diff = (pos.unsqueeze(2) - pos_j) * edge_valid.unsqueeze(-1)
    rbf = torch.exp(-((knn_d.clamp(max=10.0).unsqueeze(-1) - rbf_centers) ** 2) / (2 * 0.30 ** 2)) * edge_valid.unsqueeze(-1)
    sh = o3.spherical_harmonics(irreps_sh, diff, normalize=True, normalization="component") * edge_valid.unsqueeze(-1)
    return knn_d, knn_idx, edge_valid, rbf, sh


class EquivRMSNorm(nn.Module):
    def __init__(self, irreps: o3.Irreps, eps: float = 1e-5):
        super().__init__()
        self.irreps = irreps
        self.eps = eps
        self.weights = nn.ParameterList([nn.Parameter(torch.ones(mul)) for mul, _ in irreps])

    def forward(self, x):
        parts, idx = [], 0
        for (mul, ir), w in zip(self.irreps, self.weights):
            dim = mul * ir.dim
            seg = x[..., idx:idx + dim].reshape(*x.shape[:-1], mul, ir.dim)
            if ir.l == 0:
                rms = torch.sqrt(seg.pow(2).mean(dim=-2, keepdim=True) + self.eps)
            else:
                rms = torch.sqrt(seg.pow(2).sum(dim=-1, keepdim=True).mean(dim=-2, keepdim=True) / ir.dim + self.eps)
            parts.append(((seg / rms) * w.view(*([1] * (x.ndim - 1)), mul, 1)).reshape(*x.shape[:-1], dim))
            idx += dim
        return torch.cat(parts, dim=-1)


def apply_equiv_gate(out, irreps, vec_biases, B, N):
    parts, idx, vi = [], 0, 0
    for mul, ir in irreps:
        dim = mul * ir.dim
        seg = out[..., idx:idx + dim]
        if ir.l == 0:
            parts.append(F.silu(seg))
        else:
            seg_r = seg.reshape(B, N, mul, ir.dim)
            norm = torch.linalg.norm(seg_r, dim=-1, keepdim=True)
            gate = torch.sigmoid(norm + vec_biases[vi].view(1, 1, mul, 1))
            parts.append((seg_r * gate).reshape(B, N, dim))
            vi += 1
        idx += dim
    return torch.cat(parts, dim=-1)


# --- Backbone 1: TFN / DiffDock-style Spherical Tensor Convolution (no attention, mean radial agg) ---
class TFNBlock(nn.Module):
    def __init__(self, ir_in, ir_sh, ir_out, r_dim=16):
        super().__init__()
        self.ir_out = ir_out
        self.res = (ir_in == ir_out)
        self.tp = o3.FullyConnectedTensorProduct(ir_in, ir_sh, ir_out, shared_weights=False)
        self.rad = nn.Sequential(nn.Linear(r_dim, 64), nn.SiLU(), nn.Linear(64, self.tp.weight_numel))
        self.self_lin = o3.Linear(ir_in, ir_out)
        self.vb = nn.ParameterList([nn.Parameter(torch.zeros(mul)) for mul, ir in ir_out if ir.l >= 1])

    def forward(self, h, knn_idx, edge_valid, sh, rbf, mask):
        B, N, K = knn_idx.shape
        x_j = torch.gather(h, 1, knn_idx.reshape(B, N * K, 1).expand(-1, -1, h.shape[-1])).reshape(B, N, K, -1)
        w = self.rad(rbf)
        m = self.tp(x_j.reshape(B * N * K, -1), sh.reshape(B * N * K, -1), w.reshape(B * N * K, -1)).reshape(B, N, K, -1)
        deg = edge_valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        agg = (m * edge_valid.unsqueeze(-1)).sum(dim=2) / deg
        upd = apply_equiv_gate(agg + self.self_lin(h), self.ir_out, self.vb, B, N) * mask.unsqueeze(-1)
        return (h + upd) if self.res else upd


# --- Backbone 2: Equiformer-style Multi-Head QKV Equivariant Transformer ---
class EquiformerBlock(nn.Module):
    def __init__(self, ir_in, ir_sh, ir_out, r_dim=16, n_heads=4):
        super().__init__()
        self.ir_out = ir_out
        self.res = (ir_in == ir_out)
        self.norm = EquivRMSNorm(ir_in) if self.res else nn.Identity()
        self.s_in = sum(mul for mul, ir in ir_in if ir.l == 0)
        self.n_heads = n_heads
        self.d_h = max(4, self.s_in // n_heads)
        self.q_proj = nn.Linear(self.s_in, n_heads * self.d_h, bias=False)
        self.k_proj = nn.Linear(self.s_in, n_heads * self.d_h, bias=False)
        self.e_bias = nn.Sequential(nn.Linear(r_dim, 32), nn.SiLU(), nn.Linear(32, n_heads))
        self.tp = o3.FullyConnectedTensorProduct(ir_in, ir_sh, ir_out, shared_weights=False)
        self.rad = nn.Sequential(nn.Linear(r_dim, 64), nn.SiLU(), nn.Linear(64, self.tp.weight_numel))
        self.self_lin = o3.Linear(ir_in, ir_out)
        self.vb = nn.ParameterList([nn.Parameter(torch.zeros(mul)) for mul, ir in ir_out if ir.l >= 1])

    def forward(self, h, knn_idx, edge_valid, sh, rbf, mask):
        B, N, K = knn_idx.shape
        x = self.norm(h)
        x_j = torch.gather(x, 1, knn_idx.reshape(B, N * K, 1).expand(-1, -1, x.shape[-1])).reshape(B, N, K, -1)
        si, sj = x[..., :self.s_in], x_j[..., :self.s_in]
        q = self.q_proj(si).reshape(B, N, 1, self.n_heads, self.d_h)
        k = self.k_proj(sj).reshape(B, N, K, self.n_heads, self.d_h)
        logits = (q * k).sum(dim=-1) / math.sqrt(self.d_h) + self.e_bias(rbf)  # (B, N, K, H)
        logits = logits.masked_fill(edge_valid.unsqueeze(-1) == 0, -1e9)
        attn = (F.softmax(logits, dim=2) * edge_valid.unsqueeze(-1)).mean(dim=-1)  # (B, N, K)
        w = self.rad(rbf)
        m = self.tp(x_j.reshape(B * N * K, -1), sh.reshape(B * N * K, -1), w.reshape(B * N * K, -1)).reshape(B, N, K, -1)
        agg = torch.einsum("bnk,bnkd->bnd", attn, m)
        upd = apply_equiv_gate(agg + self.self_lin(x), self.ir_out, self.vb, B, N) * mask.unsqueeze(-1)
        return (h + upd) if self.res else upd


# --- Backbone 3: MACE-style Higher-Order Many-Body Node-Contraction Equivariant Layer ---
class MACEManyBodyBlock(nn.Module):
    """
    MACE core inductive bias: 1) linear atomic-basis message aggregation A_i,
    followed by 2) on-node symmetric many-body tensor contraction A_i (x) A_i -> higher-body correlations!
    """
    def __init__(self, ir_in, ir_sh, ir_out, r_dim=16):
        super().__init__()
        self.ir_out = ir_out
        self.res = (ir_in == ir_out)
        self.norm = EquivRMSNorm(ir_in) if self.res else nn.Identity()
        self.tp_msg = o3.FullyConnectedTensorProduct(ir_in, ir_sh, ir_out, shared_weights=False)
        self.rad = nn.Sequential(nn.Linear(r_dim, 64), nn.SiLU(), nn.Linear(64, self.tp_msg.weight_numel))
        # On-node 2-body symmetric contraction A_i (x) A_i -> ir_out (true MACE correlation order nu=2!)
        self.tp_body = o3.FullyConnectedTensorProduct(ir_out, ir_out, ir_out, shared_weights=True)
        self.lin_1 = o3.Linear(ir_out, ir_out)
        self.self_lin = o3.Linear(ir_in, ir_out)
        self.vb = nn.ParameterList([nn.Parameter(torch.zeros(mul)) for mul, ir in ir_out if ir.l >= 1])

    def forward(self, h, knn_idx, edge_valid, sh, rbf, mask):
        B, N, K = knn_idx.shape
        x = self.norm(h)
        x_j = torch.gather(x, 1, knn_idx.reshape(B, N * K, 1).expand(-1, -1, x.shape[-1])).reshape(B, N, K, -1)
        w = self.rad(rbf)
        m = self.tp_msg(x_j.reshape(B * N * K, -1), sh.reshape(B * N * K, -1), w.reshape(B * N * K, -1)).reshape(B, N, K, -1)
        deg = edge_valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        A = (m * edge_valid.unsqueeze(-1)).sum(dim=2) / deg  # atomic basis A_i
        # Many-body symmetric self-tensor product on each node (nu=2 correlation!)
        A_flat = A.reshape(B * N, -1)
        body2 = self.tp_body(A_flat, A_flat).reshape(B, N, -1)
        out = self.lin_1(A) + 0.5 * body2 + self.self_lin(x)
        upd = apply_equiv_gate(out, self.ir_out, self.vb, B, N) * mask.unsqueeze(-1)
        return (h + upd) if self.res else upd


class PlugInBackboneNet(nn.Module):
    def __init__(self, backbone: str, active_ls=(1, 2, 3), k_nn: int = 8, n_layers: int = 2):
        super().__init__()
        self.k_nn = k_nn
        self.r_dim = 16
        self.register_buffer("rbf_centers", torch.linspace(0.0, 3.0, self.r_dim))
        self.irreps_sh = o3.Irreps.spherical_harmonics(3)
        self.irreps_in = o3.Irreps("2x0e")
        self.irreps_hid = o3.Irreps("16x0e + 12x1o + 8x2e + 6x3o")

        cls_map = {"TFN": TFNBlock, "Equiformer": EquiformerBlock, "MACE": MACEManyBodyBlock}
        Blk = cls_map[backbone]
        self.blocks = nn.ModuleList([
            Blk(self.irreps_in if i == 0 else self.irreps_hid, self.irreps_sh, self.irreps_hid, r_dim=self.r_dim)
            for i in range(n_layers)
        ])
        self.s_hid = 16
        self.pool_attn = nn.Sequential(nn.Linear(self.s_hid, 32), nn.SiLU(), nn.Linear(32, 1))
        self.head = MOGNRegistrationHead(self.irreps_hid, active_ls=active_ls, c_per_l=6, c_kabsch=12, gn_steps=2, device=device)

    def encode(self, pos, mask):
        knn_d, knn_idx, edge_valid, rbf, sh = build_knn_graph(pos, mask, self.k_nn, self.rbf_centers, self.irreps_sh)
        r_norm = torch.linalg.norm(pos, dim=-1, keepdim=True)
        d_mean = (knn_d.clamp(max=10.0) * edge_valid).sum(dim=-1, keepdim=True) / edge_valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h = torch.cat([r_norm, d_mean], dim=-1) * mask.unsqueeze(-1)
        for blk in self.blocks:
            h = blk(h, knn_idx, edge_valid, sh, rbf, mask)
        logits = self.pool_attn(h[..., :self.s_hid]).squeeze(-1).masked_fill(mask == 0, -1e9)
        w_pool = F.softmax(logits, dim=-1) * mask
        return torch.einsum("bn,bnd->bd", w_pool, h)

    def forward(self, pos_s, m_s, pos_t, m_t):
        return self.head(self.encode(pos_s, m_s), self.encode(pos_t, m_t))


def eval_backbone(backbone: str, head_name: str, active_ls, gram_reg_w: float, tr, te, epochs: int = 25):
    torch.manual_seed(0); np.random.seed(0)
    t0 = time.time()
    model = PlugInBackboneNet(backbone, active_ls=active_ls, k_nn=8, n_layers=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_p, _, tr_m = [x.to(device) for x in tr]
    N_tr = tr_p.shape[0]
    noise_std = 0.08
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, 128):
            idx = perm[i:i + 128]
            p0, m0 = tr_p[idx], tr_m[idx]
            B = p0.shape[0]
            R0 = random_so3_batch(B, device=device)
            R_rel = random_so3_batch(B, device=device)
            p_rot = torch.einsum("bij,bnj->bni", R0, p0)
            ps = (p_rot + torch.randn_like(p0) * (noise_std * 0.5)) * m0.unsqueeze(-1)
            pt = (torch.einsum("bij,bnj->bni", R_rel, p_rot) + torch.randn_like(p0) * noise_std) * m0.unsqueeze(-1)
            cnt = m0.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
            ps = (ps - ps.sum(dim=1, keepdim=True) / cnt) * m0.unsqueeze(-1)
            pt = (pt - pt.sum(dim=1, keepdim=True) / cnt) * m0.unsqueeze(-1)
            opt.zero_grad()
            R_pred, extra = model(ps, m0, pt, m0)
            loss = ((R_pred - R_rel) ** 2).sum(dim=(-1, -2)).mean()
            loss = loss + model.head.compute_aux_and_gram_loss(extra, R_rel, gram_reg_w=gram_reg_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    # Deterministic 2,000 unseen QM9 molecules test
    te_p, _, te_m = te
    g = torch.Generator(device="cpu").manual_seed(999)
    B_te = te_p.shape[0]
    R0 = random_so3_batch(B_te, device="cpu", gen=g)
    R_te = random_so3_batch(B_te, device="cpu", gen=g)
    p_rot = torch.einsum("bij,bnj->bni", R0, te_p)
    ps_te = (p_rot + torch.randn(te_p.shape, generator=g) * (noise_std * 0.5)) * te_m.unsqueeze(-1)
    pt_te = (torch.einsum("bij,bnj->bni", R_te, p_rot) + torch.randn(te_p.shape, generator=g) * noise_std) * te_m.unsqueeze(-1)
    cnt = te_m.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
    ps_te = (ps_te - ps_te.sum(dim=1, keepdim=True) / cnt) * te_m.unsqueeze(-1)
    pt_te = (pt_te - pt_te.sum(dim=1, keepdim=True) / cnt) * te_m.unsqueeze(-1)

    model.eval()
    errs, errs_o24 = [], []
    with torch.no_grad():
        for i in range(0, B_te, 128):
            ps, ms = ps_te[i:i + 128].to(device), te_m[i:i + 128].to(device)
            pt, Rb = pt_te[i:i + 128].to(device), R_te[i:i + 128].to(device)
            Rp, ex = model(ps, ms, pt, ms)
            errs.append(geodesic_angle_deg(Rp, Rb).cpu())
            if len(active_ls) >= 2:
                Ro, _ = model.head.multistart_O24_decode(ex["R_init"], ex["ws"], ex["vs"], topk=4, gn_steps=3)
                errs_o24.append(geodesic_angle_deg(Ro, Rb).cpu())
    e = torch.cat(errs).numpy()
    a5, a10 = (e < 5.0).mean() * 100.0, (e < 10.0).mean() * 100.0
    o24_s = ""
    a5_o24 = a5
    if errs_o24:
        eo = torch.cat(errs_o24).numpy()
        a5_o24 = (eo < 5.0).mean() * 100.0
        o24_s = f" | O24: {eo.mean():.2f}deg (Med {np.median(eo):.2f}, <5:{a5_o24:.1f}%)"
    print(f"{backbone:12s} | {head_name:18s} | {n_params:6d} | Mean {e.mean():5.2f} | Med {np.median(e):4.2f} | <5:{a5:5.1f}% | <10:{a10:5.1f}% | {time.time()-t0:4.0f}s{o24_s}", flush=True)
    return {"backbone": backbone, "head": head_name, "mean": float(e.mean()), "med": float(np.median(e)), "a5": float(a5), "a5_o24": float(a5_o24)}


def main():
    print(f"[EXP A: 3-BACKBONE PLUG-IN] device={device} ({torch.cuda.get_device_name(0)})", flush=True)
    tr, te = load_qm9_variable(n_train=3000, n_test=2000, max_atoms=29, seed=42)
    results = []
    for bb in ["TFN", "Equiformer", "MACE"]:
        results.append(eval_backbone(bb, "Kabsch_l1", (), 0.0, tr, te, epochs=25))
        results.append(eval_backbone(bb, "MOGN_l123_GramReg", (1, 2, 3), 0.05, tr, te, epochs=25))
    import json
    with open("/content/mogn_plugin/expA_backbones.json", "w") as f:
        json.dump(results, f, indent=2)
    print("[DONE] Experiment A saved to /content/mogn_plugin/expA_backbones.json", flush=True)


if __name__ == "__main__":
    main()
