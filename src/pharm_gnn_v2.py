"""
pharm_gnn_v2.py — Exact Unified 2-Layer PharmGNN (203.9k-204.5k params)
100% state_dict-compatible with archived A100 LOBSTER checkpoints (204,541 params).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from mogn_head import MOGNRegistrationHead, build_exact_so3_generators, wigner_D_gpu


class EquivRMSNorm(nn.Module):
    def __init__(self, irreps: o3.Irreps, eps: float = 1e-6):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.eps = eps
        self.weights = nn.ParameterList([nn.Parameter(torch.ones(mul)) for mul, _ in self.irreps])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, idx = [], 0
        for (mul, ir), w in zip(self.irreps, self.weights):
            dim = ir.dim
            sl = x[..., idx:idx + mul * dim].reshape(*x.shape[:-1], mul, dim)
            if ir.l == 0:
                rms = sl.pow(2).mean(dim=-2, keepdim=True).add(self.eps).sqrt()
            else:
                rms = sl.pow(2).sum(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).add(self.eps).sqrt()
            out.append((sl / rms * w.view(*([1] * (x.ndim - 1)), mul, 1)).reshape(*x.shape[:-1], mul * dim))
            idx += mul * dim
        return torch.cat(out, dim=-1)


class PharmEquivLayer(nn.Module):
    def __init__(self, irreps_in: o3.Irreps, irreps_out: o3.Irreps, lmax: int = 3, k: int = 10,
                 num_rbf: int = 16, r_max: float = 6.0, edge_hid: int = 48):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        self.k = k
        self.r_max = r_max
        self.register_buffer("rbf_centers", torch.linspace(0.0, r_max, num_rbf))
        self.rbf_gamma = 1.0 / ((r_max / max(num_rbf - 1, 1)) ** 2)

        self.tp = o3.FullyConnectedTensorProduct(self.irreps_in, self.irreps_sh, self.irreps_out, shared_weights=False)
        self.edge_mlp = nn.Sequential(
            nn.Linear(num_rbf, edge_hid), nn.SiLU(), nn.Linear(edge_hid, self.tp.weight_numel)
        )
        self.self_lin = o3.Linear(self.irreps_in, self.irreps_out)
        self.norm = EquivRMSNorm(self.irreps_out)

    def forward(self, pos: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = pos.shape
        k = min(self.k, max(N - 1, 1))
        diff = pos.unsqueeze(2) - pos.unsqueeze(1)
        dist2 = (diff ** 2).sum(dim=-1)

        eye = torch.eye(N, device=pos.device, dtype=torch.bool).unsqueeze(0)
        invalid = eye | (mask.unsqueeze(1) < 0.5)
        dist2_m = dist2.masked_fill(invalid, 1e9)
        knn_d2, knn_idx = torch.topk(dist2_m, k=k, dim=-1, largest=False)
        knn_valid = (knn_d2 < 1e8).float() * mask.unsqueeze(-1)
        knn_d = knn_d2.clamp(min=1e-6, max=1e6).sqrt()

        idx_pos = knn_idx.unsqueeze(-1).expand(B, N, k, 3)
        pos_j = torch.gather(pos.unsqueeze(1).expand(B, N, N, 3), 2, idx_pos)
        vec = pos_j - pos.unsqueeze(2)
        vec_safe = torch.where(knn_valid.unsqueeze(-1) > 0.5, vec,
                               torch.tensor([1.0, 0.0, 0.0], device=pos.device, dtype=pos.dtype))

        sh = o3.spherical_harmonics(self.irreps_sh, vec_safe, normalize=True, normalization="component")
        rbf = torch.exp(-self.rbf_gamma * (knn_d.unsqueeze(-1) - self.rbf_centers) ** 2)
        cutoff = 0.5 * (torch.cos(math.pi * (knn_d / self.r_max).clamp(max=1.0)) + 1.0)
        w = self.edge_mlp(rbf) * (cutoff * knn_valid).unsqueeze(-1)

        D = h.shape[-1]
        idx_h = knn_idx.unsqueeze(-1).expand(B, N, k, D)
        h_j = torch.gather(h.unsqueeze(1).expand(B, N, N, D), 2, idx_h)

        msg = self.tp(h_j.reshape(-1, D), sh.reshape(-1, self.irreps_sh.dim), w.reshape(-1, self.tp.weight_numel))
        msg = msg.reshape(B, N, k, self.irreps_out.dim)
        deg = knn_valid.sum(dim=2, keepdim=True).clamp(min=1.0)
        agg = (msg * knn_valid.unsqueeze(-1)).sum(dim=2) / deg
        out = self.norm(self.self_lin(h) + agg)
        return out * mask.unsqueeze(-1)


class GlobalMultipolePool(nn.Module):
    def __init__(self, n_scalar: int = 24, n_vec: int = 8, num_rbf: int = 16, r_max: float = 12.0, mlp_hid: int = 48):
        super().__init__()
        self.n_scalar = n_scalar
        self.n_vec = n_vec
        self.irreps_sh = o3.Irreps.spherical_harmonics(3)
        self.irreps_out = o3.Irreps(f"{n_scalar}x0e + {n_vec}x1o + {n_vec}x2e + {n_vec}x3o")
        self.register_buffer("rbf_centers", torch.linspace(0.0, r_max, num_rbf))
        self.rbf_gamma = 1.0 / ((r_max / max(num_rbf - 1, 1)) ** 2)

        total_ch = n_scalar + 3 * n_vec
        self.weight_mlp = nn.Sequential(
            nn.Linear(n_scalar + num_rbf, mlp_hid),
            nn.SiLU(),
            nn.Linear(mlp_hid, total_ch),
        )

    def forward(self, pos: torch.Tensor, s_nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = pos.shape
        d = torch.linalg.norm(pos, dim=-1)
        safe_pos = torch.where((d > 1e-5).unsqueeze(-1), pos,
                               torch.tensor([1.0, 0.0, 0.0], device=pos.device, dtype=pos.dtype))
        sh = o3.spherical_harmonics(self.irreps_sh, safe_pos, normalize=True, normalization="component")
        env = torch.tanh(d / 0.5).unsqueeze(-1)

        rbf = torch.exp(-self.rbf_gamma * (d.unsqueeze(-1) - self.rbf_centers) ** 2)
        ch_w = self.weight_mlp(torch.cat([s_nodes, rbf], dim=-1)) * mask.unsqueeze(-1)

        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        c0 = ch_w[..., :self.n_scalar]
        c1 = ch_w[..., self.n_scalar:self.n_scalar + self.n_vec] * env
        c2 = ch_w[..., self.n_scalar + self.n_vec:self.n_scalar + 2 * self.n_vec] * env
        c3 = ch_w[..., self.n_scalar + 2 * self.n_vec:] * env

        m0 = (c0 * sh[..., 0:1]).sum(dim=1) / denom.squeeze(-1)
        m1 = torch.einsum("bnc,bnm->bcm", c1, sh[..., 1:4]).reshape(B, self.n_vec * 3) / denom.squeeze(-1)
        m2 = torch.einsum("bnc,bnm->bcm", c2, sh[..., 4:9]).reshape(B, self.n_vec * 5) / denom.squeeze(-1)
        m3 = torch.einsum("bnc,bnm->bcm", c3, sh[..., 9:16]).reshape(B, self.n_vec * 7) / denom.squeeze(-1)
        return torch.cat([m0, m1, m2, m3], dim=-1)


class PharmGNNEncoder(nn.Module):
    """Exact 2-layer lmax=3 PharmGNN Encoder matching archived 204,541-param LOBSTER checkpoints."""
    def __init__(self, in_scalar_dim: int = 24, n_scalar: int = 24, n_vec: int = 8,
                 n_out_vec: int = 16, k: int = 10, r_max: float = 6.0):
        super().__init__()
        self.n_scalar = n_scalar
        self.embed = nn.Sequential(
            nn.Linear(in_scalar_dim, n_scalar),
            nn.SiLU(),
            nn.Linear(n_scalar, n_scalar),
        )
        self.irreps_in = o3.Irreps(f"{n_scalar}x0e")
        self.irreps_hid = o3.Irreps(f"{n_scalar}x0e + {n_vec}x1o + {n_vec}x2e + {n_vec}x3o")
        self.irreps_out = o3.Irreps(f"{n_scalar}x0e + {n_out_vec}x1o + {n_out_vec}x2e + {n_out_vec}x3o")

        self.l1 = PharmEquivLayer(self.irreps_in, self.irreps_hid, lmax=3, k=k, r_max=r_max, edge_hid=48)
        self.l2 = PharmEquivLayer(self.irreps_hid, self.irreps_hid, lmax=3, k=k, r_max=r_max, edge_hid=48)

        self.attn_pool = nn.Sequential(nn.Linear(n_scalar, n_scalar), nn.SiLU(), nn.Linear(n_scalar, 1))
        self.global_pool = GlobalMultipolePool(n_scalar=n_scalar, n_vec=n_vec, num_rbf=16, r_max=12.0, mlp_hid=48)

        self.irreps_cat = self.irreps_hid + self.global_pool.irreps_out
        self.fuse_lin = o3.Linear(self.irreps_cat, self.irreps_out)
        self.fuse_norm = EquivRMSNorm(self.irreps_out)

    def forward(self, pos: torch.Tensor, x_feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h0 = self.embed(x_feat) * mask.unsqueeze(-1)
        h1 = self.l1(pos, h0, mask)
        h2 = self.l2(pos, h1, mask) + h1
        h_nodes = h2 * mask.unsqueeze(-1)

        s = h_nodes[..., :self.n_scalar]
        logits = self.attn_pool(s).squeeze(-1).masked_fill(mask < 0.5, -1e9)
        w = torch.softmax(logits, dim=-1) * mask
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        g_local = (h_nodes * w.unsqueeze(-1)).sum(dim=1)
        g_global = self.global_pool(pos, s, mask)

        g_cat = torch.cat([g_local, g_global], dim=-1)
        return self.fuse_norm(self.fuse_lin(g_cat))


class PharmOverlayNet(nn.Module):
    def __init__(self, in_scalar_dim: int = 24, active_ls=(1, 2, 3), c_per_l: int = 12,
                 c_kabsch: int = 16, gn_steps: int = 2, n_scalar: int = 24,
                 n_vec: int = 8, n_out_vec: int = 16, k: int = 10, r_max: float = 6.0,
                 device: torch.device = None):
        super().__init__()
        self.encoder = PharmGNNEncoder(
            in_scalar_dim=in_scalar_dim, n_scalar=n_scalar, n_vec=n_vec,
            n_out_vec=n_out_vec, k=k, r_max=r_max
        )
        self.head = MOGNRegistrationHead(
            self.encoder.irreps_out, active_ls=active_ls, c_per_l=c_per_l,
            c_kabsch=c_kabsch, gn_steps=gn_steps, device=device
        )
        self.readout_anchor = o3.Linear(self.encoder.irreps_out, o3.Irreps("1x1o"))

    def forward(self, pos_src, x_src, mask_src, pos_tgt, x_tgt, mask_tgt):
        g_src = self.encoder(pos_src, x_src, mask_src)
        g_tgt = self.encoder(pos_tgt, x_tgt, mask_tgt)
        R_pred, extra = self.head(g_src, g_tgt)
        a_src = self.readout_anchor(g_src)
        a_tgt = self.readout_anchor(g_tgt)
        extra["a_src"] = a_src
        extra["a_tgt"] = a_tgt
        extra["t_pred"] = a_tgt - torch.einsum("bij,bj->bi", R_pred, a_src)
        return R_pred, extra
