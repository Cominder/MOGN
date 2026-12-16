"""
bio_models.py — PoseBusters-424 Ligand SDF Loader and SO(3)-Equivariant Molecular GNN
(used by experiments/posebusters424_clustered_mf.py for SI Table S3).
"""
import glob
import math
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from mogn_head import MOGNRegistrationHead, MOGNHeteroDockingHead, svd_procrustes

AA_LIST = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}
ELEM_LIST = ["C", "N", "O", "S", "F", "P", "CL", "BR", "I"]
ELEM_TO_IDX = {e: i for i, e in enumerate(ELEM_LIST)}


def parse_pdb_ca_residues(pdb_path: str):
    """Parse C-alpha residue coordinates and amino acid types from a real PDB file."""
    residues = {}
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            alt_loc = line[16].strip()
            if alt_loc not in ("", "A", "1"):
                continue
            resname = line[17:20].strip().upper()
            chain = line[21].strip()
            resseq = line[22:27].strip()
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            key = (chain, resseq)
            if key not in residues:
                residues[key] = (np.array([x, y, z], dtype=np.float32), AA_TO_IDX.get(resname, 20))
    return residues


def kabsch_numpy(P: np.ndarray, Q: np.ndarray):
    """Align P -> Q via exact numpy Kabsch SVD. Returns R, t, rmsd_angstrom."""
    pc = P.mean(axis=0, keepdims=True)
    qc = Q.mean(axis=0, keepdims=True)
    P0 = P - pc
    Q0 = Q - qc
    H = Q0.T @ P0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ S @ Vt
    t = qc[0] - (R @ pc[0])
    P_al = (P @ R.T) + t
    rmsd = float(np.sqrt(np.mean(np.sum((P_al - Q) ** 2, axis=-1))))
    return R.astype(np.float32), t.astype(np.float32), rmsd



def load_posebusters_complexes(pb_root: str, pocket_radius: float = 8.5):
    """
    Load real experimentally resolved PoseBusters protein-drug PDB crystal complexes.
    Extracts drug heavy atoms (HETATM) and receptor binding pocket heavy atoms (ATOM within pocket_radius).
    """
    pdb_files = glob.glob(os.path.join(pb_root, "**", "structures", "all", "*.pdb"), recursive=True)
    if len(pdb_files) == 0:
        pdb_files = glob.glob(os.path.join(pb_root, "**", "*.pdb"), recursive=True)
    pdb_files.sort()
    complexes = []
    for path in pdb_files:
        name = os.path.splitext(os.path.basename(path))[0]
        rec_coords, rec_aa, rec_el = [], [], []
        lig_coords, lig_el = [], []
        with open(path, "r", errors="ignore") as f:
            for line in f:
                rec_type = line[:6].strip()
                if rec_type not in ("ATOM", "HETATM"):
                    continue
                resname = line[17:20].strip().upper()
                if resname in ("HOH", "WAT", "DOD"):
                    continue
                atom_name = line[12:16].strip().upper()
                elem = line[76:78].strip().upper() if len(line) >= 78 else ""
                if not elem:
                    elem = "".join(c for c in atom_name if c.isalpha())[:2]
                if elem == "H" or atom_name.startswith("H"):
                    continue
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError:
                    continue
                if rec_type == "ATOM":
                    rec_coords.append([x, y, z])
                    rec_aa.append(AA_TO_IDX.get(resname, 20))
                    rec_el.append(ELEM_TO_IDX.get(elem, len(ELEM_LIST)))
                else:
                    lig_coords.append([x, y, z])
                    lig_el.append(ELEM_TO_IDX.get(elem, len(ELEM_LIST)))

        if len(lig_coords) < 8 or len(rec_coords) < 20:
            continue
        xl = np.array(lig_coords, dtype=np.float32)
        el = np.array(lig_el, dtype=np.int64)
        xr_all = np.array(rec_coords, dtype=np.float32)
        aa_all = np.array(rec_aa, dtype=np.int64)
        er_all = np.array(rec_el, dtype=np.int64)

        # Extract true binding pocket atoms within pocket_radius of ANY ligand atom
        dmat = np.linalg.norm(xr_all[:, None, :] - xl[None, :, :], axis=-1).min(axis=1)
        mask = dmat <= pocket_radius
        if mask.sum() < 16:
            idx = np.argsort(dmat)[:32]
            mask = np.zeros(len(xr_all), dtype=bool)
            mask[idx] = True

        complexes.append({
            "pdb_id": name,
            "xl": xl,
            "el": el,
            "xr_pocket": xr_all[mask],
            "aa_pocket": aa_all[mask],
            "er_pocket": er_all[mask],
            "pocket_dist": dmat[mask],
        })
    return complexes


def sample_fixed_nodes(coords: np.ndarray, feats: np.ndarray, n_cap: int, priority: np.ndarray = None):
    """Pad or deterministically select n_cap nodes (by interface proximity or FPS), returning (coords, feats, mask)."""
    N = coords.shape[0]
    if N > n_cap:
        if priority is not None:
            idx = np.argsort(priority)[:n_cap]
        else:
            # Deterministic farthest-point sampling for full macromolecular coverage
            idx = np.zeros(n_cap, dtype=np.int64)
            dists = np.full(N, 1e12, dtype=np.float32)
            cur = 0
            for i in range(n_cap):
                idx[i] = cur
                d = np.sum((coords - coords[cur]) ** 2, axis=-1)
                dists = np.minimum(dists, d)
                cur = int(np.argmax(dists))
        coords = coords[idx]
        feats = feats[idx]
        N = n_cap

    out_c = np.zeros((n_cap, 3), dtype=np.float32)
    out_f = np.zeros((n_cap,) + feats.shape[1:], dtype=feats.dtype)
    mask = np.zeros((n_cap,), dtype=np.float32)
    out_c[:N] = coords
    out_f[:N] = feats
    mask[:N] = 1.0
    return out_c, out_f, mask


def random_so3_batch(B: int, device: torch.device) -> torch.Tensor:
    q = torch.randn(B, 4, device=device)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    return o3.quaternion_to_matrix(q)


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


class BioEquivLayer(nn.Module):
    """Sparse-kNN e3nn lmax=3 Tensor Field / Equivariant Message Passing Layer with node masking."""
    def __init__(self, irreps_in: o3.Irreps, irreps_out: o3.Irreps, lmax: int = 3, k: int = 12,
                 num_rbf: int = 16, r_max: float = 3.5):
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
            nn.Linear(num_rbf, 48), nn.SiLU(), nn.Linear(48, self.tp.weight_numel)
        )
        self.self_lin = o3.Linear(self.irreps_in, self.irreps_out)
        self.norm = EquivRMSNorm(self.irreps_out)

    def forward(self, pos: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # pos: (B, N, 3), h: (B, N, D), mask: (B, N) in {0, 1}
        B, N, _ = pos.shape
        k = min(self.k, max(N - 1, 1))
        diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # (B, N, N, 3)
        dist2 = (diff ** 2).sum(dim=-1)  # (B, N, N)
        # Mask out self and padded nodes from neighbor selection
        eye = torch.eye(N, device=pos.device, dtype=torch.bool).unsqueeze(0)
        invalid = eye | (mask.unsqueeze(1) < 0.5)
        dist2_m = dist2.masked_fill(invalid, 1e9)
        knn_d2, knn_idx = torch.topk(dist2_m, k=k, dim=-1, largest=False)
        knn_valid = (knn_d2 < 1e8).float() * mask.unsqueeze(-1)  # (B, N, k)
        knn_d = knn_d2.clamp(min=1e-6, max=1e6).sqrt()

        # Gather neighbor positions and features
        idx_pos = knn_idx.unsqueeze(-1).expand(B, N, k, 3)
        pos_j = torch.gather(pos.unsqueeze(1).expand(B, N, N, 3), 2, idx_pos)
        vec = pos_j - pos.unsqueeze(2)  # (B, N, k, 3)
        vec_safe = torch.where(knn_valid.unsqueeze(-1) > 0.5, vec, torch.tensor([1.0, 0.0, 0.0], device=pos.device))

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


class BioMacromolEncoder(nn.Module):
    """SE(3)-Equivariant lmax=3 Macromolecular Encoder for real proteins (21-AA) & drugs (10-elem)."""
    def __init__(self, num_types: int, n_scalar: int = 24, n_vec: int = 10, lmax: int = 3,
                 k: int = 12, r_max: float = 3.5):
        super().__init__()
        self.num_types = num_types
        self.n_scalar = n_scalar
        self.embed = nn.Embedding(num_types + 1, n_scalar)
        self.irreps_in = o3.Irreps(f"{n_scalar}x0e")
        self.irreps_hid = o3.Irreps(f"{n_scalar}x0e + {n_vec}x1o + {n_vec}x2e + {n_vec}x3o")
        self.l1 = BioEquivLayer(self.irreps_in, self.irreps_hid, lmax=lmax, k=k, r_max=r_max)
        self.l2 = BioEquivLayer(self.irreps_hid, self.irreps_hid, lmax=lmax, k=k, r_max=r_max)
        # Attention pooling using invariant scalar slice
        self.attn_pool = nn.Sequential(nn.Linear(n_scalar, n_scalar), nn.SiLU(), nn.Linear(n_scalar, 1))

    def encode_nodes(self, pos: torch.Tensor, types: torch.Tensor, mask: torch.Tensor):
        h0 = self.embed(types.clamp(min=0, max=self.num_types)) * mask.unsqueeze(-1)
        h1 = self.l1(pos, h0, mask)
        h2 = self.l2(pos, h1, mask) + h1
        return h2 * mask.unsqueeze(-1)

    def pool_global(self, h_nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s = h_nodes[..., :self.n_scalar]
        logits = self.attn_pool(s).squeeze(-1).masked_fill(mask < 0.5, -1e9)
        w = torch.softmax(logits, dim=-1) * mask
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return (h_nodes * w.unsqueeze(-1)).sum(dim=1)


class BioEquivGNN(nn.Module):
    """
    Independent SO(3)-Equivariant Molecular Graph Network for ligand-only rotation recovery.
    - mode='homo': shared encoder + MOGNRegistrationHead (unbound-to-bound protein / drug conformer)
    - mode='hetero': ligand + receptor encoders + SE(3)-invariant Cross-Attention IEGMN + MOGNHeteroDockingHead
    """
    def __init__(self, num_types_lig: int, num_types_rec: int = None, mode: str = "homo",
                 active_ls=(1, 2, 3), c_per_l: int = 8, c_kabsch: int = 16,
                 n_scalar: int = 24, n_vec: int = 10, k: int = 12, r_max: float = 3.5,
                 device: torch.device = None):
        super().__init__()
        self.mode = mode
        self.n_scalar = n_scalar
        self.enc_lig = BioMacromolEncoder(num_types_lig, n_scalar=n_scalar, n_vec=n_vec, k=k, r_max=r_max)
        irreps_out = self.enc_lig.irreps_hid

        if mode == "hetero":
            nt_r = num_types_rec if num_types_rec is not None else num_types_lig
            self.enc_rec = BioMacromolEncoder(nt_r, n_scalar=n_scalar, n_vec=n_vec, k=k, r_max=r_max)
            # SE(3)-invariant Cross-Attention IEGMN gating (preserves exact SE(3) x SE(3) equivariance!)
            self.q_proj = nn.Linear(n_scalar, n_scalar)
            self.k_proj = nn.Linear(n_scalar, n_scalar)
            self.v_proj = nn.Linear(n_scalar, n_scalar)
            self.gate_lig = nn.Sequential(nn.Linear(2 * n_scalar, n_scalar), nn.SiLU(), nn.Linear(n_scalar, 1))
            self.gate_rec = nn.Sequential(nn.Linear(2 * n_scalar, n_scalar), nn.SiLU(), nn.Linear(n_scalar, 1))
            self.head = MOGNHeteroDockingHead(
                irreps_out, active_ls=active_ls, c_per_l=c_per_l, c_kabsch=c_kabsch, gn_steps=2, device=device
            )
        else:
            self.enc_rec = self.enc_lig
            self.head = MOGNRegistrationHead(
                irreps_out, active_ls=active_ls, c_per_l=c_per_l, c_kabsch=c_kabsch, gn_steps=2, device=device
            )

    def forward(self, pos_l, typ_l, mask_l, pos_r, typ_r, mask_r):
        hl = self.enc_lig.encode_nodes(pos_l, typ_l, mask_l)
        hr = self.enc_rec.encode_nodes(pos_r, typ_r, mask_r)

        if self.mode == "hetero":
            sl = hl[..., :self.n_scalar]
            sr = hr[..., :self.n_scalar]
            # Cross-partner SE(3)-invariant scalar attention
            sim = torch.einsum("bid,bjd->bij", self.q_proj(sl), self.k_proj(sr)) / math.sqrt(self.n_scalar)
            sim_lr = sim.masked_fill(mask_r.unsqueeze(1) < 0.5, -1e9)
            sim_rl = sim.transpose(1, 2).masked_fill(mask_l.unsqueeze(1) < 0.5, -1e9)
            ctx_l = torch.einsum("bij,bjd->bid", torch.softmax(sim_lr, dim=-1), self.v_proj(sr))
            ctx_r = torch.einsum("bji,bid->bjd", torch.softmax(sim_rl, dim=-1), self.v_proj(sl))

            wl = self.gate_lig(torch.cat([sl, ctx_l], dim=-1)).squeeze(-1).masked_fill(mask_l < 0.5, -1e9)
            wr = self.gate_rec(torch.cat([sr, ctx_r], dim=-1)).squeeze(-1).masked_fill(mask_r < 0.5, -1e9)
            wl = torch.softmax(wl, dim=-1) * mask_l
            wr = torch.softmax(wr, dim=-1) * mask_r
            wl = wl / wl.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            wr = wr / wr.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            g_l = (hl * wl.unsqueeze(-1)).sum(dim=1)
            g_r = (hr * wr.unsqueeze(-1)).sum(dim=1)
        else:
            g_l = self.enc_lig.pool_global(hl, mask_l)
            g_r = self.enc_rec.pool_global(hr, mask_r)

        return self.head(g_l, g_r)
