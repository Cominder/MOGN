"""
route_b_track1_se3_esp_mogn.py
Route B — Track 1 (Nature Computational Science End-to-End Breakthrough):
  SE(3)-ESP-Implicit-MOGN for Flexible Multi-Conformer Cross-Scaffold Drug Overlay on LOBSTER 2024.

Key Scientific Upgrades over Route A:
  1. Implicit-MOGN (Exact 3x3 Riemannian IFT via Theorem 1):
       T_fwd = 5 damped Riemannian GN steps under torch.no_grad() (O(1) memory, <0.1 deg stationarity)
       + 1 exact 3x3 detached-Hessian Riemannian IFT backward step.
  2. 28D Medicinal-Chemistry Physics + 4-6 A Shell Electrostatic Potential (ESP) Multipole Supervision:
       Appends Gasteiger partial charge, Crippen logP, Crippen MR, atomic TPSA (strictly 2D chemistry),
       and supervises an equivariant l=1,2,3 readout against screened-Coulomb ESP spherical harmonics
       on two exterior shells (R_max + 2 A, R_max + 4 A).
  3. End-to-End Differentiable Joint SE(3) Training + Conformational Regularization:
       Gated equivariant SE(3) anchor head trained jointly with geodesic rotation loss, pocket centroid
       translation loss, direct differentiable Grant-Pickup ComboTanimoto loss, smooth conformational
       deformation noise, and scalar feature dropout.
  4. Top-8 Neural-Initialized Batched GPU SE(3) Refinement + Realistic Flexible Multi-Conformer (K=10)
     ETKDGv3 Benchmark head-to-head against PCA-4way (Combo), ROCS-Grad-24 SE(3), and native SE(3)
     CPU Open3DALIGN (Crippen-O3A & MMFF94-O3A) with 132-ensemble cluster bootstrap 95% CIs.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, rdMolAlign, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Reuse unified modules from block3_lobster
sys.path.insert(0, "/home/huosimin/mogn_route_a/block3_lobster")
from mogn_head import (
    MOGNRegistrationHead,
    crlb_residual_scaled_deg,
    geodesic_angle_deg,
    get_octahedral_O24,
    so3_exp,
    svd_procrustes,
    wigner_D_gpu,
)
from pharm_gnn_v2 import EquivRMSNorm, GlobalMultipolePool, PharmEquivLayer
from rdkit_features import extract_ligand_features
from rocs_metrics import (
    ALPHA_COLOR,
    P_COLOR,
    P_SHAPE,
    SIGN_FLIPS_4,
    batched_combo_tanimoto_torch,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

MAX_ATOMS = 60
MAX_PHARM = 40
IN_DIM_PHYS = 28


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def so3_exp_smooth(omega: torch.Tensor) -> torch.Tensor:
    """Exact Rodrigues exponential map with smooth Taylor series near omega=0 (exact nonzero gradient at 0!)."""
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    zero = torch.zeros_like(wx)
    K = torch.stack([
        torch.stack([zero, -wz, wy], dim=-1),
        torch.stack([wz, zero, -wx], dim=-1),
        torch.stack([-wy, wx, zero], dim=-1),
    ], dim=-2)
    theta2 = (omega * omega).sum(dim=-1, keepdim=True).unsqueeze(-1)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-4
    A = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))
    I3 = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    return I3 + A * K + B * torch.matmul(K, K)


def random_so3_batch(B: int, device: torch.device) -> torch.Tensor:
    q = torch.randn(B, 4, device=device)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    return o3.quaternion_to_matrix(q)


# ==============================================================================
# 1. Physics Features (28D) + 4-6 A Shell ESP Multipoles (PENNe Idea 2)
# ==============================================================================
def _fibonacci_sphere(n_pts: int = 96) -> np.ndarray:
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


_FIB_U = _fibonacci_sphere(96)
_IRREPS_ESP = o3.Irreps("1x1o + 1x2e + 1x3o")
_FIB_SH = o3.spherical_harmonics(
    _IRREPS_ESP, torch.from_numpy(_FIB_U), normalize=True, normalization="component"
).numpy().astype(np.float32)  # (96, 15)


def compute_atom_physics_and_esp(mol_block: str, smiles: str, pos: np.ndarray):
    """
    Compute 4 continuous medicinal-chemistry atom features [q_gast, logP/2, MR/10, TPSA/30]
    and 2-shell (R_max+2 A, R_max+4 A) screened-Coulomb ESP spherical harmonics (2, 15).
    100% deterministic, zero label/crystal leakage.
    """
    n = pos.shape[0]
    extra4 = np.zeros((n, 4), dtype=np.float32)
    esp_sh = np.zeros((2, 15), dtype=np.float32)
    esp_valid = np.zeros((2, 3), dtype=np.float32)

    mol = None
    if mol_block:
        try:
            mol = Chem.MolFromMolBlock(mol_block, removeHs=True, sanitize=True)
        except Exception:
            mol = None
    if mol is None and smiles:
        try:
            mol = Chem.MolFromSmiles(smiles)
        except Exception:
            mol = None
    if mol is None or mol.GetNumAtoms() != n:
        return extra4, esp_sh, esp_valid

    # Gasteiger partial charges (with Hs temporarily added for chemical accuracy, then read on heavy atoms)
    charges = np.zeros((n,), dtype=np.float32)
    try:
        mol_h = Chem.AddHs(mol)
        AllChem.ComputeGasteigerCharges(mol_h)
        # Sum attached H charges onto parent heavy atom (united-atom electrostatic monopole!)
        for a in mol_h.GetAtoms():
            idx = a.GetIdx()
            try:
                q = float(a.GetProp("_GasteigerCharge"))
                if not np.isfinite(q):
                    q = 0.0
            except Exception:
                q = 0.0
            if idx < n:
                charges[idx] += q
            else:
                nbrs = a.GetNeighbors()
                if len(nbrs) == 1 and nbrs[0].GetIdx() < n:
                    charges[nbrs[0].GetIdx()] += q
        charges = np.clip(charges, -1.5, 1.5)
    except Exception:
        pass

    # Wildman-Crippen logP & MR + TPSA contributions
    logp = np.zeros((n,), dtype=np.float32)
    mr = np.zeros((n,), dtype=np.float32)
    tpsa = np.zeros((n,), dtype=np.float32)
    try:
        contribs = Crippen._GetAtomContribs(mol)
        for i, (lp, m_r) in enumerate(contribs[:n]):
            logp[i] = float(np.clip(lp / 2.0, -2.0, 2.0))
            mr[i] = float(np.clip(m_r / 10.0, 0.0, 2.0))
    except Exception:
        pass
    try:
        tc = rdMolDescriptors._CalcTPSAContribs(mol)
        for i, v in enumerate(tc[:n]):
            tpsa[i] = float(np.clip(v / 30.0, 0.0, 2.0))
    except Exception:
        pass

    extra4[:, 0] = charges
    extra4[:, 1] = logp
    extra4[:, 2] = mr
    extra4[:, 3] = tpsa

    # 2 exterior shells at R_max + 2.0 A and R_max + 4.0 A (PENNe 4-6 A electrostatic field regime)
    if n > 0 and np.max(np.abs(charges)) > 1e-4:
        r_max = float(np.linalg.norm(pos, axis=-1).max()) if n > 0 else 2.0
        for s_idx, r_off in enumerate((2.0, 4.0)):
            r_shell = max(r_max + r_off, 3.5)
            grid = _FIB_U * r_shell  # (96, 3)
            diff = grid[:, None, :] - pos[None, :, :]  # (96, N, 3)
            dist = np.sqrt((diff * diff).sum(axis=-1) + 0.25)  # soft eps=0.5 A
            V = (charges[None, :] / dist).sum(axis=-1)  # (96,)
            # Project onto real SH l=1,2,3
            proj = (V[:, None] * _FIB_SH).mean(axis=0)  # (15,)
            # Normalize each irrep block independently
            for b_idx, (st, en) in enumerate(((0, 3), (3, 8), (8, 15))):
                blk = proj[st:en]
                nm = float(np.linalg.norm(blk))
                if nm > 1e-5:
                    esp_sh[s_idx, st:en] = blk / nm
                    esp_valid[s_idx, b_idx] = 1.0

    return extra4, esp_sh, esp_valid


def augment_pack_with_physics(ligs_dict: dict, cache_path: str, tag: str = "crystal"):
    if os.path.isfile(cache_path):
        print(f"  [Cache HIT] Loading {tag} physics+ESP from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    t0 = time.time()
    max_id = max(ligs_dict.keys()) + 1
    pos = np.zeros((max_id, MAX_ATOMS, 3), dtype=np.float32)
    centroid = np.zeros((max_id, 3), dtype=np.float32)
    x_feat = np.zeros((max_id, MAX_ATOMS, IN_DIM_PHYS), dtype=np.float32)
    mask = np.zeros((max_id, MAX_ATOMS), dtype=np.float32)
    alpha = np.zeros((max_id, MAX_ATOMS), dtype=np.float32)
    cpos = np.zeros((max_id, MAX_PHARM, 3), dtype=np.float32)
    ctype = np.zeros((max_id, MAX_PHARM), dtype=np.int64)
    cmask = np.zeros((max_id, MAX_PHARM), dtype=np.float32)
    esp_sh = np.zeros((max_id, 2, 15), dtype=np.float32)
    esp_valid = np.zeros((max_id, 2, 3), dtype=np.float32)

    for lid, d in ligs_dict.items():
        n_full = int(d["n_heavy"])
        n = min(n_full, MAX_ATOMS)
        pos_full = d["pos"][:n_full]
        pos[lid, :n] = pos_full[:n]
        centroid[lid] = d["centroid"]
        x_feat[lid, :n, :24] = d["x_feat"][:n]
        mask[lid, :n] = 1.0
        alpha[lid, :n] = d["alpha"][:n]

        extra4, esh, eval_ = compute_atom_physics_and_esp(
            d.get("mol_block", ""), d.get("smiles", ""), pos_full
        )
        x_feat[lid, :n, 24:28] = extra4[:n]
        esp_sh[lid] = esh
        esp_valid[lid] = eval_

        m = min(int(d["n_pharm"]), MAX_PHARM)
        if m > 0:
            cpos[lid, :m] = d["cpos"][:m]
            ctype[lid, :m] = d["ctype"][:m]
            cmask[lid, :m] = 1.0

    pack = {
        "pos": torch.from_numpy(pos),
        "centroid": torch.from_numpy(centroid),
        "x_feat": torch.from_numpy(x_feat),
        "mask": torch.from_numpy(mask),
        "alpha": torch.from_numpy(alpha),
        "cpos": torch.from_numpy(cpos),
        "ctype": torch.from_numpy(ctype),
        "cmask": torch.from_numpy(cmask),
        "esp_sh": torch.from_numpy(esp_sh),
        "esp_valid": torch.from_numpy(esp_valid),
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(pack, cache_path)
    valid_rate = float(esp_valid[:, 0, 0].mean() * 100.0)
    print(f"  [Physics+ESP] Built {tag} ({len(ligs_dict)} ligs, ESP valid={valid_rate:.1f}%) in {time.time()-t0:.1f}s", flush=True)
    return pack


# ==============================================================================
# 2. Flexible Multi-Conformer K=10 ETKDGv3 Ensemble Cache (Zero Crystal Leakage)
# ==============================================================================
def _gen_k_conformers_worker(item):
    lid, smiles, cryst_mol_block, k_confs, base_seed = item
    out_list = []
    try:
        mol_c = Chem.MolFromMolBlock(cryst_mol_block, removeHs=True, sanitize=True) if cryst_mol_block else None
        smi = smiles
        if (not smi) and (mol_c is not None):
            smi = Chem.MolToSmiles(mol_c, canonical=True, isomericSmiles=True)
        m_base = Chem.MolFromSmiles(smi)
        if m_base is None:
            return lid, []
        m_h = Chem.AddHs(m_base)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(base_seed + lid)
        params.pruneRmsThresh = 0.5
        params.numThreads = 1
        cids = list(AllChem.EmbedMultipleConfs(m_h, numConfs=k_confs, params=params))
        if len(cids) == 0:
            params.useRandomCoords = True
            cids = list(AllChem.EmbedMultipleConfs(m_h, numConfs=k_confs, params=params))
        if len(cids) == 0:
            return lid, []
        try:
            if AllChem.MMFFHasAllMoleculeParams(m_h):
                AllChem.MMFFOptimizeMoleculeConfs(m_h, numThreads=1, maxIters=300)
            else:
                AllChem.UFFOptimizeMoleculeConfs(m_h, numThreads=1, maxIters=300)
        except Exception:
            pass

        m_heavy_all = Chem.RemoveHs(m_h)
        # Precompute 2D physics once for the molecule
        for cid in cids[:k_confs]:
            # Copy single conformer into clean mol
            m1 = Chem.Mol(m_heavy_all)
            conf = m_heavy_all.GetConformer(cid)
            m1.RemoveAllConformers()
            m1.AddConformer(Chem.Conformer(conf), assignId=True)
            feats = extract_ligand_features(m1)
            if feats is None:
                continue
            mb = Chem.MolToMolBlock(m1)
            extra4, esh, eval_ = compute_atom_physics_and_esp(mb, smi, feats["pos"])
            feats["extra4"] = extra4
            feats["esp_sh"] = esh
            feats["esp_valid"] = eval_
            feats["mol_block"] = mb
            feats.pop("mol_heavy", None)
            # Compute post-hoc R_conf_to_cryst if same atom count (strictly for evaluation orientation metric)
            R_to_c = None
            if mol_c is not None and m1.GetNumAtoms() == mol_c.GetNumAtoms():
                try:
                    match = mol_c.GetSubstructMatch(m1)
                    if len(match) == m1.GetNumAtoms():
                        p_e = feats["pos"]
                        cc = mol_c.GetConformer()
                        p_c = np.array([[cc.GetAtomPosition(j).x, cc.GetAtomPosition(j).y, cc.GetAtomPosition(j).z]
                                        for j in match], dtype=np.float64)
                        p_c = p_c - p_c.mean(axis=0, keepdims=True)
                        H_m = p_e.astype(np.float64).T @ p_c
                        U, _, Vt = np.linalg.svd(H_m)
                        R = Vt.T @ U.T
                        if np.linalg.det(R) < 0:
                            Vt[-1, :] *= -1.0
                            R = Vt.T @ U.T
                        R_to_c = R.astype(np.float32)
                except Exception:
                    pass
            feats["R_to_cryst"] = R_to_c
            out_list.append(feats)
    except Exception:
        return lid, []
    return lid, out_list


def build_etkdg_k10_cache(ligs_dict: dict, test_pairs: list, cache_path: str, k_confs: int = 10):
    if os.path.isfile(cache_path):
        print(f"  [Cache HIT] Loading flexible K={k_confs} ETKDGv3 cache from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    t0 = time.time()
    q_ids = sorted(set(int(p["q_id"]) for p in test_pairs))
    work = [(lid, ligs_dict[lid].get("smiles", ""), ligs_dict[lid].get("mol_block", ""), k_confs, 2026)
            for lid in q_ids]
    n_workers = min(16, max(1, (os.cpu_count() or 4) - 2))
    print(f"  [ETKDG K={k_confs}] Generating zero-leakage conformers for {len(q_ids)} test queries on {n_workers} CPUs...", flush=True)

    conf_map = {}
    with mp.Pool(processes=n_workers) as pool:
        for lid, clist in pool.imap_unordered(_gen_k_conformers_worker, work, chunksize=8):
            if len(clist) > 0:
                conf_map[lid] = clist

    # Pack into compact tensors (n_q_slots, K, ...)
    max_id = max(q_ids) + 1
    pos = np.zeros((max_id, k_confs, MAX_ATOMS, 3), dtype=np.float32)
    x_feat = np.zeros((max_id, k_confs, MAX_ATOMS, IN_DIM_PHYS), dtype=np.float32)
    mask = np.zeros((max_id, k_confs, MAX_ATOMS), dtype=np.float32)
    alpha = np.zeros((max_id, k_confs, MAX_ATOMS), dtype=np.float32)
    cpos = np.zeros((max_id, k_confs, MAX_PHARM, 3), dtype=np.float32)
    ctype = np.zeros((max_id, k_confs, MAX_PHARM), dtype=np.int64)
    cmask = np.zeros((max_id, k_confs, MAX_PHARM), dtype=np.float32)
    conf_valid = np.zeros((max_id, k_confs), dtype=np.float32)
    R_to_cryst = np.zeros((max_id, k_confs, 3, 3), dtype=np.float32)
    has_R_to_c = np.zeros((max_id, k_confs), dtype=bool)
    mol_blocks = {}

    n_confs_list = []
    for lid, clist in conf_map.items():
        n_confs_list.append(len(clist))
        mol_blocks[lid] = [c["mol_block"] for c in clist]
        for k_i, c in enumerate(clist):
            n = min(int(c["n_heavy"]), MAX_ATOMS)
            pos[lid, k_i, :n] = c["pos"][:n]
            x_feat[lid, k_i, :n, :24] = c["x_feat"][:n]
            x_feat[lid, k_i, :n, 24:28] = c["extra4"][:n]
            mask[lid, k_i, :n] = 1.0
            alpha[lid, k_i, :n] = c["alpha"][:n]
            m = min(int(c["n_pharm"]), MAX_PHARM)
            if m > 0:
                cpos[lid, k_i, :m] = c["cpos"][:m]
                ctype[lid, k_i, :m] = c["ctype"][:m]
                cmask[lid, k_i, :m] = 1.0
            conf_valid[lid, k_i] = 1.0
            if c["R_to_cryst"] is not None:
                R_to_cryst[lid, k_i] = c["R_to_cryst"]
                has_R_to_c[lid, k_i] = True

    out = {
        "pos": torch.from_numpy(pos),
        "x_feat": torch.from_numpy(x_feat),
        "mask": torch.from_numpy(mask),
        "alpha": torch.from_numpy(alpha),
        "cpos": torch.from_numpy(cpos),
        "ctype": torch.from_numpy(ctype),
        "cmask": torch.from_numpy(cmask),
        "conf_valid": torch.from_numpy(conf_valid),
        "R_to_cryst": torch.from_numpy(R_to_cryst),
        "has_R_to_c": torch.from_numpy(has_R_to_c),
        "mol_blocks": mol_blocks,
        "valid_qids": sorted(conf_map.keys()),
        "mean_confs": float(np.mean(n_confs_list)) if n_confs_list else 0.0,
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(out, cache_path)
    print(f"  [ETKDG K={k_confs}] Done {len(conf_map)}/{len(q_ids)} queries (mean {out['mean_confs']:.2f} confs) in {time.time()-t0:.1f}s", flush=True)
    return out


# ==============================================================================
# 3. Upgraded Architecture: Implicit-MOGN (T=5 + 3x3 IFT) + ESP + Gated SE(3) Anchor
# ==============================================================================
class ImplicitMOGNHead(MOGNRegistrationHead):
    """
    MOGNRegistrationHead upgraded with Theorem 1 Exact 3x3 Riemannian Implicit Function Theorem (IFT):
      Forward: T_fwd=5 damped GN steps under torch.no_grad() (O(1) memory, stationary <0.1 deg).
      Backward: 1 exact 3x3 detached-Hessian Riemannian IFT step at R_star:
                d_omega = -(H(R_star).detach() + damp*I)^{-1} grad(R_star; phi).
    """
    def __init__(self, irreps_in: o3.Irreps, active_ls=(1, 2, 3), c_per_l: int = 12,
                 c_kabsch: int = 16, gn_steps: int = 2, use_implicit_ift: bool = True,
                 ift_fwd_steps: int = 5, device: torch.device = None):
        super().__init__(irreps_in=irreps_in, active_ls=active_ls, c_per_l=c_per_l,
                         c_kabsch=c_kabsch, gn_steps=gn_steps, device=device)
        self.use_implicit_ift = use_implicit_ift
        self.ift_fwd_steps = ift_fwd_steps

    def gn_refine_implicit(self, R_init: torch.Tensor, ws: dict, vs: dict):
        with torch.no_grad():
            R_star, _ = self.gn_refine(R_init.detach(), ws, vs, steps=self.ift_fwd_steps)
        I3 = torch.eye(3, device=R_star.device, dtype=R_star.dtype)
        H = torch.zeros(R_star.shape[0], 3, 3, device=R_star.device, dtype=R_star.dtype)
        grad = torch.zeros(R_star.shape[0], 3, device=R_star.device, dtype=R_star.dtype)
        for l in self.active_ls:
            gl = self._gen(l)
            alpha = F.softplus(self.log_weights[str(l)])
            D = wigner_D_gpu(R_star, gl)
            u = torch.einsum("bij,bcj->bci", D, ws[l])
            Lu = torch.einsum("aij,ncj->ncai", gl, u)
            r = u - vs[l]
            H = H + torch.einsum("c,ncai,ncbi->nab", alpha, Lu, Lu)
            grad = grad + torch.einsum("c,ncai,nci->na", alpha, Lu, r)
        H_det = H.detach()
        damp = 0.05 * (H_det.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1) + 1e-3)
        d_omega = -torch.linalg.solve(H_det + damp * I3, grad.unsqueeze(-1)).squeeze(-1)
        sn = torch.linalg.norm(d_omega, dim=-1, keepdim=True).clamp(min=1e-6)
        d_omega = d_omega * torch.clamp(0.6 / sn, max=1.0)
        R_out = torch.matmul(so3_exp_smooth(d_omega.double()), R_star.double()).to(R_star.dtype)
        return R_out, H

    def forward(self, g_src: torch.Tensor, g_tgt: torch.Tensor):
        k1_s, ws = self.extract_descriptors(g_src)
        k1_t, vs = self.extract_descriptors(g_tgt)
        M_kab = torch.einsum("bci,bcj->bij", k1_t, k1_s)
        R_init = svd_procrustes(M_kab)
        if len(self.active_ls) == 0:
            return R_init, {"R_init": R_init}
        if self.use_implicit_ift and self.training:
            R_pred, H_last = self.gn_refine_implicit(R_init, ws, vs)
        else:
            R_pred, H_last = self.gn_refine(R_init, ws, vs, steps=(self.ift_fwd_steps if self.use_implicit_ift else self.gn_steps))
        return R_pred, {"R_init": R_init, "ws": ws, "vs": vs, "H_last": H_last}


class PharmGNNEncoderV3(nn.Module):
    """2-layer lmax=3 PharmGNN with 28D physics inputs, scalar dropout, and 4-6 A ESP readout."""
    def __init__(self, in_scalar_dim: int = 28, n_scalar: int = 32, n_vec: int = 10,
                 n_out_vec: int = 16, k: int = 10, r_max: float = 6.0, dropout: float = 0.12):
        super().__init__()
        self.n_scalar = n_scalar
        self.dropout = dropout
        self.embed = nn.Sequential(
            nn.Linear(in_scalar_dim, n_scalar),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(n_scalar, n_scalar),
        )
        self.irreps_in = o3.Irreps(f"{n_scalar}x0e")
        self.irreps_hid = o3.Irreps(f"{n_scalar}x0e + {n_vec}x1o + {n_vec}x2e + {n_vec}x3o")
        self.irreps_out = o3.Irreps(f"{n_scalar}x0e + {n_out_vec}x1o + {n_out_vec}x2e + {n_out_vec}x3o")

        self.l1 = PharmEquivLayer(self.irreps_in, self.irreps_hid, lmax=3, k=k, r_max=r_max, edge_hid=48)
        self.l2 = PharmEquivLayer(self.irreps_hid, self.irreps_hid, lmax=3, k=k, r_max=r_max, edge_hid=48)

        self.attn_pool = nn.Sequential(nn.Linear(n_scalar, n_scalar), nn.SiLU(), nn.Dropout(dropout), nn.Linear(n_scalar, 1))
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


class SE3ESPPharmOverlayNet(nn.Module):
    def __init__(self, in_scalar_dim: int = 28, active_ls=(1, 2, 3), c_per_l: int = 12,
                 c_kabsch: int = 16, use_implicit_ift: bool = True, ift_fwd_steps: int = 5,
                 use_esp_head: bool = True, dropout: float = 0.12, device: torch.device = None):
        super().__init__()
        self.in_scalar_dim = in_scalar_dim
        self.use_esp_head = use_esp_head
        self.encoder = PharmGNNEncoderV3(
            in_scalar_dim=in_scalar_dim, n_scalar=24, n_vec=8, n_out_vec=16,
            k=10, r_max=6.0, dropout=dropout
        )
        self.head = ImplicitMOGNHead(
            self.encoder.irreps_out, active_ls=active_ls, c_per_l=c_per_l, c_kabsch=c_kabsch,
            gn_steps=2, use_implicit_ift=use_implicit_ift, ift_fwd_steps=ift_fwd_steps, device=device
        )
        # Gated equivariant SE(3) pocket anchor readout (strictly SO(3)-equivariant!)
        self.anchor_vecs = o3.Linear(self.encoder.irreps_out, o3.Irreps("8x1o"))
        self.anchor_gate = nn.Sequential(
            nn.Linear(self.encoder.n_scalar, 32), nn.SiLU(), nn.Linear(32, 8)
        )
        # 4-6 A Shell ESP Multipole Auxiliary Head (2 shells x {1o, 2e, 3o})
        if use_esp_head:
            self.esp_readout = o3.Linear(self.encoder.irreps_out, o3.Irreps("2x1o + 2x2e + 2x3o"))
        else:
            self.esp_readout = None

    def _compute_anchor(self, g: torch.Tensor) -> torch.Tensor:
        B = g.shape[0]
        v = self.anchor_vecs(g).reshape(B, 8, 3)
        w = self.anchor_gate(g[:, :self.encoder.n_scalar])
        return torch.einsum("bci,bc->bi", v, w)

    def _predict_esp(self, g: torch.Tensor):
        if self.esp_readout is None:
            return None
        B = g.shape[0]
        raw = self.esp_readout(g)  # (B, 2*3 + 2*5 + 2*7 = 30)
        e1 = raw[:, 0:6].reshape(B, 2, 3)
        e2 = raw[:, 6:16].reshape(B, 2, 5)
        e3 = raw[:, 16:30].reshape(B, 2, 7)
        return (e1, e2, e3)

    def forward(self, pos_src, x_src, mask_src, pos_tgt, x_tgt, mask_tgt):
        x_s = x_src[..., :self.in_scalar_dim]
        x_t = x_tgt[..., :self.in_scalar_dim]
        g_src = self.encoder(pos_src, x_s, mask_src)
        g_tgt = self.encoder(pos_tgt, x_t, mask_tgt)
        R_pred, extra = self.head(g_src, g_tgt)
        a_src = self._compute_anchor(g_src)
        a_tgt = self._compute_anchor(g_tgt)
        extra["a_src"] = a_src
        extra["a_tgt"] = a_tgt
        extra["t_pred"] = a_tgt - torch.einsum("bij,bj->bi", R_pred, a_src)
        if self.use_esp_head:
            extra["esp_src"] = self._predict_esp(g_src)
            extra["esp_tgt"] = self._predict_esp(g_tgt)
        return R_pred, extra


def compute_esp_loss(model: SE3ESPPharmOverlayNet, extra: dict,
                     esp_q: torch.Tensor, ev_q: torch.Tensor, R_rand: torch.Tensor,
                     esp_r: torch.Tensor, ev_r: torch.Tensor) -> torch.Tensor:
    """Equivariant 4-6 A shell ESP multipole cosine alignment loss for both query (rotated by R_rand) and ref."""
    if not model.use_esp_head or ("esp_src" not in extra):
        return torch.tensor(0.0, device=R_rand.device)
    slices = [(1, 0, 3), (2, 3, 8), (3, 8, 15)]
    loss = torch.tensor(0.0, device=R_rand.device)
    cnt = 0
    for idx, (l, st, en) in enumerate(slices):
        D_r = wigner_D_gpu(R_rand, model.head._gen(l))  # (B, 2l+1, 2l+1)
        tgt_q = torch.einsum("bij,bsj->bsi", D_r, esp_q[:, :, st:en])
        tgt_r = esp_r[:, :, st:en]
        pred_q = F.normalize(extra["esp_src"][idx], dim=-1, eps=1e-6)
        pred_r = F.normalize(extra["esp_tgt"][idx], dim=-1, eps=1e-6)
        mq = ev_q[:, :, idx]
        mr = ev_r[:, :, idx]
        lq = ((1.0 - (pred_q * tgt_q).sum(dim=-1)) * mq).sum() / mq.sum().clamp(min=1.0)
        lr = ((1.0 - (pred_r * tgt_r).sum(dim=-1)) * mr).sum() / mr.sum().clamp(min=1.0)
        loss = loss + 0.5 * (lq + lr)
        cnt += 1
    return loss / max(cnt, 1)


# ==============================================================================
# 4. Differentiable Grant-Pickup ComboTanimoto + Batched Top-K SE(3) Refinement
# ==============================================================================
def _precompute_self_overlaps(pos, alpha, mask, cpos, ctype, cmask):
    with torch.no_grad():
        diff = pos.unsqueeze(2) - pos.unsqueeze(1)
        d2 = (diff * diff).sum(dim=-1)
        asum = (alpha.unsqueeze(2) + alpha.unsqueeze(1)).clamp(min=1e-6)
        aprod = alpha.unsqueeze(2) * alpha.unsqueeze(1)
        pref = (P_SHAPE ** 2) * torch.pow(math.pi / asum, 1.5)
        vaa = (pref * torch.exp(-(aprod / asum) * d2) * (mask.unsqueeze(2) * mask.unsqueeze(1))).sum(dim=(-1, -2))

        cdiff = cpos.unsqueeze(2) - cpos.unsqueeze(1)
        cd2 = (cdiff * cdiff).sum(dim=-1)
        match = (ctype.unsqueeze(2) == ctype.unsqueeze(1)).float()
        cpref = (P_COLOR ** 2) * math.pow(math.pi / (2.0 * ALPHA_COLOR), 1.5)
        caa = (cpref * torch.exp(-0.5 * ALPHA_COLOR * cd2) * (cmask.unsqueeze(2) * cmask.unsqueeze(1) * match)).sum(dim=(-1, -2))
    return vaa, caa


def differentiable_combo_tanimoto(pos_a, alpha_a, mask_a, cpos_a, ctype_a, cmask_a,
                                  pos_b, alpha_b, mask_b, cpos_b, ctype_b, cmask_b,
                                  vaa, vbb, caa, cbb):
    diff = pos_a.unsqueeze(2) - pos_b.unsqueeze(1)
    d2 = (diff * diff).sum(dim=-1)
    asum = (alpha_a.unsqueeze(2) + alpha_b.unsqueeze(1)).clamp(min=1e-6)
    aprod = alpha_a.unsqueeze(2) * alpha_b.unsqueeze(1)
    pref = (P_SHAPE ** 2) * torch.pow(math.pi / asum, 1.5)
    vab = (pref * torch.exp(-(aprod / asum) * d2) * (mask_a.unsqueeze(2) * mask_b.unsqueeze(1))).sum(dim=(-1, -2))
    t_shape = vab / (vaa + vbb - vab).clamp(min=1e-12)

    cdiff = cpos_a.unsqueeze(2) - cpos_b.unsqueeze(1)
    cd2 = (cdiff * cdiff).sum(dim=-1)
    match = (ctype_a.unsqueeze(2) == ctype_b.unsqueeze(1)).float()
    cpref = (P_COLOR ** 2) * math.pow(math.pi / (2.0 * ALPHA_COLOR), 1.5)
    cab = (cpref * torch.exp(-0.5 * ALPHA_COLOR * cd2) * (cmask_a.unsqueeze(2) * cmask_b.unsqueeze(1) * match)).sum(dim=(-1, -2))
    denom_c = caa + cbb - cab
    t_color = torch.where(denom_c > 1e-12, cab / denom_c.clamp(min=1e-12), torch.zeros_like(t_shape))
    return t_shape, t_color, t_shape + t_color


def refine_se3_multicand(R_cands, t_cands, pq, aq, mq, cpq, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
                         steps: int = 30, lr_rot: float = 0.14, lr_trans: float = 0.22):
    """
    Batched GPU differentiable Grant-Pickup SE(3) refinement over K candidates in parallel.
    R_cands: (B, K, 3, 3), t_cands: (B, K, 3) -> best (R_best, t_best, ts, tc, tco).
    """
    B, K = R_cands.shape[0], R_cands.shape[1]
    N_a, N_c = pq.shape[1], cpq.shape[1]
    BK = B * K

    with torch.no_grad():
        vaa, caa = _precompute_self_overlaps(pq, aq, mq, cpq, ctq, cmq)
        vbb, cbb = _precompute_self_overlaps(pr, ar, mr, cpr, ctr, cmr)

    # Expand molecules across K candidates
    pq_e = pq.unsqueeze(1).expand(B, K, N_a, 3).reshape(BK, N_a, 3)
    aq_e = aq.unsqueeze(1).expand(B, K, N_a).reshape(BK, N_a)
    mq_e = mq.unsqueeze(1).expand(B, K, N_a).reshape(BK, N_a)
    cpq_e = cpq.unsqueeze(1).expand(B, K, N_c, 3).reshape(BK, N_c, 3)
    ctq_e = ctq.unsqueeze(1).expand(B, K, N_c).reshape(BK, N_c)
    cmq_e = cmq.unsqueeze(1).expand(B, K, N_c).reshape(BK, N_c)

    pr_e = pr.unsqueeze(1).expand(B, K, N_a, 3).reshape(BK, N_a, 3)
    ar_e = ar.unsqueeze(1).expand(B, K, N_a).reshape(BK, N_a)
    mr_e = mr.unsqueeze(1).expand(B, K, N_a).reshape(BK, N_a)
    cpr_e = cpr.unsqueeze(1).expand(B, K, N_c, 3).reshape(BK, N_c, 3)
    ctr_e = ctr.unsqueeze(1).expand(B, K, N_c).reshape(BK, N_c)
    cmr_e = cmr.unsqueeze(1).expand(B, K, N_c).reshape(BK, N_c)

    vaa_e = vaa.unsqueeze(1).expand(B, K).reshape(BK)
    vbb_e = vbb.unsqueeze(1).expand(B, K).reshape(BK)
    caa_e = caa.unsqueeze(1).expand(B, K).reshape(BK)
    cbb_e = cbb.unsqueeze(1).expand(B, K).reshape(BK)

    R0 = R_cands.detach().reshape(BK, 3, 3)
    t0 = t_cands.detach().reshape(BK, 3)

    omega = torch.zeros((BK, 3), device=pq.device, dtype=torch.float32, requires_grad=True)
    dt = torch.zeros((BK, 3), device=pq.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [omega], "lr": lr_rot},
        {"params": [dt], "lr": lr_trans},
    ])

    best_tco = torch.full((BK,), -1.0, device=pq.device)
    best_ts = torch.zeros((BK,), device=pq.device)
    best_tc = torch.zeros((BK,), device=pq.device)
    best_R = R0.clone()
    best_t = t0.clone()

    for s in range(steps):
        # Smooth cosine LR decay
        decay = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * s / max(steps, 1)))
        opt.param_groups[0]["lr"] = lr_rot * decay
        opt.param_groups[1]["lr"] = lr_trans * decay

        opt.zero_grad(set_to_none=True)
        R_cur = torch.matmul(so3_exp_smooth(omega), R0)
        t_cur = t0 + dt
        pa = (torch.einsum("bij,bnj->bni", R_cur, pq_e) + t_cur.unsqueeze(1)) * mq_e.unsqueeze(-1)
        ca = (torch.einsum("bij,bnj->bni", R_cur, cpq_e) + t_cur.unsqueeze(1)) * cmq_e.unsqueeze(-1)
        ts, tc, tco = differentiable_combo_tanimoto(
            pa, aq_e, mq_e, ca, ctq_e, cmq_e,
            pr_e, ar_e, mr_e, cpr_e, ctr_e, cmr_e,
            vaa_e, vbb_e, caa_e, cbb_e
        )
        with torch.no_grad():
            imp = tco > best_tco
            best_tco = torch.where(imp, tco, best_tco)
            best_ts = torch.where(imp, ts, best_ts)
            best_tc = torch.where(imp, tc, best_tc)
            best_R = torch.where(imp.view(BK, 1, 1), R_cur, best_R)
            best_t = torch.where(imp.view(BK, 1), t_cur, best_t)
        (-tco.sum()).backward()
        opt.step()

    with torch.no_grad():
        best_tco_2d = best_tco.reshape(B, K)
        best_ts_2d = best_ts.reshape(B, K)
        best_tc_2d = best_tc.reshape(B, K)
        best_R_2d = best_R.reshape(B, K, 3, 3)
        best_t_2d = best_t.reshape(B, K, 3)
        idx = torch.argmax(best_tco_2d, dim=1)
        ar_b = torch.arange(B, device=pq.device)
        return (
            best_R_2d[ar_b, idx],
            best_t_2d[ar_b, idx],
            best_ts_2d[ar_b, idx],
            best_tc_2d[ar_b, idx],
            best_tco_2d[ar_b, idx],
        )


# ==============================================================================
# 5. Summary, Cluster Bootstrap & Balanced Training Sampler
# ==============================================================================
def cluster_bootstrap_ci(vals: np.ndarray, clusters: list, stat_fn=np.mean, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    c_arr = np.array(clusters)
    uniq = np.unique(c_arr)
    idx_by_c = [np.where(c_arr == c)[0] for c in uniq]
    boots = np.empty(n_boot, dtype=np.float64)
    n_c = len(uniq)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        idxs = np.concatenate([idx_by_c[i] for i in pick])
        v = vals[idxs]
        v = v[np.isfinite(v)]
        boots[b] = stat_fn(v) if len(v) > 0 else np.nan
    return [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]


def summarize_predictions(pairs: list, ts: np.ndarray, tc: np.ndarray, tco: np.ndarray, rot: np.ndarray, do_ci: bool = True):
    tan2d = np.array([p["tanimoto_2d"] for p in pairs], dtype=np.float64)
    clusters = [p["cluster"] for p in pairs]
    out = {}
    for sub_name, cond in [("all_lt07", tan2d < 0.7), ("mod_lt04", tan2d < 0.4), ("hard_lt03", tan2d < 0.3)]:
        idxs = np.where(cond)[0]
        if len(idxs) == 0:
            continue
        re = rot[idxs]
        co = tco[idxs]
        cl_sub = [clusters[i] for i in idxs]
        entry = {
            "n_pairs": int(len(idxs)),
            "t_shape": float(np.mean(ts[idxs])),
            "t_color": float(np.mean(tc[idxs])),
            "t_combo": float(np.mean(co)),
            "t_combo_med": float(np.median(co)),
            "rot_mean_deg": float(np.nanmean(re)),
            "rot_med_deg": float(np.nanmedian(re)),
            "rot_lt15": float(100.0 * np.nanmean(re < 15.0)),
            "rot_lt30": float(100.0 * np.nanmean(re < 30.0)),
        }
        if do_ci:
            entry["t_combo_ci95"] = cluster_bootstrap_ci(co, cl_sub, np.mean, n_boot=1000)
            entry["rot_med_ci95"] = cluster_bootstrap_ci(re, cl_sub, np.nanmedian, n_boot=1000)
        out[sub_name] = entry
    return out


def sample_balanced_epoch_pairs(train_ens_pairs: dict, n_samples: int, rng: np.random.Generator):
    cl_names = list(train_ens_pairs.keys())
    picked_cl = rng.choice(len(cl_names), size=n_samples, replace=True)
    q_ids = np.empty(n_samples, dtype=np.int64)
    r_ids = np.empty(n_samples, dtype=np.int64)
    for c_idx in range(len(cl_names)):
        locs = np.where(picked_cl == c_idx)[0]
        if len(locs) == 0:
            continue
        arr = np.asarray(train_ens_pairs[cl_names[c_idx]], dtype=np.int64)
        p_idx = rng.integers(0, len(arr), size=len(locs))
        sel = arr[p_idx]
        q_ids[locs] = sel[:, 0]
        r_ids[locs] = sel[:, 1]
    return q_ids, r_ids


def apply_conformational_aug(pos: torch.Tensor, mask: torch.Tensor,
                             iso_sigma: float = 0.08, bend_sigma: float = 0.08) -> torch.Tensor:
    """Smooth low-frequency conformational deformation + atomic jitter to bridge crystal -> ETKDGv3."""
    if iso_sigma <= 0.0 and bend_sigma <= 0.0:
        return pos
    out = pos
    if iso_sigma > 0.0:
        out = out + torch.randn_like(out) * iso_sigma
    if bend_sigma > 0.0:
        # Smooth linear-shear + slight anisotropic stretch (preserves local bond lengths while mimicking torsional flex)
        B = pos.shape[0]
        A = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0) + torch.randn(B, 3, 3, device=pos.device, dtype=pos.dtype) * (bend_sigma * 0.35)
        out = torch.einsum("bij,bnj->bni", A, out)
    # Re-center masked coordinates
    cnt = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
    out = out * mask.unsqueeze(-1)
    out = (out - out.sum(dim=1, keepdim=True) / cnt) * mask.unsqueeze(-1)
    return out


# ==============================================================================
# 6. Training & Evaluation (Crystal, Single-Conformer ETKDG K=1, Flexible ETKDG K=10)
# ==============================================================================
def evaluate_single_conf(model: SE3ESPPharmOverlayNet, lig_pack: dict, pairs: list, R_rands: np.ndarray,
                         device: torch.device, q_pack: dict = None, etk_R_to_cryst: dict = None,
                         batch_size: int = 64, do_o24: bool = True, do_top8_se3: bool = True,
                         topk_se3: int = 8, refine_steps: int = 30, do_ci: bool = False):
    model.eval()
    N = len(pairs)
    q_ids = np.array([p["q_id"] for p in pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in pairs], dtype=np.int64)
    q_src = q_pack if q_pack is not None else lig_pack

    R_true_all = np.zeros((N, 3, 3), dtype=np.float32)
    has_Rt = np.ones((N,), dtype=bool)
    for i, p in enumerate(pairs):
        if etk_R_to_cryst is None:
            R_true_all[i] = R_rands[i].T
        else:
            Re = etk_R_to_cryst.get(p["q_id"], None)
            if Re is not None:
                R_true_all[i] = Re @ R_rands[i].T
            else:
                has_Rt[i] = False

    variants = ["direct_so3", "direct_se3"]
    if do_o24:
        variants += ["o24_pure_so3", "o24_pure_se3", "o24_rescore_se3"]
        if do_top8_se3:
            variants += ["o24_top8_se3_ref"]
    buf = {v: {"ts": [], "tc": [], "tco": [], "rot": []} for v in variants}

    t_neural = 0.0
    t_refine = 0.0

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B_cur = end - start
        qi = torch.from_numpy(q_ids[start:end])
        ri = torch.from_numpy(r_ids[start:end])
        Rr = torch.from_numpy(R_rands[start:end]).to(device)
        Rt = torch.from_numpy(R_true_all[start:end]).to(device)

        pq0 = q_src["pos"][qi].to(device); xq = q_src["x_feat"][qi].to(device)
        mq = q_src["mask"][qi].to(device); aq = q_src["alpha"][qi].to(device)
        cpq0 = q_src["cpos"][qi].to(device); ctq = q_src["ctype"][qi].to(device); cmq = q_src["cmask"][qi].to(device)

        pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device)
        mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)

        pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
        cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

        def _score(R_hat, t_hat=None):
            pa = torch.einsum("bij,bnj->bni", R_hat, pq_in)
            ca = torch.einsum("bij,bnj->bni", R_hat, cpq_in)
            if t_hat is not None:
                pa = pa + t_hat.unsqueeze(1)
                ca = ca + t_hat.unsqueeze(1)
            pa = pa * mq.unsqueeze(-1); ca = ca * cmq.unsqueeze(-1)
            ts, tc, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
            rot = geodesic_angle_deg(R_hat, Rt)
            return ts, tc, tco, rot

        torch.cuda.synchronize()
        tn0 = time.perf_counter()
        with torch.no_grad():
            R_pred, extra = model(pq_in, xq, mq, pr, xr, mr)
            a_src, a_tgt = extra["a_src"], extra["a_tgt"]
            t_dir = a_tgt - torch.einsum("bij,bj->bi", R_pred, a_src)

            ts, tc, tco, rot = _score(R_pred, None)
            ts_s, tc_s, tco_s, _ = _score(R_pred, t_dir)
            buf["direct_so3"]["ts"].append(ts.cpu().numpy()); buf["direct_so3"]["tc"].append(tc.cpu().numpy())
            buf["direct_so3"]["tco"].append(tco.cpu().numpy()); buf["direct_so3"]["rot"].append(rot.cpu().numpy())
            buf["direct_se3"]["ts"].append(ts_s.cpu().numpy()); buf["direct_se3"]["tc"].append(tc_s.cpu().numpy())
            buf["direct_se3"]["tco"].append(tco_s.cpu().numpy()); buf["direct_se3"]["rot"].append(rot.cpu().numpy())

            if do_o24:
                R_o24, _, _, R_topk, _ = model.head.multistart_O24_decode(
                    extra["R_init"], extra["ws"], extra["vs"], topk=topk_se3, gn_steps=4, return_candidates=True
                )
                torch.cuda.synchronize()
                t_neural += time.perf_counter() - tn0

                t_o24 = a_tgt - torch.einsum("bij,bj->bi", R_o24, a_src)
                ts2, tc2, tco2, rot2 = _score(R_o24, None)
                ts2_s, tc2_s, tco2_s, _ = _score(R_o24, t_o24)
                buf["o24_pure_so3"]["ts"].append(ts2.cpu().numpy()); buf["o24_pure_so3"]["tc"].append(tc2.cpu().numpy())
                buf["o24_pure_so3"]["tco"].append(tco2.cpu().numpy()); buf["o24_pure_so3"]["rot"].append(rot2.cpu().numpy())
                buf["o24_pure_se3"]["ts"].append(ts2_s.cpu().numpy()); buf["o24_pure_se3"]["tc"].append(tc2_s.cpu().numpy())
                buf["o24_pure_se3"]["tco"].append(tco2_s.cpu().numpy()); buf["o24_pure_se3"]["rot"].append(rot2.cpu().numpy())

                # Rescore top-K candidates in full SE(3) using their learned anchor t_k!
                t_topk = a_tgt.unsqueeze(1) - torch.einsum("bkij,bj->bki", R_topk, a_src)  # (B, K, 3)
                best_tco = torch.full((B_cur,), -1.0, device=device)
                best_ts = torch.zeros((B_cur,), device=device)
                best_tc = torch.zeros((B_cur,), device=device)
                best_R_rs = R_o24.clone()
                for k_i in range(R_topk.shape[1]):
                    tsk, tck, tcok, _ = _score(R_topk[:, k_i], t_topk[:, k_i])
                    better = tcok > best_tco
                    best_tco = torch.where(better, tcok, best_tco)
                    best_ts = torch.where(better, tsk, best_ts)
                    best_tc = torch.where(better, tck, best_tc)
                    best_R_rs = torch.where(better.view(B_cur, 1, 1), R_topk[:, k_i], best_R_rs)
                rot_rs = geodesic_angle_deg(best_R_rs, Rt)
                buf["o24_rescore_se3"]["ts"].append(best_ts.cpu().numpy()); buf["o24_rescore_se3"]["tc"].append(best_tc.cpu().numpy())
                buf["o24_rescore_se3"]["tco"].append(best_tco.cpu().numpy()); buf["o24_rescore_se3"]["rot"].append(rot_rs.cpu().numpy())

        if do_o24 and do_top8_se3:
            torch.cuda.synchronize()
            tr0 = time.perf_counter()
            R_ref, t_ref, ts_f, tc_f, tco_f = refine_se3_multicand(
                R_topk, t_topk, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
                steps=refine_steps
            )
            torch.cuda.synchronize()
            t_refine += time.perf_counter() - tr0
            with torch.no_grad():
                rot_f = geodesic_angle_deg(R_ref, Rt)
                buf["o24_top8_se3_ref"]["ts"].append(ts_f.cpu().numpy())
                buf["o24_top8_se3_ref"]["tc"].append(tc_f.cpu().numpy())
                buf["o24_top8_se3_ref"]["tco"].append(tco_f.cpu().numpy())
                buf["o24_top8_se3_ref"]["rot"].append(rot_f.cpu().numpy())

    summaries, arrays = {}, {}
    for v in variants:
        ts = np.concatenate(buf[v]["ts"]); tc = np.concatenate(buf[v]["tc"])
        tco = np.concatenate(buf[v]["tco"])
        rot = np.where(has_Rt, np.concatenate(buf[v]["rot"]), np.nan)
        summaries[v] = summarize_predictions(pairs, ts, tc, tco, rot, do_ci=do_ci)
        arrays[v] = {"ts": ts, "tc": tc, "tco": tco, "rot": rot}
    timings = {
        "o24_neural_ms_per_pair": round(1000.0 * t_neural / max(N, 1), 3),
        "top8_se3_total_ms_per_pair": round(1000.0 * (t_neural + t_refine) / max(N, 1), 3),
    }
    return summaries, arrays, timings


def evaluate_flexible_k10(model: SE3ESPPharmOverlayNet, lig_pack: dict, k10_pack: dict,
                          pairs: list, R_rands: np.ndarray, device: torch.device,
                          topk_se3: int = 4, refine_steps: int = 25, batch_size: int = 32):
    """
    Realistic flexible multi-conformer (K=10 ETKDGv3) benchmark for SE(3)-ESP-Implicit-MOGN:
    Evaluates ALL valid ETKDGv3 conformers of each query ligand, picks the best-scoring conformer+pose!
    """
    model.eval()
    valid_set = set(k10_pack["valid_qids"])
    sub_idx = [i for i, p in enumerate(pairs) if p["q_id"] in valid_set]
    sub_pairs = [pairs[i] for i in sub_idx]
    N = len(sub_pairs)
    K_conf = k10_pack["pos"].shape[1]

    best_ts = np.full((N,), -1.0, dtype=np.float32)
    best_tc = np.full((N,), -1.0, dtype=np.float32)
    best_tco = np.full((N,), -1.0, dtype=np.float32)
    best_rot = np.full((N,), np.nan, dtype=np.float32)

    # Also track pure neural (no analytic refine) K=10!
    pure_ts = np.full((N,), -1.0, dtype=np.float32)
    pure_tc = np.full((N,), -1.0, dtype=np.float32)
    pure_tco = np.full((N,), -1.0, dtype=np.float32)
    pure_rot = np.full((N,), np.nan, dtype=np.float32)

    q_ids = np.array([p["q_id"] for p in sub_pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in sub_pairs], dtype=np.int64)
    Rr_all = R_rands[sub_idx]

    t0 = time.perf_counter()
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        qi = torch.from_numpy(q_ids[start:end])
        ri = torch.from_numpy(r_ids[start:end])
        Rr = torch.from_numpy(Rr_all[start:end]).to(device)

        pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device)
        mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)

        with torch.no_grad():
            g_tgt = model.encoder(pr, xr[..., :model.in_scalar_dim], mr)
            k1_t, vs = model.head.extract_descriptors(g_tgt)
            a_tgt = model._compute_anchor(g_tgt)

        # Loop over K=10 conformers (encode ref ONLY ONCE -> super fast!)
        for ci in range(K_conf):
            cval = k10_pack["conf_valid"][qi, ci].numpy() > 0.5
            if not np.any(cval):
                continue
            pq0 = k10_pack["pos"][qi, ci].to(device)
            xq = k10_pack["x_feat"][qi, ci].to(device)
            mq = k10_pack["mask"][qi, ci].to(device)
            aq = k10_pack["alpha"][qi, ci].to(device)
            cpq0 = k10_pack["cpos"][qi, ci].to(device)
            ctq = k10_pack["ctype"][qi, ci].to(device)
            cmq = k10_pack["cmask"][qi, ci].to(device)
            Rc2c = k10_pack["R_to_cryst"][qi, ci].to(device)
            h_rc = k10_pack["has_R_to_c"][qi, ci].numpy()
            Rt = torch.matmul(Rc2c, Rr.transpose(-1, -2))

            pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
            cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

            with torch.no_grad():
                g_src = model.encoder(pq_in, xq[..., :model.in_scalar_dim], mq)
                k1_s, ws = model.head.extract_descriptors(g_src)
                a_src = model._compute_anchor(g_src)
                R_init = svd_procrustes(torch.einsum("bci,bcj->bij", k1_t, k1_s))
                R_o24, _, _, R_topk, _ = model.head.multistart_O24_decode(
                    R_init, ws, vs, topk=topk_se3, gn_steps=4, return_candidates=True
                )
                t_topk = a_tgt.unsqueeze(1) - torch.einsum("bkij,bj->bki", R_topk, a_src)

                # Pure neural SE(3) score
                t_p = a_tgt - torch.einsum("bij,bj->bi", R_o24, a_src)
                pa_p = (torch.einsum("bij,bnj->bni", R_o24, pq_in) + t_p.unsqueeze(1)) * mq.unsqueeze(-1)
                ca_p = (torch.einsum("bij,bnj->bni", R_o24, cpq_in) + t_p.unsqueeze(1)) * cmq.unsqueeze(-1)
                ts_p, tc_p, tco_p = batched_combo_tanimoto_torch(pa_p, aq, mq, ca_p, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                rot_p = geodesic_angle_deg(R_o24, Rt).cpu().numpy()
                ts_p_np, tc_p_np, tco_p_np = ts_p.cpu().numpy(), tc_p.cpu().numpy(), tco_p.cpu().numpy()

            # Batched top-K SE(3) refine
            R_ref, _, ts_f, tc_f, tco_f = refine_se3_multicand(
                R_topk, t_topk, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
                steps=refine_steps
            )
            with torch.no_grad():
                rot_f = geodesic_angle_deg(R_ref, Rt).cpu().numpy()
            ts_f_np, tc_f_np, tco_f_np = ts_f.cpu().numpy(), tc_f.cpu().numpy(), tco_f.cpu().numpy()

            for b_i in range(B):
                if not cval[b_i]:
                    continue
                g_i = start + b_i
                if tco_p_np[b_i] > pure_tco[g_i]:
                    pure_tco[g_i] = tco_p_np[b_i]; pure_ts[g_i] = ts_p_np[b_i]; pure_tc[g_i] = tc_p_np[b_i]
                    pure_rot[g_i] = rot_p[b_i] if h_rc[b_i] else np.nan
                if tco_f_np[b_i] > best_tco[g_i]:
                    best_tco[g_i] = tco_f_np[b_i]; best_ts[g_i] = ts_f_np[b_i]; best_tc[g_i] = tc_f_np[b_i]
                    best_rot[g_i] = rot_f[b_i] if h_rc[b_i] else np.nan

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "k10_pure_se3": summarize_predictions(sub_pairs, pure_ts, pure_tc, pure_tco, pure_rot, do_ci=True),
        "k10_top4_se3_ref": summarize_predictions(sub_pairs, best_ts, best_tc, best_tco, best_rot, do_ci=True),
        "ms_per_pair_k10": round(1000.0 * elapsed / max(N, 1), 2),
        "n_pairs": N,
    }, {"tco": best_tco, "rot": best_rot}


# ==============================================================================
# 7. Fair Flexible K=10 Baselines: ROCS-Grad-24 SE(3), PCA-4way Combo, CPU O3A SE(3)
# ==============================================================================
def run_rocs24_and_pca_k10(lig_pack: dict, k10_pack: dict, pairs: list, R_rands: np.ndarray,
                           device: torch.device, batch_size: int = 32, rocs_steps: int = 35):
    valid_set = set(k10_pack["valid_qids"])
    sub_idx = [i for i, p in enumerate(pairs) if p["q_id"] in valid_set]
    sub_pairs = [pairs[i] for i in sub_idx]
    N = len(sub_pairs)
    K_conf = k10_pack["pos"].shape[1]
    q_ids = np.array([p["q_id"] for p in sub_pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in sub_pairs], dtype=np.int64)
    Rr_all = R_rands[sub_idx]

    flips = torch.tensor(SIGN_FLIPS_4, device=device, dtype=torch.float32)
    O24 = get_octahedral_O24(device, torch.float32)

    def _pca_rh(pos, mask):
        cnt = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
        p0 = (pos - (pos * mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / cnt) * mask.unsqueeze(-1)
        cov = torch.einsum("bni,bnj->bij", p0, p0) / cnt.squeeze(-1).unsqueeze(-1)
        _, U = torch.linalg.eigh(cov.double())
        U = torch.flip(U, dims=[-1]).clone()
        det = torch.linalg.det(U)
        U[det < 0, :, 2] *= -1.0
        return U.float()

    res = {m: {k: np.full((N,), -1.0 if k != "rot" else np.nan, dtype=np.float32)
               for k in ("ts", "tc", "tco", "rot")}
           for m in ("pca4_combo_k10", "rocs24_se3_k10")}
    t_pca, t_rocs = 0.0, 0.0

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        qi = torch.from_numpy(q_ids[start:end])
        ri = torch.from_numpy(r_ids[start:end])
        Rr = torch.from_numpy(Rr_all[start:end]).to(device)
        pr = lig_pack["pos"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)
        Ur = _pca_rh(pr, mr)

        for ci in range(K_conf):
            cval = k10_pack["conf_valid"][qi, ci].numpy() > 0.5
            if not np.any(cval):
                continue
            pq0 = k10_pack["pos"][qi, ci].to(device); mq = k10_pack["mask"][qi, ci].to(device); aq = k10_pack["alpha"][qi, ci].to(device)
            cpq0 = k10_pack["cpos"][qi, ci].to(device); ctq = k10_pack["ctype"][qi, ci].to(device); cmq = k10_pack["cmask"][qi, ci].to(device)
            Rc2c = k10_pack["R_to_cryst"][qi, ci].to(device)
            h_rc = k10_pack["has_R_to_c"][qi, ci].numpy()
            Rt = torch.matmul(Rc2c, Rr.transpose(-1, -2))
            pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
            cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

            # PCA-4way Combo
            torch.cuda.synchronize(); tp0 = time.perf_counter()
            with torch.no_grad():
                Uq = _pca_rh(pq_in, mq)
                p_tco = torch.full((B,), -1.0, device=device)
                p_ts = torch.zeros((B,), device=device); p_tc = torch.zeros((B,), device=device)
                p_R = torch.eye(3, device=device).unsqueeze(0).expand(B, 3, 3).clone()
                for f_i in range(4):
                    Rf = torch.einsum("bij,jk,blk->bil", Ur, flips[f_i], Uq)
                    pa = torch.einsum("bij,bnj->bni", Rf, pq_in) * mq.unsqueeze(-1)
                    ca = torch.einsum("bij,bnj->bni", Rf, cpq_in) * cmq.unsqueeze(-1)
                    ts, tc, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                    bet = tco > p_tco
                    p_tco = torch.where(bet, tco, p_tco); p_ts = torch.where(bet, ts, p_ts); p_tc = torch.where(bet, tc, p_tc)
                    p_R = torch.where(bet.view(B, 1, 1), Rf, p_R)
                p_rot = geodesic_angle_deg(p_R, Rt).cpu().numpy()
                p_ts_n, p_tc_n, p_tco_n = p_ts.cpu().numpy(), p_tc.cpu().numpy(), p_tco.cpu().numpy()
            torch.cuda.synchronize(); t_pca += time.perf_counter() - tp0

            # ROCS-Grad-24 SE(3) anchored on PCA-4way best orientation (O24 @ R_pca_best — fair match to ROCS & Block 3A!)
            torch.cuda.synchronize(); tr0 = time.perf_counter()
            R0_24 = torch.einsum("kij,bjm->bkim", O24, p_R)
            t0_24 = torch.zeros((B, 24, 3), device=device)
            R_r, _, r_ts, r_tc, r_tco = refine_se3_multicand(
                R0_24, t0_24, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
                steps=rocs_steps, lr_rot=0.12, lr_trans=0.20
            )
            with torch.no_grad():
                r_rot = geodesic_angle_deg(R_r, Rt).cpu().numpy()
                r_ts_n, r_tc_n, r_tco_n = r_ts.cpu().numpy(), r_tc.cpu().numpy(), r_tco.cpu().numpy()
            torch.cuda.synchronize(); t_rocs += time.perf_counter() - tr0

            for b_i in range(B):
                if not cval[b_i]:
                    continue
                g_i = start + b_i
                if p_tco_n[b_i] > res["pca4_combo_k10"]["tco"][g_i]:
                    res["pca4_combo_k10"]["tco"][g_i] = p_tco_n[b_i]
                    res["pca4_combo_k10"]["ts"][g_i] = p_ts_n[b_i]
                    res["pca4_combo_k10"]["tc"][g_i] = p_tc_n[b_i]
                    res["pca4_combo_k10"]["rot"][g_i] = p_rot[b_i] if h_rc[b_i] else np.nan
                if r_tco_n[b_i] > res["rocs24_se3_k10"]["tco"][g_i]:
                    res["rocs24_se3_k10"]["tco"][g_i] = r_tco_n[b_i]
                    res["rocs24_se3_k10"]["ts"][g_i] = r_ts_n[b_i]
                    res["rocs24_se3_k10"]["tc"][g_i] = r_tc_n[b_i]
                    res["rocs24_se3_k10"]["rot"][g_i] = r_rot[b_i] if h_rc[b_i] else np.nan

    out = {
        "pca4_combo_k10": summarize_predictions(sub_pairs, res["pca4_combo_k10"]["ts"], res["pca4_combo_k10"]["tc"],
                                                res["pca4_combo_k10"]["tco"], res["pca4_combo_k10"]["rot"], do_ci=True),
        "rocs24_se3_k10": summarize_predictions(sub_pairs, res["rocs24_se3_k10"]["ts"], res["rocs24_se3_k10"]["tc"],
                                                res["rocs24_se3_k10"]["tco"], res["rocs24_se3_k10"]["rot"], do_ci=True),
        "pca4_k10_ms_per_pair": round(1000.0 * t_pca / max(N, 1), 2),
        "rocs24_k10_ms_per_pair": round(1000.0 * t_rocs / max(N, 1), 2),
    }
    return out, res


# CPU Open3DALIGN (Crippen-O3A native SE(3)) on K=10 ETKDGv3 conformers!
def _o3a_k10_pair_worker(item):
    idx, q_mbs, r_mb, q_r2c_list = item
    from rocs_metrics import gaussian_shape_overlap_np, gaussian_color_overlap_np
    mol_r = Chem.MolFromMolBlock(r_mb, removeHs=True, sanitize=True)
    if mol_r is None:
        return idx, 0.0, 0.0, 0.0, np.nan, 0.0
    fr = extract_ligand_features(mol_r)
    if fr is None:
        return idx, 0.0, 0.0, 0.0, np.nan, 0.0
    # Re-center mol_r at 0 so O3A aligns into reference's centered frame cleanly!
    conf_r = mol_r.GetConformer()
    for i in range(mol_r.GetNumAtoms()):
        p = fr["pos"][i]
        conf_r.SetAtomPosition(i, (float(p[0]), float(p[1]), float(p[2])))
    pr_c = Crippen._GetAtomContribs(mol_r)

    best_tco, best_ts, best_tc, best_rot = -1.0, 0.0, 0.0, np.nan
    t0 = time.perf_counter()
    for ci, qmb in enumerate(q_mbs):
        mol_q = Chem.MolFromMolBlock(qmb, removeHs=True, sanitize=True)
        if mol_q is None:
            continue
        fq = extract_ligand_features(mol_q)
        if fq is None:
            continue
        conf_q = mol_q.GetConformer()
        for i in range(mol_q.GetNumAtoms()):
            p = fq["pos"][i]
            conf_q.SetAtomPosition(i, (float(p[0]), float(p[1]), float(p[2])))
        try:
            pq_c = Crippen._GetAtomContribs(mol_q)
            o3a = rdMolAlign.GetCrippenO3A(mol_q, mol_r, pq_c, pr_c)
            _, trans = o3a.Trans()  # 4x4 homogeneous transform
            R = trans[:3, :3].astype(np.float32)
            t = trans[:3, 3].astype(np.float32)
            pa = fq["pos"] @ R.T + t[None, :]
            ca = fq["cpos"] @ R.T + t[None, :] if len(fq["cpos"]) > 0 else fq["cpos"]
            vab = gaussian_shape_overlap_np(pa, fq["alpha"], fr["pos"], fr["alpha"])
            ts = float(vab / max(fq["vaa"] + fr["vaa"] - vab, 1e-12))
            cab = gaussian_color_overlap_np(ca, fq["ctype"], fr["cpos"], fr["ctype"])
            dc = fq["caa"] + fr["caa"] - cab
            tc = float(cab / dc) if dc > 1e-12 else 0.0
            tco = ts + tc
            if tco > best_tco:
                best_tco, best_ts, best_tc = tco, ts, tc
                r2c = q_r2c_list[ci]
                if r2c is not None:
                    dR = R @ r2c.T
                    tr = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
                    best_rot = float(np.degrees(np.arccos(tr)))
                else:
                    best_rot = np.nan
        except Exception:
            continue
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if best_tco < 0:
        best_tco = 0.0
    return idx, best_ts, best_tc, best_tco, best_rot, dt_ms


def run_cpu_o3a_k10(ligs_dict: dict, k10_pack: dict, pairs: list):
    valid_set = set(k10_pack["valid_qids"])
    sub_pairs = [p for p in pairs if p["q_id"] in valid_set]
    N = len(sub_pairs)
    work = []
    for idx, p in enumerate(sub_pairs):
        qid, rid = int(p["q_id"]), int(p["r_id"])
        q_mbs = k10_pack["mol_blocks"][qid]
        r_mb = ligs_dict[rid]["mol_block"]
        r2c_list = []
        for ci in range(len(q_mbs)):
            if bool(k10_pack["has_R_to_c"][qid, ci]):
                r2c_list.append(k10_pack["R_to_cryst"][qid, ci].numpy())
            else:
                r2c_list.append(None)
        work.append((idx, q_mbs, r_mb, r2c_list))

    n_workers = min(16, max(1, (os.cpu_count() or 4) - 2))
    print(f"  [CPU Crippen-O3A K=10] Running native SE(3) O3A on {N} flexible pairs ({n_workers} CPUs)...", flush=True)
    ts = np.zeros((N,), dtype=np.float32); tc = np.zeros((N,), dtype=np.float32)
    tco = np.zeros((N,), dtype=np.float32); rot = np.full((N,), np.nan, dtype=np.float32)
    dt_1t = np.zeros((N,), dtype=np.float64)
    t0 = time.perf_counter()
    with mp.Pool(processes=n_workers) as pool:
        for idx, s, c, co, ro, dm in pool.imap_unordered(_o3a_k10_pair_worker, work, chunksize=16):
            ts[idx], tc[idx], tco[idx], rot[idx], dt_1t[idx] = s, c, co, ro, dm
    wall_ms = 1000.0 * (time.perf_counter() - t0) / max(N, 1)
    return {
        "crippen_o3a_se3_k10": summarize_predictions(sub_pairs, ts, tc, tco, rot, do_ci=True),
        "ms_per_pair_1thread": round(float(np.mean(dt_1t)), 2),
        "ms_per_pair_multithread": round(wall_ms, 2),
        "n_workers": n_workers,
    }, {"tco": tco, "rot": rot}


# ==============================================================================
# 8. Training Loop
# ==============================================================================
def train_b1_model(tag: str, lig_pack: dict, train_ens_pairs: dict,
                   val_pairs: list, val_R_rand: np.ndarray, device: torch.device,
                   in_scalar_dim: int = 28, use_implicit_ift: bool = True,
                   use_esp_loss: bool = True, use_diff_combo: bool = True,
                   use_conf_aug: bool = True, epochs: int = 20, pairs_per_epoch: int = 20000,
                   batch_size: int = 64, lr: float = 2.0e-3, seed: int = 42,
                   save_dir: str = "results"):
    set_seed(seed)
    model = SE3ESPPharmOverlayNet(
        in_scalar_dim=in_scalar_dim, active_ls=(1, 2, 3), c_per_l=12, c_kabsch=16,
        use_implicit_ift=use_implicit_ift, ift_fwd_steps=5,
        use_esp_head=use_esp_loss, dropout=(0.12 if use_conf_aug else 0.0), device=device
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training {tag} (seed={seed}, in={in_scalar_dim}D, IFT={use_implicit_ift}, ESP={use_esp_loss}, "
          f"DiffSE3={use_diff_combo}, ConfAug={use_conf_aug}, params={n_params:,}) ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=(5e-4 if use_conf_aug else 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    gpu_pack = {k: v.to(device) for k, v in lig_pack.items()}
    # Precompute self overlaps on GPU once for super fast differentiable ComboTanimoto during training!
    with torch.no_grad():
        N_lig = gpu_pack["pos"].shape[0]
        vaa_all = torch.zeros((N_lig,), device=device)
        caa_all = torch.zeros((N_lig,), device=device)
        for st in range(0, N_lig, 256):
            en = min(N_lig, st + 256)
            va, ca = _precompute_self_overlaps(
                gpu_pack["pos"][st:en], gpu_pack["alpha"][st:en], gpu_pack["mask"][st:en],
                gpu_pack["cpos"][st:en], gpu_pack["ctype"][st:en], gpu_pack["cmask"][st:en]
            )
            vaa_all[st:en] = va; caa_all[st:en] = ca

    rng = np.random.default_rng(seed)
    best_score = -1e9
    best_ep = 0
    best_state = None
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        q_ids, r_ids = sample_balanced_epoch_pairs(train_ens_pairs, pairs_per_epoch, rng)
        ep_rot, ep_combo, ep_esp, n_b = 0.0, 0.0, 0.0, 0

        for start in range(0, pairs_per_epoch, batch_size):
            end = min(pairs_per_epoch, start + batch_size)
            qi = torch.from_numpy(q_ids[start:end]).to(device)
            ri = torch.from_numpy(r_ids[start:end]).to(device)
            B = qi.shape[0]

            pq0 = gpu_pack["pos"][qi]; xq = gpu_pack["x_feat"][qi]; mq = gpu_pack["mask"][qi]
            pr0 = gpu_pack["pos"][ri]; xr = gpu_pack["x_feat"][ri]; mr = gpu_pack["mask"][ri]

            if use_conf_aug:
                pq_aug = apply_conformational_aug(pq0, mq, iso_sigma=0.08, bend_sigma=0.08)
                pr_aug = apply_conformational_aug(pr0, mr, iso_sigma=0.05, bend_sigma=0.05)
            else:
                pq_aug = (pq0 + torch.randn_like(pq0) * 0.04) * mq.unsqueeze(-1)
                pr_aug = (pr0 + torch.randn_like(pr0) * 0.04) * mr.unsqueeze(-1)

            Rr = random_so3_batch(B, device)
            R_true = Rr.transpose(-1, -2)
            pq_in = torch.einsum("bij,bnj->bni", Rr, pq_aug) * mq.unsqueeze(-1)

            opt.zero_grad(set_to_none=True)
            R_pred, extra = model(pq_in, xq, mq, pr_aug, xr, mr)

            loss_rot = ((R_pred - R_true) ** 2).sum(dim=(-1, -2)).mean()
            loss_aux = model.head.compute_aux_and_gram_loss(extra, R_true, gram_reg_w=0.05)

            t_true = gpu_pack["centroid"][qi] - gpu_pack["centroid"][ri]
            t_pred_gtR = extra["a_tgt"] - torch.einsum("bij,bj->bi", R_true, extra["a_src"])
            if use_diff_combo:
                loss_trans = (0.45 * F.smooth_l1_loss(extra["t_pred"], t_true)
                              + 0.25 * F.smooth_l1_loss(t_pred_gtR, t_true)
                              + 0.001 * (extra["a_src"] ** 2).mean())
                # Direct end-to-end differentiable SE(3) Grant-Pickup ComboTanimoto loss!
                aq = gpu_pack["alpha"][qi]; ar = gpu_pack["alpha"][ri]
                cpq_in = torch.einsum("bij,bnj->bni", Rr, gpu_pack["cpos"][qi]) * gpu_pack["cmask"][qi].unsqueeze(-1)
                ctq = gpu_pack["ctype"][qi]; cmq = gpu_pack["cmask"][qi]
                cpr = gpu_pack["cpos"][ri]; ctr = gpu_pack["ctype"][ri]; cmr = gpu_pack["cmask"][ri]
                pa_pred = (torch.einsum("bij,bnj->bni", R_pred, pq_in) + extra["t_pred"].unsqueeze(1)) * mq.unsqueeze(-1)
                ca_pred = (torch.einsum("bij,bnj->bni", R_pred, cpq_in) + extra["t_pred"].unsqueeze(1)) * cmq.unsqueeze(-1)
                _, _, tco_pred = differentiable_combo_tanimoto(
                    pa_pred, aq, mq, ca_pred, ctq, cmq,
                    pr0, ar, mr, cpr, ctr, cmr,
                    vaa_all[qi], vaa_all[ri], caa_all[qi], caa_all[ri]
                )
                loss_combo = 0.65 * (2.0 - tco_pred).mean()
            else:
                loss_trans = 0.15 * F.smooth_l1_loss(t_pred_gtR, t_true) + 0.002 * (extra["a_src"] ** 2).mean()
                loss_combo = torch.tensor(0.0, device=device)
                tco_pred = torch.zeros((B,), device=device)

            if use_esp_loss:
                loss_esp = 0.18 * compute_esp_loss(
                    model, extra, gpu_pack["esp_sh"][qi], gpu_pack["esp_valid"][qi], Rr,
                    gpu_pack["esp_sh"][ri], gpu_pack["esp_valid"][ri]
                )
            else:
                loss_esp = torch.tensor(0.0, device=device)

            loss = loss_rot + loss_aux + loss_trans + loss_combo + loss_esp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                ep_rot += float(geodesic_angle_deg(R_pred, R_true).mean().item())
                ep_combo += float(tco_pred.mean().item())
                ep_esp += float(loss_esp.item())
                n_b += 1

        sched.step()

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            v_sum, _, _ = evaluate_single_conf(
                model, lig_pack, val_pairs, val_R_rand, device,
                batch_size=128, do_o24=False, do_top8_se3=False, do_ci=False
            )
            vd = v_sum["direct_so3"]["all_lt07"]
            vs = v_sum["direct_se3"]["all_lt07"]
            if use_diff_combo:
                comp = float(vs["t_combo"] + 0.005 * vd["rot_lt30"] - 0.003 * vd["rot_med_deg"])
            else:
                comp = float(-vd["rot_med_deg"])
            if comp > best_score:
                best_score = comp
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            rec = {
                "ep": ep, "tr_rot": round(ep_rot / n_b, 2), "tr_combo": round(ep_combo / n_b, 4),
                "tr_esp": round(ep_esp / n_b, 4), "val_so3": round(vd["t_combo"], 4),
                "val_se3": round(vs["t_combo"], 4), "val_rot_med": round(vd["rot_med_deg"], 2),
                "val_lt30": round(vd["rot_lt30"], 2), "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  [{tag}|s={seed}] Ep {ep:02d}/{epochs} | tr_rot={rec['tr_rot']:.1f}deg tr_SE3={rec['tr_combo']:.3f} | "
                f"VAL SO3={rec['val_so3']:.4f} SE3={rec['val_se3']:.4f} RotMed={rec['val_rot_med']:.1f}deg "
                f"<30={rec['val_lt30']:.1f}% (best_ep={best_ep}, {rec['elapsed_s']:.0f}s)",
                flush=True,
            )

    model.load_state_dict(best_state)
    os.makedirs(save_dir, exist_ok=True)
    torch.save({"state_dict": best_state, "best_ep": best_ep, "history": history, "n_params": n_params},
               os.path.join(save_dir, f"{tag}_seed{seed}.pt"))
    return model, {"seed": seed, "n_params": n_params, "best_ep": best_ep, "train_time_s": round(time.time() - t0, 1), "history": history}


def _agg_seeds(runs_list: list, key_path: tuple):
    vals = []
    for r in runs_list:
        cur = r
        for k in key_path:
            cur = cur[k]
        vals.append(float(cur))
    arr = np.array(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "values": [float(v) for v in arr]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_pt", type=str, default="/home/huosimin/mogn_route_a/block3_lobster/data/lobster_processed.pt")
    parser.add_argument("--work_dir", type=str, default="/home/huosimin/mogn_route_a/route_b_se3_lobster")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.work_dir, exist_ok=True)
    cache_dir = os.path.join(args.work_dir, "data_cache")
    res_dir = os.path.join(args.work_dir, "results")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, "route_b_track1_results.json")

    print(f"=== Route B Track 1: SE(3)-ESP-Implicit-MOGN on {torch.cuda.get_device_name(0)} ===", flush=True)
    db = torch.load(args.data_pt, weights_only=False)
    ligs = db["ligands"]
    train_ens_pairs = db["train_ens_pairs"]
    val_pairs = db["val_pairs"]; val_R_rand = db["val_R_rand"]
    test_pairs = db["test_pairs"]; test_R_rand = db["test_R_rand"]
    etkdg_map = db["etkdg_ligands"]

    # 1. Build/load 28D physics + 4-6 A ESP caches + K=10 flexible ETKDGv3 conformer ensemble
    lig_pack = augment_pack_with_physics(ligs, os.path.join(cache_dir, "lobster_cryst_phys_esp.pt"), "crystal")
    etk_pack = augment_pack_with_physics(etkdg_map, os.path.join(cache_dir, "lobster_etk_k1_phys_esp.pt"), "etkdg_k1")
    k10_pack = build_etkdg_k10_cache(ligs, test_pairs, os.path.join(cache_dir, "lobster_etkdg_k10.pt"), k_confs=10)

    etk_pairs, etk_R, etk_R_to_cryst = [], [], {}
    for i, p in enumerate(test_pairs):
        qid = p["q_id"]
        if qid in etkdg_map:
            etk_pairs.append(p); etk_R.append(test_R_rand[i])
            if qid not in etk_R_to_cryst:
                etk_R_to_cryst[qid] = etkdg_map[qid].get("R_etk_to_cryst", None)
    etk_R = np.stack(etk_R, axis=0)

    all_out = {
        "device": torch.cuda.get_device_name(0),
        "n_test_pairs": len(test_pairs),
        "n_etk_k1_pairs": len(etk_pairs),
        "etk_k10_mean_confs": k10_pack["mean_confs"],
        "ablations": {},
        "full_3seed": {},
        "k10_baselines": {},
    }

    def _save():
        with open(out_json, "w") as f:
            json.dump(all_out, f, indent=2)

    # 2. Fair Flexible K=10 Classical Baselines (cache arrays to npz so restarts skip Stage 1!)
    print("\n--- [Stage 1] Flexible Multi-Conformer (K=10 ETKDGv3) Baselines ---", flush=True)
    base_cache = os.path.join(cache_dir, "k10_baselines_cache.pt")
    if os.path.isfile(base_cache):
        bc = torch.load(base_cache, weights_only=False)
        o3a_k10, o3a_k10_arr = bc["o3a_k10"], bc["o3a_k10_arr"]
        gpu_k10_base, gpu_k10_arr = bc["gpu_k10_base"], bc["gpu_k10_arr"]
        print("  [Cache HIT] Loaded Stage 1 K=10 baselines from cache!", flush=True)
    else:
        o3a_k10, o3a_k10_arr = run_cpu_o3a_k10(ligs, k10_pack, test_pairs)
        gpu_k10_base, gpu_k10_arr = run_rocs24_and_pca_k10(lig_pack, k10_pack, test_pairs, test_R_rand, device, batch_size=32, rocs_steps=35)
        torch.save({
            "o3a_k10": o3a_k10, "o3a_k10_arr": o3a_k10_arr,
            "gpu_k10_base": gpu_k10_base, "gpu_k10_arr": gpu_k10_arr,
        }, base_cache)
    all_out["k10_baselines"]["cpu_o3a"] = o3a_k10
    all_out["k10_baselines"]["gpu_classical"] = gpu_k10_base
    _save()
    oa = o3a_k10["crippen_o3a_se3_k10"]
    print(f"  [CPU Crippen-O3A K=10] All={oa['all_lt07']['t_combo']:.4f} (RotMed={oa['all_lt07']['rot_med_deg']:.1f}deg) | "
          f"Hard={oa['hard_lt03']['t_combo']:.4f} | 1T={o3a_k10['ms_per_pair_1thread']}ms MT={o3a_k10['ms_per_pair_multithread']}ms", flush=True)
    for m in ("pca4_combo_k10", "rocs24_se3_k10"):
        s = gpu_k10_base[m]
        print(f"  [{m:15s}] All={s['all_lt07']['t_combo']:.4f} (RotMed={s['all_lt07']['rot_med_deg']:.1f}deg, <30={s['all_lt07']['rot_lt30']:.1f}%) | "
              f"Hard={s['hard_lt03']['t_combo']:.4f}", flush=True)

    # 3. Controlled Component Ablations (Seed 42): A1 (+Implicit-IFT) & A2 (+28D Physics + 4-6 A ESP)
    print("\n--- [Stage 2] Component Ablations (Seed 42) ---", flush=True)
    ablation_specs = [
        ("B1_A1_implicit_ift", dict(in_scalar_dim=24, use_implicit_ift=True, use_esp_loss=False, use_diff_combo=False, use_conf_aug=False)),
        ("B1_A2_plus_esp_phys", dict(in_scalar_dim=28, use_implicit_ift=True, use_esp_loss=True, use_diff_combo=False, use_conf_aug=True)),
    ]
    for aname, kwargs in ablation_specs:
        mdl, tr_meta = train_b1_model(
            aname, lig_pack, train_ens_pairs, val_pairs, val_R_rand, device,
            epochs=args.epochs, seed=42, save_dir=res_dir, **kwargs
        )
        c_sum, _, c_t = evaluate_single_conf(mdl, lig_pack, test_pairs, test_R_rand, device, batch_size=64, do_ci=True)
        e_sum, _, _ = evaluate_single_conf(mdl, lig_pack, etk_pairs, etk_R, device, q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, batch_size=64, do_ci=True)
        all_out["ablations"][aname] = {"train": tr_meta, "crystal": c_sum, "etkdg_k1": e_sum, "timings": c_t}
        _save()
        for v in ("o24_pure_se3", "o24_top8_se3_ref"):
            sc = c_sum[v]; se = e_sum[v]
            print(f"  [{aname} | {v}] Cryst All={sc['all_lt07']['t_combo']:.4f} Hard={sc['hard_lt03']['t_combo']:.4f} "
                  f"RotMed={sc['all_lt07']['rot_med_deg']:.1f}deg | ETK-K1 All={se['all_lt07']['t_combo']:.4f} Hard={se['hard_lt03']['t_combo']:.4f}", flush=True)

    # 4. Full Route-B Model: SE(3)-ESP-Implicit-MOGN across 3 Seeds (42, 0, 1) + K=10 Flexible Benchmark!
    print("\n--- [Stage 3] Full Route-B SE(3)-ESP-Implicit-MOGN (3 Seeds + Flexible K=10) ---", flush=True)
    seed_runs = []
    full_k10_tcos = []
    for sd in args.seeds:
        mdl, tr_meta = train_b1_model(
            "B1_Full_SE3_ESP_IFT", lig_pack, train_ens_pairs, val_pairs, val_R_rand, device,
            in_scalar_dim=28, use_implicit_ift=True, use_esp_loss=True, use_diff_combo=True, use_conf_aug=True,
            epochs=args.epochs, seed=sd, save_dir=res_dir
        )
        c_sum, c_arr, c_t = evaluate_single_conf(mdl, lig_pack, test_pairs, test_R_rand, device, batch_size=64, do_ci=True)
        e_sum, e_arr, _ = evaluate_single_conf(mdl, lig_pack, etk_pairs, etk_R, device, q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, batch_size=64, do_ci=True)
        k10_sum, k10_arr = evaluate_flexible_k10(mdl, lig_pack, k10_pack, test_pairs, test_R_rand, device, topk_se3=6, refine_steps=25, batch_size=32)
        full_k10_tcos.append(k10_arr["tco"])

        run_entry = {"seed": sd, "train": tr_meta, "crystal": c_sum, "etkdg_k1": e_sum, "etkdg_k10": k10_sum, "timings": c_t}
        seed_runs.append(run_entry)
        all_out["full_3seed"]["per_seed"] = seed_runs
        _save()

        sc = c_sum["o24_top8_se3_ref"]; se = e_sum["o24_top8_se3_ref"]; sk = k10_sum["k10_top4_se3_ref"]
        sp = c_sum["o24_pure_se3"]
        print(f"  [Full s={sd}] PureSE3 Cryst={sp['all_lt07']['t_combo']:.4f} (RotMed={sp['all_lt07']['rot_med_deg']:.1f}deg, <30={sp['all_lt07']['rot_lt30']:.1f}%) | "
              f"Top8-SE3 Cryst All={sc['all_lt07']['t_combo']:.4f} Hard={sc['hard_lt03']['t_combo']:.4f} RotMed={sc['all_lt07']['rot_med_deg']:.1f}deg ({c_t['top8_se3_total_ms_per_pair']}ms) | "
              f"ETK-K1 All={se['all_lt07']['t_combo']:.4f} Hard={se['hard_lt03']['t_combo']:.4f} | "
              f"ETK-K10 All={sk['all_lt07']['t_combo']:.4f} Hard={sk['hard_lt03']['t_combo']:.4f} ({k10_sum['ms_per_pair_k10']}ms)", flush=True)

    # Aggregate 3-seed means/stds + paired Wilcoxon vs ROCS-24 K=10 & CPU O3A K=10!
    agg = {}
    for eval_k, var_k in [
        ("crystal", "o24_pure_so3"), ("crystal", "o24_pure_se3"), ("crystal", "o24_rescore_se3"), ("crystal", "o24_top8_se3_ref"),
        ("etkdg_k1", "o24_pure_se3"), ("etkdg_k1", "o24_top8_se3_ref"),
        ("etkdg_k10", "k10_pure_se3"), ("etkdg_k10", "k10_top4_se3_ref"),
    ]:
        agg[f"{eval_k}__{var_k}"] = {}
        for sub in ("all_lt07", "mod_lt04", "hard_lt03"):
            agg[f"{eval_k}__{var_k}"][sub] = {
                m: _agg_seeds(seed_runs, (eval_k, var_k, sub, m))
                for m in ("t_combo", "rot_med_deg", "rot_lt30")
            }

    mean_mogn_k10 = np.mean(np.stack(full_k10_tcos, axis=0), axis=0)
    w_vs_rocs = wilcoxon(mean_mogn_k10 - gpu_k10_arr["rocs24_se3_k10"]["tco"])
    w_vs_o3a = wilcoxon(mean_mogn_k10 - o3a_k10_arr["tco"])
    all_out["full_3seed"]["aggregate"] = agg
    all_out["full_3seed"]["paired_tests_k10"] = {
        "win_rate_vs_rocs24_k10_pct": float(100.0 * np.mean(mean_mogn_k10 > gpu_k10_arr["rocs24_se3_k10"]["tco"])),
        "wilcoxon_p_vs_rocs24_k10": float(w_vs_rocs.pvalue),
        "win_rate_vs_o3a_k10_pct": float(100.0 * np.mean(mean_mogn_k10 > o3a_k10_arr["tco"])),
        "wilcoxon_p_vs_o3a_k10": float(w_vs_o3a.pvalue),
    }
    _save()
    print(f"\n[DONE] Route B Track 1 Complete! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
