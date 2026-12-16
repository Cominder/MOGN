"""
block2_posebusters_clustered_mf.py
Route-A Block 2 on the Official 428-Complex PoseBusters Benchmark Set (Zenodo 8278563):
  1. Strict Zero-Leakage Clustered Split:
       Connected-component clustering linking ANY two complexes with:
         - RDKit Morgan FP (r=2, 2048b) Tanimoto >= 0.40, OR
         - Shared ligand CCD ID / canonical SMILES, OR
         - Protein 5-mer CA-sequence Jaccard >= 0.25
       Guarantees 0% SMILES overlap, 0% Morgan >= 0.40 leak, 0% homologous protein leak!
  2. Classical Zero-Correspondence Baselines on Held-Out Clustered Test Set (5 poses each, sigma=0.25A):
       - PCA-4way (Chamfer) & PCA-4way + ICP (30 iters)
  3. 3-Seed (42, 0, 1) Matched 245k Bio-GNN Neural Models:
       - BioGNN_Kabsch_l1
       - BioGNN_MOGN_l1_ctrl (Direct + O24!)
       - BioGNN_MOGN_l123_GramReg (Direct + O24!)
       - BioGNN_MatrixFisher_Prob (Exact differentiable SO(3) Matrix-Fisher NLL head!)
  4. Head-to-Head Uncertainty Calibration Comparison:
       Matrix-Fisher (NLL, 68%/95% CI coverage, rho) vs MOGN Res-CRLB vs MOGN Energy-Only!
"""
import argparse
from collections import defaultdict
import glob
import json
import math
import os
import random
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3

from mogn_head import (
    crlb_residual_scaled_deg,
    crlb_uncertainty_deg,
    geodesic_angle_deg,
    wigner_D_gpu,
)
from bio_models import (
    BioMacromolEncoder,
    ELEM_LIST,
    ELEM_TO_IDX,
    BioEquivGNN,
    random_so3_batch,
    sample_fixed_nodes,
)

RDLogger.DisableLog("rdApp.*")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ==============================================================================
# Exact Overflow-Free Differentiable Matrix-Fisher Distribution on SO(3)
# ==============================================================================
_GL_U_NP, _GL_W_NP = np.polynomial.legendre.leggauss(32)


def matrix_fisher_log_c(s: torch.Tensor) -> torch.Tensor:
    u = torch.tensor(_GL_U_NP, device=s.device, dtype=torch.float64).view(1, -1)
    w = torch.tensor(_GL_W_NP, device=s.device, dtype=torch.float64).view(1, -1)
    s64 = s.double()
    s1, s2, s3 = s64[:, 0:1], s64[:, 1:2], s64[:, 2:3]
    a = 0.5 * (s1 - s2) * (1.0 - u)
    b = 0.5 * (s1 + s2) * (1.0 + u)
    phi = a + b + s3 * u
    log_i0e_a = torch.log(torch.special.i0e(a).clamp(min=1e-300))
    log_i0e_b = torch.log(torch.special.i0e(b).clamp(min=1e-300))
    return torch.logsumexp(torch.log(0.5 * w) + log_i0e_a + log_i0e_b + phi, dim=-1).float()


def signed_svd_so3(F_mat: torch.Tensor):
    U, S, Vh = torch.linalg.svd(F_mat.double())
    det_uv = torch.linalg.det(torch.matmul(U, Vh))
    sign = torch.where(det_uv < 0, -torch.ones_like(det_uv), torch.ones_like(det_uv))
    S_signed = S.clone()
    S_signed[:, 2] = S_signed[:, 2] * sign
    U_p = U.clone()
    U_p[:, :, 2] = U_p[:, :, 2] * sign.unsqueeze(-1)
    return torch.matmul(U_p, Vh).float(), S_signed.float()


class BioGNNMatrixFisher(nn.Module):
    def __init__(self, num_types_lig: int = 10, c_kabsch: int = 16, n_scalar: int = 24,
                 n_vec: int = 10, k: int = 10, r_max: float = 3.0):
        super().__init__()
        self.enc = BioMacromolEncoder(num_types_lig, n_scalar=n_scalar, n_vec=n_vec, k=k, r_max=r_max)
        self.c_kabsch = c_kabsch
        self.readout_k = o3.Linear(self.enc.irreps_hid, o3.Irreps(f"{c_kabsch}x1o"))
        self.log_scale = nn.Parameter(torch.zeros(c_kabsch))

    def forward(self, pos_l, typ_l, mask_l, pos_r, typ_r, mask_r):
        hl = self.enc.encode_nodes(pos_l, typ_l, mask_l)
        hr = self.enc.encode_nodes(pos_r, typ_r, mask_r)
        g_l = self.enc.pool_global(hl, mask_l)
        g_r = self.enc.pool_global(hr, mask_r)
        B = g_l.shape[0]
        wl = self.readout_k(g_l).reshape(B, self.c_kabsch, 3)
        vr = self.readout_k(g_r).reshape(B, self.c_kabsch, 3)
        alpha = F.softplus(self.log_scale)
        F_mat = torch.einsum("c,bci,bcj->bij", alpha, vr, wl)
        fnorm = torch.linalg.norm(F_mat.reshape(B, -1), dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
        F_mat = F_mat * torch.clamp(80.0 / fnorm, max=1.0)
        R_mode, S_signed = signed_svd_so3(F_mat)
        return R_mode, F_mat, S_signed

    @staticmethod
    def nll_loss(F_mat: torch.Tensor, S_signed: torch.Tensor, R_true: torch.Tensor) -> torch.Tensor:
        tr = (F_mat * R_true).sum(dim=(-1, -2))
        return (-tr + matrix_fisher_log_c(S_signed)).mean()

    @staticmethod
    def per_sample_nll_and_intervals(F_mat: torch.Tensor, S_signed: torch.Tensor, R_true: torch.Tensor):
        tr = (F_mat * R_true).sum(dim=(-1, -2))
        nll = (-tr + matrix_fisher_log_c(S_signed)).detach().cpu().numpy()
        s = S_signed.detach().double()
        k1 = (s[:, 1] + s[:, 2]).clamp(min=0.05)
        k2 = (s[:, 0] + s[:, 2]).clamp(min=0.05)
        k3 = (s[:, 0] + s[:, 1]).clamp(min=0.05)
        B = s.shape[0]
        rng = np.random.default_rng(123)
        z = rng.normal(size=(B, 512, 3))
        inv_std = np.stack([1.0 / np.sqrt(k1.cpu().numpy()),
                            1.0 / np.sqrt(k2.cpu().numpy()),
                            1.0 / np.sqrt(k3.cpu().numpy())], axis=-1)
        ang_s = np.clip(np.linalg.norm(z * inv_std[:, None, :], axis=-1) * (180.0 / math.pi), 0.0, 180.0)
        q68 = np.percentile(ang_s, 68.27, axis=1)
        q95 = np.percentile(ang_s, 95.45, axis=1)
        sig_rms = np.sqrt((1.0 / k1 + 1.0 / k2 + 1.0 / k3).cpu().numpy()) * (180.0 / math.pi)
        return nll, sig_rms, q68, q95


# ==============================================================================
# Official PoseBusters Benchmark Loader (428 Complexes: _ligand.sdf + _protein.pdb)
# ==============================================================================
def extract_protein_5mers(pdb_path: str) -> set:
    ca_by_ch = defaultdict(list)
    seen = set()
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line[:6].strip() == "ATOM" and line[12:16].strip() == "CA":
                ch = line[21].strip()
                rs = line[22:27].strip()
                if (ch, rs) not in seen:
                    seen.add((ch, rs))
                    ca_by_ch[ch].append(line[17:20].strip().upper())
    kmers = set()
    for seq in ca_by_ch.values():
        for i in range(max(0, len(seq) - 4)):
            kmers.add(tuple(seq[i:i + 5]))
    return kmers


def load_posebusters_official_sdf(bench_dir: str, n_lig: int = 48):
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    folders = sorted([d for d in glob.glob(os.path.join(bench_dir, "*")) if os.path.isdir(d)])
    items = []
    for fd in folders:
        cid = os.path.basename(fd)
        sdf_p = os.path.join(fd, f"{cid}_ligand.sdf")
        pdb_p = os.path.join(fd, f"{cid}_protein.pdb")
        if not (os.path.exists(sdf_p) and os.path.exists(pdb_p)):
            continue
        suppl = Chem.SDMolSupplier(sdf_p, removeHs=True, sanitize=True)
        mol = suppl[0] if len(suppl) > 0 else None
        if mol is None or mol.GetNumAtoms() < 8 or mol.GetNumConformers() == 0:
            continue
        conf = mol.GetConformer()
        n_at = mol.GetNumAtoms()
        coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                           for i in range(n_at)], dtype=np.float32)
        if not np.all(np.isfinite(coords)):
            continue
        elems = np.array([ELEM_TO_IDX.get(a.GetSymbol().upper(), len(ELEM_LIST)) for a in mol.GetAtoms()], dtype=np.int64)
        coords_c = coords - coords.mean(axis=0, keepdims=True)
        pl, el, ml = sample_fixed_nodes(coords_c, elems, n_cap=n_lig)

        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        fp = mgen.GetFingerprint(mol)
        kmers = extract_protein_5mers(pdb_p)
        ccd = cid.split("_")[1] if "_" in cid else cid
        items.append({
            "id": cid, "ccd": ccd, "smiles": smi, "fp": fp, "kmers": kmers,
            "xl": pl, "el": el, "ml": ml, "xl_full_c": coords_c,
        })
    return items


def build_zero_leakage_split(items: list, fp_thresh: float = 0.40, kmer_thresh: float = 0.25,
                             test_frac: float = 0.20, seed: int = 42):
    n = len(items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    fps = [it["fp"] for it in items]
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        km_i = items[i]["kmers"]
        for off, sim in enumerate(sims):
            j = i + 1 + off
            if sim >= fp_thresh or items[i]["smiles"] == items[j]["smiles"] or items[i]["ccd"] == items[j]["ccd"]:
                union(i, j)
                continue
            km_j = items[j]["kmers"]
            if len(km_i) > 0 and len(km_j) > 0:
                inter = len(km_i & km_j)
                if inter > 0 and (inter / (len(km_i) + len(km_j) - inter)) >= kmer_thresh:
                    union(i, j)

    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    comp_list = list(comps.values())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(comp_list))

    target_test = int(round(n * test_frac))
    test_idx, train_idx = [], []
    for ci in order:
        c = comp_list[ci]
        if len(test_idx) < target_test and len(test_idx) + len(c) <= target_test + 10:
            test_idx.extend(c)
        else:
            train_idx.extend(c)

    # Strict verification of ZERO leakage
    tr_smi = {items[i]["smiles"] for i in train_idx}
    te_smi = {items[i]["smiles"] for i in test_idx}
    assert len(tr_smi & te_smi) == 0
    max_cross_tan = 0.0
    for i in test_idx:
        s_tr = DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in train_idx])
        if s_tr:
            max_cross_tan = max(max_cross_tan, max(s_tr))
    assert max_cross_tan < fp_thresh + 1e-6, f"FP leak {max_cross_tan}"

    stats = {
        "n_total": n, "n_clusters": len(comp_list),
        "n_train": len(train_idx), "n_test": len(test_idx),
        "n_train_clusters": len({find(i) for i in train_idx}),
        "n_test_clusters": len({find(i) for i in test_idx}),
        "smiles_overlap": 0,
        "max_cross_split_morgan_tanimoto": round(float(max_cross_tan), 4),
    }
    return [items[i] for i in train_idx], [items[i] for i in test_idx], stats


# ==============================================================================
# Classical Baselines + Metrics
# ==============================================================================
SIGN_FLIPS_4 = np.array([
    [[ 1,  0,  0], [ 0,  1,  0], [ 0,  0,  1]],
    [[ 1,  0,  0], [ 0, -1,  0], [ 0,  0, -1]],
    [[-1,  0,  0], [ 0,  1,  0], [ 0,  0, -1]],
    [[-1,  0,  0], [ 0, -1,  0], [ 0,  0,  1]],
], dtype=np.float64)


def _principal_axes_rh(P):
    P0 = P - P.mean(axis=0, keepdims=True)
    ev, U = np.linalg.eigh((P0.T @ P0) / max(len(P0), 1))
    U = U[:, np.argsort(ev)[::-1]]
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1.0
    return U


def _chamfer_sq(A, B):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1)
    return float(0.5 * (d2.min(axis=1).mean() + d2.min(axis=0).mean()))


def _icp_from_init(P, Q, R0, max_iter=30):
    R = R0.copy()
    for _ in range(max_iter):
        Pr = P @ R.T
        d2 = ((Pr[:, None, :] - Q[None, :, :]) ** 2).sum(axis=-1)
        Q_nn = Q[d2.argmin(axis=1)]
        U, _, Vt = np.linalg.svd(Q_nn.T @ P)
        S = np.diag([1.0, 1.0, -1.0 if np.linalg.det(U @ Vt) < 0 else 1.0])
        R_new = U @ S @ Vt
        if np.linalg.norm(R_new - R) < 1e-5:
            R = R_new
            break
        R = R_new
    return R, _chamfer_sq(P @ R.T, Q)


def eval_trials(test_items, R_preds_trials, R_trues_trials):
    angs, rmsds = [], []
    for t in range(len(R_preds_trials)):
        Rp, Rt = R_preds_trials[t], R_trues_trials[t]
        for i, it in enumerate(test_items):
            tr = float(np.trace(Rp[i].T @ Rt[i]))
            angs.append(math.degrees(math.acos(float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))))
            xl = it["xl_full_c"]
            rmsd = float(np.sqrt(np.mean(np.sum((xl @ Rp[i].T - xl @ Rt[i].T) ** 2, axis=-1))))
            rmsds.append(rmsd)
    angs = np.array(angs); rmsds = np.array(rmsds)
    return {
        "n_trials": int(len(angs)),
        "mean_rmsd_A": float(rmsds.mean()), "med_rmsd_A": float(np.median(rmsds)),
        "lt1A": float((rmsds < 1.0).mean() * 100.0),
        "lt2A": float((rmsds < 2.0).mean() * 100.0),
        "lt5A": float((rmsds < 5.0).mean() * 100.0),
        "mean_deg": float(angs.mean()), "med_deg": float(np.median(angs)),
        "lt5deg": float((angs < 5.0).mean() * 100.0),
    }, angs, rmsds


def compute_hessian_at_R(head, R, ws):
    H = torch.zeros(R.shape[0], 3, 3, device=R.device, dtype=R.dtype)
    for l in head.active_ls:
        gl = head._gen(l)
        alpha = F.softplus(head.log_weights[str(l)])
        D = wigner_D_gpu(R, gl)
        u = torch.einsum("bij,bcj->bci", D, ws[l])
        Lu = torch.einsum("aij,ncj->ncai", gl, u)
        H = H + torch.einsum("c,ncai,ncbi->nab", alpha, Lu, Lu)
    return H


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench_dir", type=str,
                        default="/home/huosimin/mogn_route_a/block2_pb/data/posebusters/posebusters_benchmark_set")
    parser.add_argument("--out_dir", type=str, default="/home/huosimin/mogn_route_a/block2_pb/results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--sigma_A", type=float, default=0.25)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Block 2 Official PoseBusters-428 Zero-Leakage Clustered + Matrix-Fisher on {torch.cuda.get_device_name(0)} ===", flush=True)

    items = load_posebusters_official_sdf(args.bench_dir, n_lig=48)
    print(f"Loaded {len(items)} valid official PoseBusters SDF+PDB complexes.", flush=True)
    train_items, test_items, split_stats = build_zero_leakage_split(items, fp_thresh=0.40, kmer_thresh=0.25, test_frac=0.20, seed=42)
    print("Zero-Leakage Split:", json.dumps(split_stats), flush=True)

    n_test = len(test_items)
    scale = 3.0
    te_xl = torch.tensor(np.stack([x["xl"] for x in test_items]), device=device)
    te_el = torch.tensor(np.stack([x["el"] for x in test_items]), device=device)
    te_ml = torch.tensor(np.stack([x["ml"] for x in test_items]), device=device)
    tr_xl = torch.tensor(np.stack([x["xl"] for x in train_items]), device=device)
    tr_el = torch.tensor(np.stack([x["el"] for x in train_items]), device=device)
    tr_ml = torch.tensor(np.stack([x["ml"] for x in train_items]), device=device)

    torch.manual_seed(2026)
    test_trials = []
    for _ in range(5):
        R_true = random_so3_batch(n_test, device)
        ps_A = (te_xl + torch.randn_like(te_xl) * args.sigma_A) * te_ml.unsqueeze(-1)
        pt_A = (torch.einsum("bij,bnj->bni", R_true, te_xl) + torch.randn_like(te_xl) * args.sigma_A) * te_ml.unsqueeze(-1)
        cnt = te_ml.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
        ps_A = (ps_A - ps_A.sum(dim=1, keepdim=True) / cnt) * te_ml.unsqueeze(-1)
        pt_A = (pt_A - pt_A.sum(dim=1, keepdim=True) / cnt) * te_ml.unsqueeze(-1)
        test_trials.append((ps_A, pt_A, R_true))
    R_trues_np = [tr[2].cpu().numpy() for tr in test_trials]

    out_json = os.path.join(args.out_dir, "block2_posebusters_clustered_mf.json")
    all_out = {"gpu": torch.cuda.get_device_name(0), "split_stats": split_stats, "classical": {}, "neural": {}}

    # Classical baselines
    print("\n--- Classical Baselines (PCA-4way & PCA-4way+ICP) ---", flush=True)
    Rp_pca_t, Rp_icp_t = [], []
    ml_np = te_ml.cpu().numpy()
    for ps_A, pt_A, _ in test_trials:
        ps_n, pt_n = ps_A.cpu().numpy(), pt_A.cpu().numpy()
        Rp_p, Rp_i = np.zeros((n_test, 3, 3)), np.zeros((n_test, 3, 3))
        for i in range(n_test):
            m = int(ml_np[i].sum())
            P, Q = ps_n[i, :m].astype(np.float64), pt_n[i, :m].astype(np.float64)
            Up, Uq = _principal_axes_rh(P), _principal_axes_rh(Q)
            bc1, bR1, bc2, bR2 = 1e9, np.eye(3), 1e9, np.eye(3)
            for S in SIGN_FLIPS_4:
                R0 = Uq @ S @ Up.T
                c1 = _chamfer_sq(P @ R0.T, Q)
                if c1 < bc1:
                    bc1, bR1 = c1, R0
                Rr, c2 = _icp_from_init(P, Q, R0, max_iter=30)
                if c2 < bc2:
                    bc2, bR2 = c2, Rr
            Rp_p[i], Rp_i[i] = bR1, bR2
        Rp_pca_t.append(Rp_p); Rp_icp_t.append(Rp_i)

    for cname, R_list in (("PCA_4way_Chamfer", Rp_pca_t), ("PCA_4way_ICP", Rp_icp_t)):
        sd, _, _ = eval_trials(test_items, R_list, R_trues_np)
        all_out["classical"][cname] = sd
        print(f"  [{cname:18s}] <1A={sd['lt1A']:.1f}% <2A={sd['lt2A']:.1f}% Med={sd['med_rmsd_A']:.2f}A / {sd['med_deg']:.1f}deg", flush=True)

    # Neural 3-seed runs
    specs = [
        ("BioGNN_Kabsch_l1",         "mogn", (),        0.0),
        ("BioGNN_MOGN_l1_ctrl",      "mogn", (1,),      0.0),
        ("BioGNN_MOGN_l123_GramReg", "mogn", (1, 2, 3), 0.05),
        ("BioGNN_MatrixFisher_Prob", "mf",   (),        0.0),
    ]
    for mname, mtype, active_ls, gram_w in specs:
        all_out["neural"][mname] = []
        for s in args.seeds:
            torch.manual_seed(s); np.random.seed(s); random.seed(s); torch.cuda.manual_seed_all(s)
            t0 = time.time()
            if mtype == "mogn":
                model = BioEquivGNN(
                    num_types_lig=10, mode="homo", active_ls=active_ls, c_per_l=8, c_kabsch=16,
                    n_scalar=24, n_vec=10, k=10, r_max=3.0, device=device
                ).to(device)
            else:
                model = BioGNNMatrixFisher(
                    num_types_lig=10, c_kabsch=16, n_scalar=24, n_vec=10, k=10, r_max=3.0
                ).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
            n_tr = tr_xl.shape[0]

            for ep in range(args.epochs):
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, 32):
                    idx = perm[i:i + 32]
                    xl_b, el_b, ml_b = tr_xl[idx], tr_el[idx], tr_ml[idx]
                    B = xl_b.shape[0]
                    R0 = random_so3_batch(B, device)
                    R_rel = random_so3_batch(B, device)
                    ps = (torch.einsum("bij,bnj->bni", R0, xl_b) + torch.randn_like(xl_b) * args.sigma_A) * ml_b.unsqueeze(-1)
                    pt = (torch.einsum("bij,bnj->bni", R_rel, torch.einsum("bij,bnj->bni", R0, xl_b)) + torch.randn_like(xl_b) * args.sigma_A) * ml_b.unsqueeze(-1)
                    cnt = ml_b.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
                    ps = (ps - ps.sum(dim=1, keepdim=True) / cnt) * ml_b.unsqueeze(-1) / scale
                    pt = (pt - pt.sum(dim=1, keepdim=True) / cnt) * ml_b.unsqueeze(-1) / scale

                    opt.zero_grad(set_to_none=True)
                    if mtype == "mogn":
                        R_pred, extra = model(ps, el_b, ml_b, pt, el_b, ml_b)
                        loss = ((R_pred - R_rel) ** 2).sum(dim=(-1, -2)).mean()
                        loss = loss + model.head.compute_aux_and_gram_loss(extra, R_rel, gram_reg_w=gram_w)
                    else:
                        _, F_mat, S_sig = model(ps, el_b, ml_b, pt, el_b, ml_b)
                        loss = BioGNNMatrixFisher.nll_loss(F_mat, S_sig, R_rel)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sched.step()

            train_s = time.time() - t0
            model.eval()
            Rp_dir_t, Rp_o24_t = [], []
            uq_raw, uq_res, uq_e, mf_nlls, mf_sig, mf_q68, mf_q95 = [], [], [], [], [], [], []
            with torch.no_grad():
                for ps_A, pt_A, Rt in test_trials:
                    ps, pt = ps_A / scale, pt_A / scale
                    if mtype == "mogn":
                        Rp, extra = model(ps, te_el, te_ml, pt, te_el, te_ml)
                        Rp_dir_t.append(Rp.cpu().numpy())
                        if len(active_ls) > 0:
                            H_fin = compute_hessian_at_R(model.head, Rp, extra["ws"])
                            E_fin = model.head.eval_energy(Rp, extra["ws"], extra["vs"])
                            uq_raw.append(crlb_uncertainty_deg(H_fin).cpu().numpy())
                            uq_res.append(crlb_residual_scaled_deg(H_fin, E_fin).cpu().numpy())
                            uq_e.append(E_fin.cpu().numpy())
                            R_o24, _, _, _, _ = model.head.multistart_O24_decode(
                                extra["R_init"], extra["ws"], extra["vs"], topk=4, gn_steps=3, return_candidates=True
                            )
                            Rp_o24_t.append(R_o24.cpu().numpy())
                    else:
                        Rp, F_mat, S_sig = model(ps, te_el, te_ml, pt, te_el, te_ml)
                        Rp_dir_t.append(Rp.cpu().numpy())
                        nll, sig, q68, q95 = BioGNNMatrixFisher.per_sample_nll_and_intervals(F_mat, S_sig, Rt)
                        mf_nlls.append(nll); mf_sig.append(sig); mf_q68.append(q68); mf_q95.append(q95)

            dir_sum, ang_d, rm_d = eval_trials(test_items, Rp_dir_t, R_trues_np)
            rec = {"seed": s, "params": n_params, "train_s": round(train_s, 1), "direct": dir_sum}
            if mtype == "mogn" and len(active_ls) > 0:
                o24_sum, _, _ = eval_trials(test_items, Rp_o24_t, R_trues_np)
                rec["o24"] = o24_sum
                r_raw, r_res, r_e = np.concatenate(uq_raw), np.concatenate(uq_res), np.concatenate(uq_e)
                rec["uq"] = {
                    "raw_crlb": {"rho_deg": float(spearmanr(ang_d, r_raw).statistic), "rho_rmsd": float(spearmanr(rm_d, r_raw).statistic)},
                    "energy_only": {"rho_deg": float(spearmanr(ang_d, r_e).statistic), "rho_rmsd": float(spearmanr(rm_d, r_e).statistic),
                                    "lt1A_at_25pct": float((rm_d[np.argsort(r_e)[:max(1, len(rm_d)//4)]] < 1.0).mean() * 100.0)},
                    "res_crlb": {"rho_deg": float(spearmanr(ang_d, r_res).statistic), "rho_rmsd": float(spearmanr(rm_d, r_res).statistic),
                                 "lt1A_at_25pct": float((rm_d[np.argsort(r_res)[:max(1, len(rm_d)//4)]] < 1.0).mean() * 100.0),
                                 "cov_1x": float((ang_d <= r_res).mean() * 100.0)},
                }
            elif mtype == "mf":
                nll_a, sig_a, q68_a, q95_a = np.concatenate(mf_nlls), np.concatenate(mf_sig), np.concatenate(mf_q68), np.concatenate(mf_q95)
                rec["uq_matrix_fisher"] = {
                    "mean_nll": float(nll_a.mean()),
                    "rho_deg": float(spearmanr(ang_d, sig_a).statistic),
                    "rho_rmsd": float(spearmanr(rm_d, sig_a).statistic),
                    "lt1A_at_25pct": float((rm_d[np.argsort(sig_a)[:max(1, len(rm_d)//4)]] < 1.0).mean() * 100.0),
                    "cov_68_pct": float((ang_d <= q68_a).mean() * 100.0),
                    "cov_95_pct": float((ang_d <= q95_a).mean() * 100.0),
                    "med_q68_deg": float(np.median(q68_a)),
                    "med_actual_deg": float(np.median(ang_d)),
                }
            all_out["neural"][mname].append(rec)
            main_m = rec["o24"] if "o24" in rec else rec["direct"]
            ex_s = ""
            if "uq_matrix_fisher" in rec:
                u = rec["uq_matrix_fisher"]
                ex_s = f" | MF NLL={u['mean_nll']:.2f} rho={u['rho_deg']:.3f} cov68={u['cov_68_pct']:.1f}% cov95={u['cov_95_pct']:.1f}%"
            elif "uq" in rec:
                u = rec["uq"]
                ex_s = f" | UQ rho_deg: raw={u['raw_crlb']['rho_deg']:.3f} E={u['energy_only']['rho_deg']:.3f} res={u['res_crlb']['rho_deg']:.3f}"
            print(
                f"  [{mname:25s}|s={s}] <1A={main_m['lt1A']:.1f}% <2A={main_m['lt2A']:.1f}% "
                f"Med={main_m['med_rmsd_A']:.2f}A / {main_m['med_deg']:.1f}deg{ex_s} ({train_s:.0f}s)",
                flush=True,
            )
            with open(out_json, "w") as f:
                json.dump(all_out, f, indent=2)

    print("\n=== BLOCK 2 COMPLETE! Saved to", out_json, "===", flush=True)


if __name__ == "__main__":
    main()
