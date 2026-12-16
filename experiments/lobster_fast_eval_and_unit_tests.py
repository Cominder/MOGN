"""
jcim_v3_fast_eval.py
Zero-training GPU inference, unit tests, paired-difference cluster-bootstrap CIs,
same-start ROCS-Grad-k controls, 3-stage timing breakdown, and chiral classical baseline:
  Part 1: Forward SE(3) equivariance (<1e-5), 28D mirror identity (0.00), & terminal ||g(R^(T))|| for T=1,2,3,5
  Part 2: LOBSTER cross-split max Morgan Tanimoto distribution + Paired-Difference 132-Ensemble & 76-Pfam
          Cluster Bootstrap 95% CIs (MOGN - ROCS-Grad-24 & MOGN - Crippen-O3A on ComboTanimoto & RotMed) +
          Centroid Translation Error (A) + Joint Success (<30 deg & <2 A)
  Part 3: ROCS-Grad-k same-start budget controls (k=4, 8 on Crystal & K=1; k=4, 6/conf on K=10) +
          3-Stage MOGN Latency Breakdown (GNN Encoding + O24 Screening + Smooth SE(3) Refinement)
  Part 4: Cross-Scaffold Chiral Classical Baseline (ROCS-Grad-24 on 769 chiral pairs: true vs mirror -r)
          with 132-Ensemble & 76-Pfam Cluster Bootstrap 95% CIs alongside MOGN!
"""
import json
import math
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/home/huosimin/mogn_route_a/block3_lobster")
sys.path.insert(0, "/home/huosimin/mogn_route_a/route_b_se3_lobster")

from mogn_head import geodesic_angle_deg, get_octahedral_O24, svd_procrustes, wigner_D_gpu
from rocs_metrics import SIGN_FLIPS_4, batched_combo_tanimoto_torch
from rdkit_features import extract_ligand_features
from route_b_track1_se3_esp_mogn import (
    SE3ESPPharmOverlayNet,
    compute_atom_physics_and_esp,
    random_so3_batch,
    refine_se3_multicand,
    summarize_predictions,
)
from run_fair_rocs24_crystal_k1 import _pca_rh

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def paired_cluster_bootstrap_ci(pairs, arr_a, arr_b, group_key="cluster", stat="mean", n_boot=2000, seed=42):
    """Paired-difference cluster bootstrap 95% CI over ensembles ('cluster') or Pfams ('pfam_id')."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, p in enumerate(pairs):
        g = p[group_key]
        groups.setdefault(g, []).append(i)
    g_keys = sorted(groups.keys())
    g_idx = [np.array(groups[k], dtype=np.int64) for k in g_keys]
    n_g = len(g_idx)

    valid = np.isfinite(arr_a) & np.isfinite(arr_b)
    if stat == "mean":
        obs = float(np.mean(arr_a[valid] - arr_b[valid]))
    elif stat == "median_diff":
        obs = float(np.median(arr_a[valid]) - np.median(arr_b[valid]))
    elif stat == "win_rate":
        obs = float(100.0 * np.mean(arr_a[valid] > arr_b[valid]))
    else:
        raise ValueError(stat)

    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sel = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_idx[s] for s in sel])
        a = arr_a[idx]; bv = arr_b[idx]
        m = np.isfinite(a) & np.isfinite(bv)
        if stat == "mean":
            boots[b] = float(np.mean(a[m] - bv[m]))
        elif stat == "median_diff":
            boots[b] = float(np.median(a[m]) - np.median(bv[m]))
        elif stat == "win_rate":
            boots[b] = float(100.0 * np.mean(a[m] > bv[m]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"obs": round(obs, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_groups": n_g}


def single_cluster_bootstrap_ci(pairs, arr, group_key="cluster", stat="mean", n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    groups = {}
    for i, p in enumerate(pairs):
        groups.setdefault(p[group_key], []).append(i)
    g_idx = [np.array(groups[k], dtype=np.int64) for k in sorted(groups.keys())]
    n_g = len(g_idx)
    m0 = np.isfinite(arr)
    obs = float(np.mean(arr[m0])) if stat == "mean" else float(np.median(arr[m0]))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sel = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_idx[s] for s in sel])
        v = arr[idx]; m = np.isfinite(v)
        boots[b] = float(np.mean(v[m])) if stat == "mean" else float(np.median(v[m]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"obs": round(obs, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_groups": n_g}


# ==============================================================================
# PART 1: Forward SE(3) Equivariance, 28D Mirror Identity & Terminal ||g(R^(T))||
# ==============================================================================
def run_part1_unit_tests(mdl, db, lig_pack, device):
    print("\n=== Part 1: Forward SE(3) Equivariance, 28D Mirror Identity & Terminal ||g(R^(T))|| ===", flush=True)
    mdl.eval()
    # 1a. Random SO(3) rotation equivariance of encoder descriptors & equivariant translation anchor
    torch.manual_seed(2026)
    test_pairs = db["test_pairs"]
    q_ids = torch.tensor([p["q_id"] for p in test_pairs[:64]], dtype=torch.long)
    pos = lig_pack["pos"][q_ids].to(device)
    xf = lig_pack["x_feat"][q_ids].to(device)
    mk = lig_pack["mask"][q_ids].to(device)
    R_rand = random_so3_batch(64, device)
    pos_rot = torch.einsum("bij,bnj->bni", R_rand, pos) * mk.unsqueeze(-1)

    with torch.no_grad():
        g0 = mdl.encoder(pos, xf, mk)
        gR = mdl.encoder(pos_rot, xf, mk)
        _, w0 = mdl.head.extract_descriptors(g0)
        _, wR = mdl.head.extract_descriptors(gR)
        a0 = mdl._compute_anchor(g0)
        aR = mdl._compute_anchor(gR)

        eq_errs = {}
        for l in (1, 2, 3):
            Dl = wigner_D_gpu(R_rand, mdl.head._gen(l))
            w0_rot = torch.einsum("bij,bcj->bci", Dl, w0[l])
            eq_errs[f"l{l}_max_abs_err"] = float(f"{(wR[l] - w0_rot).abs().max().item():.3e}")
            eq_errs[f"l{l}_mean_abs_err"] = float(f"{(wR[l] - w0_rot).abs().mean().item():.3e}")
        a0_rot = torch.einsum("bij,bj->bi", R_rand, a0)
        eq_errs["anchor_max_abs_err"] = float(f"{(aR - a0_rot).abs().max().item():.3e}")
        eq_errs["anchor_mean_abs_err"] = float(f"{(aR - a0_rot).abs().mean().item():.3e}")

        # Inversion (-I_3) equivariance on trained weights
        g_inv = mdl.encoder(-pos, xf, mk)
        _, w_inv = mdl.head.extract_descriptors(g_inv)
        a_inv = mdl._compute_anchor(g_inv)
        for l in (1, 2, 3):
            exp = -w0[l] if (l % 2 == 1) else w0[l]
            eq_errs[f"O3_inv_l{l}_max_abs_err"] = float(f"{(w_inv[l] - exp).abs().max().item():.3e}")
        eq_errs["O3_inv_anchor_max_abs_err"] = float(f"{(a_inv + a0).abs().max().item():.3e}")

    # 1b. 28D feature mirror identity on real chiral ligands (mol vs reflected -pos mol!)
    ligs = db["ligands"]
    unique_q = sorted(set(int(p["q_id"]) for p in test_pairs))[:100]
    max_28d_mirror_diff = 0.0
    n_checked_28d = 0
    for qid in unique_q:
        mb = ligs[qid].get("mol_block", "")
        if not mb:
            continue
        m1 = Chem.MolFromMolBlock(mb, removeHs=True, sanitize=True)
        m2 = Chem.MolFromMolBlock(mb, removeHs=True, sanitize=True)
        if m1 is None or m2 is None:
            continue
        cf2 = m2.GetConformer()
        for ai in range(m2.GetNumAtoms()):
            p = cf2.GetAtomPosition(ai)
            cf2.SetAtomPosition(ai, (-p.x, -p.y, -p.z))
        # Check FULL 28D (24D RDKit + 4D continuous physics) on original vs reflected (-pos) molecule!
        f1 = extract_ligand_features(m1)
        f2 = extract_ligand_features(m2)
        if f1 is None or f2 is None:
            continue
        mb2 = Chem.MolToMolBlock(m2)
        smi = ligs[qid].get("smiles", "")
        pos1 = ligs[qid]["pos"]
        e4_1, _, _ = compute_atom_physics_and_esp(mb, smi, pos1)
        e4_2, _, _ = compute_atom_physics_and_esp(mb2, smi, -pos1)
        x28_1 = np.concatenate([f1["x_feat"], e4_1], axis=-1)
        x28_2 = np.concatenate([f2["x_feat"], e4_2], axis=-1)
        d = float(np.abs(x28_1 - x28_2).max())
        max_28d_mirror_diff = max(max_28d_mirror_diff, d)
        n_checked_28d += 1

    # 1c. Terminal gradient norm ||g(R^(T))|| for T = 1, 2, 3, 5 across all 2,000 test pairs
    test_R_rand = db["test_R_rand"]
    grad_norms = {T: [] for T in (0, 1, 2, 3, 5)}
    with torch.no_grad():
        for st in range(0, len(test_pairs), 128):
            en = min(len(test_pairs), st + 128)
            qi = torch.tensor([p["q_id"] for p in test_pairs[st:en]], dtype=torch.long)
            ri = torch.tensor([p["r_id"] for p in test_pairs[st:en]], dtype=torch.long)
            Rr = torch.from_numpy(test_R_rand[st:en]).to(device)
            pq = lig_pack["pos"][qi].to(device); xq = lig_pack["x_feat"][qi].to(device); mq = lig_pack["mask"][qi].to(device)
            pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device); mr = lig_pack["mask"][ri].to(device)
            pq_in = torch.einsum("bij,bnj->bni", Rr, pq) * mq.unsqueeze(-1)
            gs = mdl.encoder(pq_in, xq, mq); gt = mdl.encoder(pr, xr, mr)
            k1s, ws = mdl.head.extract_descriptors(gs); k1t, vs = mdl.head.extract_descriptors(gt)
            R0 = svd_procrustes(torch.einsum("bci,bcj->bij", k1t, k1s))

            def _grad_norm(Rcur):
                g = torch.zeros((Rcur.shape[0], 3), device=device, dtype=Rcur.dtype)
                for l in mdl.head.active_ls:
                    gl = mdl.head._gen(l)
                    al = torch.nn.functional.softplus(mdl.head.log_weights[str(l)])
                    D = wigner_D_gpu(Rcur, gl)
                    u = torch.einsum("bij,bcj->bci", D, ws[l])
                    Lu = torch.einsum("aij,ncj->ncai", gl, u)
                    g = g + torch.einsum("c,ncai,nci->na", al, Lu, u - vs[l])
                return torch.linalg.norm(g, dim=-1).cpu().numpy()

            grad_norms[0].append(_grad_norm(R0))
            for T in (1, 2, 3, 5):
                RT, _ = mdl.head.gn_refine(R0, ws, vs, steps=T)
                grad_norms[T].append(_grad_norm(RT))

    gn_summary = {}
    for T in (0, 1, 2, 3, 5):
        arr = np.concatenate(grad_norms[T])
        gn_summary[f"T{T}"] = {
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
        }
    out = {
        "equivariance_B64": eq_errs,
        "mirror_28d_max_abs_diff": max_28d_mirror_diff,
        "mirror_28d_n_checked": n_checked_28d,
        "terminal_grad_norm_2000pairs": gn_summary,
    }
    print("  Equivariance:", eq_errs, flush=True)
    print(f"  28D Mirror max diff ({n_checked_28d} ligs): {max_28d_mirror_diff:.3e}", flush=True)
    print("  Terminal ||g(R^(T))||:", gn_summary, flush=True)
    return out


# ==============================================================================
# PART 2 & 3: Cross-Split Tanimoto, Paired CIs, Centroid Err, ROCS-Grad-k, 3-Stage Timing
# ==============================================================================
def eval_rocs_k_detailed(lig_pack, pairs, R_rands, device, k_starts=24, q_pack=None, etk_R_to_cryst=None, steps=30, batch_size=32):
    """Evaluate ROCS-Grad-k SE(3) returning full per-pair tco, rot, and centroid translation error (A)."""
    q_src = q_pack if q_pack is not None else lig_pack
    N = len(pairs)
    q_ids = np.array([p["q_id"] for p in pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in pairs], dtype=np.int64)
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

    flips = torch.tensor(SIGN_FLIPS_4, device=device, dtype=torch.float32)
    O24 = get_octahedral_O24(device, torch.float32)
    # Deterministic subset of k_starts from O24 (identity always first; for k=4 use 4 PCA flips directly!)
    ts_l, tc_l, tco_l, rot_l, terr_l = [], [], [], [], []
    t_tot = 0.0

    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        B = en - st
        qi = torch.from_numpy(q_ids[st:en]); ri = torch.from_numpy(r_ids[st:en])
        Rr = torch.from_numpy(R_rands[st:en]).to(device)
        Rt = torch.from_numpy(R_true_all[st:en]).to(device)
        t_true = (lig_pack["centroid"][qi] - lig_pack["centroid"][ri]).to(device)

        pq0 = q_src["pos"][qi].to(device); mq = q_src["mask"][qi].to(device); aq = q_src["alpha"][qi].to(device)
        cpq0 = q_src["cpos"][qi].to(device); ctq = q_src["ctype"][qi].to(device); cmq = q_src["cmask"][qi].to(device)
        pr = lig_pack["pos"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)

        pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
        cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            Uq = _pca_rh(pq_in, mq); Ur = _pca_rh(pr, mr)
            R_4 = torch.stack([torch.einsum("bij,jk,blk->bil", Ur, flips[f_i], Uq) for f_i in range(4)], dim=1)  # (B,4,3,3)
            if k_starts == 4:
                R0_k = R_4
            else:
                # Score all 24 O24 rotations applied to best PCA flip, pick top-k_starts by ComboTanimoto (or all 24)
                p_tco = torch.full((B,), -1.0, device=device)
                p_R = R_4[:, 0].clone()
                for f_i in range(4):
                    pa = torch.einsum("bij,bnj->bni", R_4[:, f_i], pq_in) * mq.unsqueeze(-1)
                    ca = torch.einsum("bij,bnj->bni", R_4[:, f_i], cpq_in) * cmq.unsqueeze(-1)
                    _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                    bet = tco > p_tco
                    p_tco = torch.where(bet, tco, p_tco)
                    p_R = torch.where(bet.view(B, 1, 1), R_4[:, f_i], p_R)
                R0_24 = torch.einsum("kij,bjm->bkim", O24, p_R)
                if k_starts == 24:
                    R0_k = R0_24
                else:
                    # Fair top-k screening over all 24 starts by ComboTanimoto before SE(3) gradient refinement!
                    sc24 = []
                    for ki in range(24):
                        pa = torch.einsum("bij,bnj->bni", R0_24[:, ki], pq_in) * mq.unsqueeze(-1)
                        ca = torch.einsum("bij,bnj->bni", R0_24[:, ki], cpq_in) * cmq.unsqueeze(-1)
                        _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                        sc24.append(tco)
                    sc24 = torch.stack(sc24, dim=1)  # (B, 24)
                    topi = torch.topk(sc24, k=k_starts, dim=1, largest=True).indices  # (B, k)
                    ar_b = torch.arange(B, device=device).unsqueeze(1)
                    R0_k = R0_24[ar_b, topi]
            t0_k = torch.zeros((B, k_starts, 3), device=device)

        R_ref, t_ref, ts, tc, tco = refine_se3_multicand(
            R0_k, t0_k, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
            steps=steps, lr_rot=0.14, lr_trans=0.22
        )
        torch.cuda.synchronize(); t_tot += time.perf_counter() - t0
        with torch.no_grad():
            rot = geodesic_angle_deg(R_ref, Rt)
            terr = torch.linalg.norm(t_ref - t_true, dim=-1)
            ts_l.append(ts.cpu().numpy()); tc_l.append(tc.cpu().numpy())
            tco_l.append(tco.cpu().numpy()); rot_l.append(rot.cpu().numpy()); terr_l.append(terr.cpu().numpy())

    ts = np.concatenate(ts_l); tc = np.concatenate(tc_l); tco = np.concatenate(tco_l)
    rot = np.where(has_Rt, np.concatenate(rot_l), np.nan)
    terr = np.concatenate(terr_l)
    joint = 100.0 * float(np.nanmean((rot < 30.0) & (terr < 2.0)))
    return {
        "summary": summarize_predictions(pairs, ts, tc, tco, rot, do_ci=True),
        "trans_err_med_A": round(float(np.median(terr)), 3),
        "trans_err_mean_A": round(float(np.mean(terr)), 3),
        "joint_lt30_lt2A_pct": round(joint, 2),
        "ms_per_pair": round(1000.0 * t_tot / max(N, 1), 3),
    }, {"tco": tco, "rot": rot, "terr": terr}


def eval_mogn_detailed_with_3stage_timing(mdl, lig_pack, pairs, R_rands, device, q_pack=None, etk_R_to_cryst=None,
                                          topk_se3=8, refine_steps=30, batch_size=64):
    """Evaluate MOGN with exact 3-stage timing (GNN Encoding + O24 Screening + Smooth SE(3) Refine) + centroid error."""
    mdl.eval()
    q_src = q_pack if q_pack is not None else lig_pack
    N = len(pairs)
    q_ids = np.array([p["q_id"] for p in pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in pairs], dtype=np.int64)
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

    ts_l, tc_l, tco_l, rot_l, terr_l = [], [], [], [], []
    p_tco_l, p_rot_l, p_terr_l = [], [], []
    t_enc, t_o24, t_ref = 0.0, 0.0, 0.0

    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        qi = torch.from_numpy(q_ids[st:en]); ri = torch.from_numpy(r_ids[st:en])
        Rr = torch.from_numpy(R_rands[st:en]).to(device)
        Rt = torch.from_numpy(R_true_all[st:en]).to(device)
        t_true = (lig_pack["centroid"][qi] - lig_pack["centroid"][ri]).to(device)

        pq0 = q_src["pos"][qi].to(device); xq = q_src["x_feat"][qi].to(device); mq = q_src["mask"][qi].to(device); aq = q_src["alpha"][qi].to(device)
        cpq0 = q_src["cpos"][qi].to(device); ctq = q_src["ctype"][qi].to(device); cmq = q_src["cmask"][qi].to(device)
        pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)

        pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
        cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

        # Stage 1: GNN Encoding + Descriptor Extraction + Anchor
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            gs = mdl.encoder(pq_in, xq[..., :mdl.in_scalar_dim], mq)
            gt = mdl.encoder(pr, xr[..., :mdl.in_scalar_dim], mr)
            k1s, ws = mdl.head.extract_descriptors(gs)
            k1t, vs = mdl.head.extract_descriptors(gt)
            a_src = mdl._compute_anchor(gs)
            a_tgt = mdl._compute_anchor(gt)
            R_init = svd_procrustes(torch.einsum("bci,bcj->bij", k1t, k1s))
        torch.cuda.synchronize(); t_enc += time.perf_counter() - t0

        # Stage 2: O24 Screening + Multi-Order GN
        torch.cuda.synchronize(); t1 = time.perf_counter()
        with torch.no_grad():
            R_o24, _, _, R_topk, _ = mdl.head.multistart_O24_decode(
                R_init, ws, vs, topk=topk_se3, gn_steps=4, return_candidates=True
            )
            t_topk = a_tgt.unsqueeze(1) - torch.einsum("bkij,bj->bki", R_topk, a_src)
            t_pure = a_tgt - torch.einsum("bij,bj->bi", R_o24, a_src)
        torch.cuda.synchronize(); t_o24 += time.perf_counter() - t1

        with torch.no_grad():
            pa_p = (torch.einsum("bij,bnj->bni", R_o24, pq_in) + t_pure.unsqueeze(1)) * mq.unsqueeze(-1)
            ca_p = (torch.einsum("bij,bnj->bni", R_o24, cpq_in) + t_pure.unsqueeze(1)) * cmq.unsqueeze(-1)
            _, _, tco_p = batched_combo_tanimoto_torch(pa_p, aq, mq, ca_p, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
            p_tco_l.append(tco_p.cpu().numpy())
            p_rot_l.append(geodesic_angle_deg(R_o24, Rt).cpu().numpy())
            p_terr_l.append(torch.linalg.norm(t_pure - t_true, dim=-1).cpu().numpy())

        # Stage 3: Smooth SE(3) Overlap Refinement
        torch.cuda.synchronize(); t2 = time.perf_counter()
        R_ref, t_ref_p, ts, tc, tco = refine_se3_multicand(
            R_topk, t_topk, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, steps=refine_steps
        )
        torch.cuda.synchronize(); t_ref += time.perf_counter() - t2

        with torch.no_grad():
            ts_l.append(ts.cpu().numpy()); tc_l.append(tc.cpu().numpy()); tco_l.append(tco.cpu().numpy())
            rot_l.append(geodesic_angle_deg(R_ref, Rt).cpu().numpy())
            terr_l.append(torch.linalg.norm(t_ref_p - t_true, dim=-1).cpu().numpy())

    ts = np.concatenate(ts_l); tc = np.concatenate(tc_l); tco = np.concatenate(tco_l)
    rot = np.where(has_Rt, np.concatenate(rot_l), np.nan)
    terr = np.concatenate(terr_l)
    p_rot = np.where(has_Rt, np.concatenate(p_rot_l), np.nan)
    p_terr = np.concatenate(p_terr_l)

    return {
        "summary": summarize_predictions(pairs, ts, tc, tco, rot, do_ci=True),
        "trans_err_med_A": round(float(np.median(terr)), 3),
        "trans_err_mean_A": round(float(np.mean(terr)), 3),
        "joint_lt30_lt2A_pct": round(100.0 * float(np.nanmean((rot < 30.0) & (terr < 2.0))), 2),
        "pure_trans_err_med_A": round(float(np.median(p_terr)), 3),
        "pure_joint_lt30_lt2A_pct": round(100.0 * float(np.nanmean((p_rot < 30.0) & (p_terr < 2.0))), 2),
        "timing_breakdown_ms_per_pair": {
            "gnn_encode_ms": round(1000.0 * t_enc / N, 3),
            "o24_screen_ms": round(1000.0 * t_o24 / N, 3),
            "se3_refine_ms": round(1000.0 * t_ref / N, 3),
            "total_ms": round(1000.0 * (t_enc + t_o24 + t_ref) / N, 3),
        },
    }, {"tco": tco, "rot": rot, "terr": terr}


def eval_rocs_k_k10(lig_pack, k10_pack, pairs, R_rands, device, k_starts=4, rocs_steps=35, batch_size=32):
    """Evaluate ROCS-Grad-k (k_starts per conformer) on Flexible K=10."""
    valid_set = set(k10_pack["valid_qids"])
    sub_idx = [i for i, p in enumerate(pairs) if p["q_id"] in valid_set]
    sub_pairs = [pairs[i] for i in sub_idx]
    N = len(sub_pairs)
    K_conf = k10_pack["pos"].shape[1]
    flips = torch.tensor(SIGN_FLIPS_4, device=device, dtype=torch.float32)
    O24 = get_octahedral_O24(device, torch.float32)

    best_ts = np.full((N,), -1.0, dtype=np.float32)
    best_tc = np.full((N,), -1.0, dtype=np.float32)
    best_tco = np.full((N,), -1.0, dtype=np.float32)
    best_rot = np.full((N,), np.nan, dtype=np.float32)
    best_terr = np.full((N,), np.nan, dtype=np.float32)

    q_ids = np.array([p["q_id"] for p in sub_pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in sub_pairs], dtype=np.int64)
    Rr_all = R_rands[sub_idx]

    torch.cuda.synchronize(); t0 = time.perf_counter()
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        qi = torch.from_numpy(q_ids[start:end]); ri = torch.from_numpy(r_ids[start:end])
        Rr = torch.from_numpy(Rr_all[start:end]).to(device)
        t_true = (lig_pack["centroid"][qi] - lig_pack["centroid"][ri]).to(device)
        pr = lig_pack["pos"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)

        with torch.no_grad():
            Ur = _pca_rh(pr, mr)

        for ci in range(K_conf):
            cval = k10_pack["conf_valid"][qi, ci].numpy() > 0.5
            if not np.any(cval):
                continue
            pq0 = k10_pack["pos"][qi, ci].to(device); mq = k10_pack["mask"][qi, ci].to(device); aq = k10_pack["alpha"][qi, ci].to(device)
            cpq0 = k10_pack["cpos"][qi, ci].to(device); ctq = k10_pack["ctype"][qi, ci].to(device); cmq = k10_pack["cmask"][qi, ci].to(device)
            Rc2c = k10_pack["R_to_cryst"][qi, ci].to(device); h_rc = k10_pack["has_R_to_c"][qi, ci].numpy()
            Rt = torch.matmul(Rc2c, Rr.transpose(-1, -2))
            pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
            cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

            with torch.no_grad():
                Uq = _pca_rh(pq_in, mq)
                R_4 = torch.stack([torch.einsum("bij,jk,blk->bil", Ur, flips[f_i], Uq) for f_i in range(4)], dim=1)
                if k_starts == 4:
                    R0_k = R_4
                else:
                    p_tco = torch.full((B,), -1.0, device=device)
                    p_R = R_4[:, 0].clone()
                    for f_i in range(4):
                        pa = torch.einsum("bij,bnj->bni", R_4[:, f_i], pq_in) * mq.unsqueeze(-1)
                        ca = torch.einsum("bij,bnj->bni", R_4[:, f_i], cpq_in) * cmq.unsqueeze(-1)
                        _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                        bet = tco > p_tco
                        p_tco = torch.where(bet, tco, p_tco)
                        p_R = torch.where(bet.view(B, 1, 1), R_4[:, f_i], p_R)
                    R0_24 = torch.einsum("kij,bjm->bkim", O24, p_R)
                    sc24 = []
                    for ki in range(24):
                        pa = torch.einsum("bij,bnj->bni", R0_24[:, ki], pq_in) * mq.unsqueeze(-1)
                        ca = torch.einsum("bij,bnj->bni", R0_24[:, ki], cpq_in) * cmq.unsqueeze(-1)
                        _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                        sc24.append(tco)
                    topi = torch.topk(torch.stack(sc24, dim=1), k=k_starts, dim=1, largest=True).indices
                    R0_k = R0_24[torch.arange(B, device=device).unsqueeze(1), topi]
                t0_k = torch.zeros((B, k_starts, 3), device=device)

            R_ref, t_ref, ts_f, tc_f, tco_f = refine_se3_multicand(
                R0_k, t0_k, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
                steps=rocs_steps, lr_rot=0.14, lr_trans=0.22
            )
            with torch.no_grad():
                rot_f = geodesic_angle_deg(R_ref, Rt).cpu().numpy()
                terr_f = torch.linalg.norm(t_ref - t_true, dim=-1).cpu().numpy()
            ts_np, tc_np, tco_np = ts_f.cpu().numpy(), tc_f.cpu().numpy(), tco_f.cpu().numpy()
            for b_i in range(B):
                if not cval[b_i]:
                    continue
                g_i = start + b_i
                if tco_np[b_i] > best_tco[g_i]:
                    best_tco[g_i] = tco_np[b_i]; best_ts[g_i] = ts_np[b_i]; best_tc[g_i] = tc_np[b_i]
                    best_rot[g_i] = rot_f[b_i] if h_rc[b_i] else np.nan
                    best_terr[g_i] = terr_f[b_i]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "summary": summarize_predictions(sub_pairs, best_ts, best_tc, best_tco, best_rot, do_ci=True),
        "trans_err_med_A": round(float(np.nanmedian(best_terr)), 3),
        "joint_lt30_lt2A_pct": round(100.0 * float(np.nanmean((best_rot < 30.0) & (best_terr < 2.0))), 2),
        "ms_per_pair": round(1000.0 * elapsed / N, 2),
    }, {"tco": best_tco, "rot": best_rot, "terr": best_terr}


def compute_cross_split_tanimoto_dist(db):
    """Exact max Morgan Tanimoto from every test ligand to all training ligands."""
    ligs = db["ligands"]
    tr_ids = set()
    for ens_pairs in db["train_ens_pairs"].values():
        for q, r in ens_pairs:
            tr_ids.add(int(q)); tr_ids.add(int(r))
    te_ids = set()
    for p in db["test_pairs"]:
        te_ids.add(int(p["q_id"])); te_ids.add(int(p["r_id"]))

    def _fp(lid):
        m = Chem.MolFromSmiles(ligs[lid]["smiles"])
        return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None

    tr_fps = [fp for fp in (_fp(i) for i in sorted(tr_ids)) if fp is not None]
    max_sims = []
    for i in sorted(te_ids):
        fp = _fp(i)
        if fp is None:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, tr_fps)
        max_sims.append(float(max(sims)))
    arr = np.array(max_sims, dtype=np.float64)
    return {
        "n_train_unique_ligs": len(tr_fps),
        "n_test_unique_ligs": len(arr),
        "min": round(float(arr.min()), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
        "frac_lt_0p4": round(100.0 * float(np.mean(arr < 0.4)), 2),
        "frac_lt_0p7": round(100.0 * float(np.mean(arr < 0.7)), 2),
    }


# ==============================================================================
# PART 4: Cross-Scaffold Chiral Classical Baseline (ROCS-Grad-24 on 769 Chiral Pairs)
# ==============================================================================
def run_part4_chiral_classical(db, lig_pack, mdl, device):
    print("\n=== Part 4: Cross-Scaffold Chiral Classical Baseline (ROCS-Grad-24 vs MOGN, 769 Pairs) ===", flush=True)
    ligs = db["ligands"]
    test_pairs = db["test_pairs"]
    test_R_rand = db["test_R_rand"]

    test_qids = sorted(set(int(p["q_id"]) for p in test_pairs))
    chiral_set = set()
    for qid in test_qids:
        mb = ligs[qid].get("mol_block", "")
        mol = Chem.MolFromMolBlock(mb, removeHs=True, sanitize=True) if mb else None
        if mol is None:
            continue
        Chem.AssignStereochemistryFrom3D(mol)
        if len(Chem.FindMolChiralCenters(mol, includeUnassigned=False)) >= 1:
            chiral_set.add(qid)
    chiral_idx = [i for i, p in enumerate(test_pairs) if int(p["q_id"]) in chiral_set]
    chiral_pairs = [test_pairs[i] for i in chiral_idx]
    chiral_Rr = test_R_rand[chiral_idx]
    N = len(chiral_pairs)

    # 1. ROCS-Grad-24 on True query vs Mirror query (-pos, -cpos)
    flips = torch.tensor(SIGN_FLIPS_4, device=device, dtype=torch.float32)
    O24 = get_octahedral_O24(device, torch.float32)
    rocs_true_tco, rocs_mir_tco = [], []
    mogn_true_E, mogn_mir_E = [], []

    for st in range(0, N, 32):
        en = min(N, st + 32)
        B = en - st
        qi = torch.tensor([p["q_id"] for p in chiral_pairs[st:en]], dtype=torch.long)
        ri = torch.tensor([p["r_id"] for p in chiral_pairs[st:en]], dtype=torch.long)
        Rr = torch.from_numpy(chiral_Rr[st:en]).to(device)

        pq0 = lig_pack["pos"][qi].to(device); xq = lig_pack["x_feat"][qi].to(device); mq = lig_pack["mask"][qi].to(device); aq = lig_pack["alpha"][qi].to(device)
        cpq0 = lig_pack["cpos"][qi].to(device); ctq = lig_pack["ctype"][qi].to(device); cmq = lig_pack["cmask"][qi].to(device)
        pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)

        pq_t = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
        cpq_t = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)
        pq_m = -pq_t; cpq_m = -cpq_t

        # MOGN O24 energy on true vs mirror (for exact cluster bootstrap CI!)
        with torch.no_grad():
            _, ex_t = mdl(pq_t, xq, mq, pr, xr, mr)
            _, _, Et = mdl.head.multistart_O24_decode(ex_t["R_init"], ex_t["ws"], ex_t["vs"], topk=4, gn_steps=4, return_candidates=True)[:3]
            _, ex_m = mdl(pq_m, xq, mq, pr, xr, mr)
            _, _, Em = mdl.head.multistart_O24_decode(ex_m["R_init"], ex_m["ws"], ex_m["vs"], topk=4, gn_steps=4, return_candidates=True)[:3]
            mogn_true_E.append(Et.cpu().numpy()); mogn_mir_E.append(Em.cpu().numpy())

        # ROCS-Grad-24 on true vs mirror
        for p_cur, cp_cur, dst_l in [(pq_t, cpq_t, rocs_true_tco), (pq_m, cpq_m, rocs_mir_tco)]:
            with torch.no_grad():
                Uq = _pca_rh(p_cur, mq); Ur = _pca_rh(pr, mr)
                p_tco = torch.full((B,), -1.0, device=device)
                p_R = torch.eye(3, device=device).unsqueeze(0).expand(B, 3, 3).clone()
                for f_i in range(4):
                    Rf = torch.einsum("bij,jk,blk->bil", Ur, flips[f_i], Uq)
                    pa = torch.einsum("bij,bnj->bni", Rf, p_cur) * mq.unsqueeze(-1)
                    ca = torch.einsum("bij,bnj->bni", Rf, cp_cur) * cmq.unsqueeze(-1)
                    _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                    bet = tco > p_tco
                    p_tco = torch.where(bet, tco, p_tco); p_R = torch.where(bet.view(B, 1, 1), Rf, p_R)
                R0_24 = torch.einsum("kij,bjm->bkim", O24, p_R)
                t0_24 = torch.zeros((B, 24, 3), device=device)
            _, _, _, _, tco_f = refine_se3_multicand(
                R0_24, t0_24, p_cur, aq, mq, cp_cur, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
                steps=30, lr_rot=0.14, lr_trans=0.22
            )
            dst_l.append(tco_f.cpu().numpy())

    rt = np.concatenate(rocs_true_tco); rm = np.concatenate(rocs_mir_tco)
    mt = np.concatenate(mogn_true_E); mm = np.concatenate(mogn_mir_E)
    rocs_pref = (rt > rm).astype(np.float64) * 100.0
    mogn_pref = (mt < mm).astype(np.float64) * 100.0

    out = {
        "n_chiral_pairs": N,
        "rocs24_true_combo_mean": round(float(rt.mean()), 4),
        "rocs24_mirror_combo_mean": round(float(rm.mean()), 4),
        "rocs24_co_crystallized_pref_pct": round(float(rocs_pref.mean()), 2),
        "rocs24_pref_ci95_ensemble": single_cluster_bootstrap_ci(chiral_pairs, rocs_pref, "cluster", "mean"),
        "rocs24_pref_ci95_pfam": single_cluster_bootstrap_ci(chiral_pairs, rocs_pref, "pfam_id", "mean"),
        "mogn_seed42_pref_pct": round(float(mogn_pref.mean()), 2),
        "mogn_seed42_pref_ci95_ensemble": single_cluster_bootstrap_ci(chiral_pairs, mogn_pref, "cluster", "mean"),
        "mogn_seed42_pref_ci95_pfam": single_cluster_bootstrap_ci(chiral_pairs, mogn_pref, "pfam_id", "mean"),
        "mogn_minus_rocs24_pref_ci95_ensemble": paired_cluster_bootstrap_ci(chiral_pairs, mogn_pref, rocs_pref, "cluster", "mean"),
        "mogn_minus_rocs24_pref_ci95_pfam": paired_cluster_bootstrap_ci(chiral_pairs, mogn_pref, rocs_pref, "pfam_id", "mean"),
    }
    print(f"  [Chiral 769 pairs] ROCS-Grad-24 pref={out['rocs24_co_crystallized_pref_pct']}% (Ens CI {out['rocs24_pref_ci95_ensemble']['ci95']}) "
          f"| MOGN(s42) pref={out['mogn_seed42_pref_pct']}% (Ens CI {out['mogn_seed42_pref_ci95_ensemble']['ci95']})", flush=True)
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "/home/huosimin/mogn_route_a/jcim_v3_final"
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "jcim_v3_fast_eval_results.json")

    db = torch.load("/home/huosimin/mogn_route_a/block3_lobster/data/lobster_processed.pt", weights_only=False)
    lig_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_cryst_phys_esp.pt", weights_only=False)
    etk_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_etk_k1_phys_esp.pt", weights_only=False)
    k10_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_etkdg_k10.pt", weights_only=False)
    bc = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/k10_baselines_cache.pt", weights_only=False)

    test_pairs = db["test_pairs"]; test_R_rand = db["test_R_rand"]; etkdg_map = db["etkdg_ligands"]
    etk_pairs, etk_R, etk_R_to_cryst = [], [], {}
    for i, p in enumerate(test_pairs):
        qid = p["q_id"]
        if qid in etkdg_map:
            etk_pairs.append(p); etk_R.append(test_R_rand[i])
            if qid not in etk_R_to_cryst:
                etk_R_to_cryst[qid] = etkdg_map[qid].get("R_etk_to_cryst", None)
    etk_R = np.stack(etk_R, axis=0)

    ckpt_p = "/home/huosimin/mogn_route_a/route_b_se3_lobster/results/B1_Full_SE3_ESP_IFT_seed42.pt"
    mdl = SE3ESPPharmOverlayNet(
        in_scalar_dim=28, active_ls=(1, 2, 3), c_per_l=12, c_kabsch=16,
        use_implicit_ift=True, ift_fwd_steps=5, use_esp_head=True, dropout=0.12, device=device
    ).to(device)
    mdl.load_state_dict(torch.load(ckpt_p, weights_only=False)["state_dict"])
    mdl.eval()

    res = {"device": torch.cuda.get_device_name(0)}
    def _save():
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)

    # Part 1: Unit tests
    res["part1_unit_tests"] = run_part1_unit_tests(mdl, db, lig_pack, device)
    _save()

    # Part 2a: Cross-split max Morgan Tanimoto distribution
    print("\n=== Part 2a: LOBSTER Cross-Split Max Morgan Tanimoto ===", flush=True)
    res["part2_cross_split_tanimoto"] = compute_cross_split_tanimoto_dist(db)
    print(" ", res["part2_cross_split_tanimoto"], flush=True)
    _save()

    # Part 2b & 3: Detailed MOGN (3-stage timing + centroid error) & ROCS-Grad-k (k=4, 8, 24) on Crystal & K=1
    print("\n=== Part 2b & 3: Crystal & K=1 Detailed Pose Metrics, Paired CIs, ROCS-Grad-k, 3-Stage Timing ===", flush=True)
    mogn_c, mogn_c_arr = eval_mogn_detailed_with_3stage_timing(mdl, lig_pack, test_pairs, test_R_rand, device, topk_se3=8, refine_steps=30)
    mogn_k1, mogn_k1_arr = eval_mogn_detailed_with_3stage_timing(mdl, lig_pack, etk_pairs, etk_R, device, q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, topk_se3=8, refine_steps=30)

    rocs_k = {}
    rocs24_c_arr = None; rocs24_k1_arr = None
    for k in (4, 8, 24):
        rc, rc_arr = eval_rocs_k_detailed(lig_pack, test_pairs, test_R_rand, device, k_starts=k, steps=30)
        rk1, rk1_arr = eval_rocs_k_detailed(lig_pack, etk_pairs, etk_R, device, k_starts=k, q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, steps=30)
        rocs_k[f"k{k}_crystal"] = rc
        rocs_k[f"k{k}_etkdg_k1"] = rk1
        if k == 24:
            rocs24_c_arr = rc_arr; rocs24_k1_arr = rk1_arr
        print(f"  [ROCS-Grad-{k:2d}] Cryst={rc['summary']['all_lt07']['t_combo']:.4f} (Rot={rc['summary']['all_lt07']['rot_med_deg']:.1f}deg, t_err={rc['trans_err_med_A']}A, {rc['ms_per_pair']}ms) | "
              f"K1={rk1['summary']['all_lt07']['t_combo']:.4f} (Rot={rk1['summary']['all_lt07']['rot_med_deg']:.1f}deg, t_err={rk1['trans_err_med_A']}A, {rk1['ms_per_pair']}ms)", flush=True)

    # Flexible K=10: ROCS-Grad-4 and ROCS-Grad-6 per conformer + MOGN K=10 per-pair arrays for paired CIs vs O3A & ROCS-24!
    print("\n=== Part 3b: Flexible K=10 ROCS-Grad-4/6 & Paired-Difference CIs vs O3A & ROCS-24 ===", flush=True)
    rk4_k10, _ = eval_rocs_k_k10(lig_pack, k10_pack, test_pairs, test_R_rand, device, k_starts=4, rocs_steps=35)
    rk6_k10, _ = eval_rocs_k_k10(lig_pack, k10_pack, test_pairs, test_R_rand, device, k_starts=6, rocs_steps=35)
    rocs_k["k4_flex_k10"] = rk4_k10
    rocs_k["k6_flex_k10"] = rk6_k10
    print(f"  [ROCS-Grad-4/conf K=10] All={rk4_k10['summary']['all_lt07']['t_combo']:.4f} Rot={rk4_k10['summary']['all_lt07']['rot_med_deg']:.1f}deg ({rk4_k10['ms_per_pair']}ms)", flush=True)
    print(f"  [ROCS-Grad-6/conf K=10] All={rk6_k10['summary']['all_lt07']['t_combo']:.4f} Rot={rk6_k10['summary']['all_lt07']['rot_med_deg']:.1f}deg ({rk6_k10['ms_per_pair']}ms)", flush=True)

    # Also compute MOGN K=10 per-pair arrays (with centroid err & 3-stage timing!) on seed 42
    from route_b_track1_se3_esp_mogn import evaluate_flexible_k10
    mogn_k10_sum, mogn_k10_arr = evaluate_flexible_k10(mdl, lig_pack, k10_pack, test_pairs, test_R_rand, device, topk_se3=6, refine_steps=25, batch_size=32)

    valid_set = set(k10_pack["valid_qids"])
    k10_pairs = [p for p in test_pairs if p["q_id"] in valid_set]
    o3a_k10_arr = bc["o3a_k10_arr"]
    rocs24_k10_arr = bc["gpu_k10_arr"]["rocs24_se3_k10"]

    paired_cis = {
        "crystal_mogn_minus_rocs24": {
            "combo_ens": paired_cluster_bootstrap_ci(test_pairs, mogn_c_arr["tco"], rocs24_c_arr["tco"], "cluster", "mean"),
            "combo_pfam": paired_cluster_bootstrap_ci(test_pairs, mogn_c_arr["tco"], rocs24_c_arr["tco"], "pfam_id", "mean"),
            "rotmed_ens": paired_cluster_bootstrap_ci(test_pairs, mogn_c_arr["rot"], rocs24_c_arr["rot"], "cluster", "median_diff"),
            "rotmed_pfam": paired_cluster_bootstrap_ci(test_pairs, mogn_c_arr["rot"], rocs24_c_arr["rot"], "pfam_id", "median_diff"),
        },
        "etkdg_k1_mogn_minus_rocs24": {
            "combo_ens": paired_cluster_bootstrap_ci(etk_pairs, mogn_k1_arr["tco"], rocs24_k1_arr["tco"], "cluster", "mean"),
            "combo_pfam": paired_cluster_bootstrap_ci(etk_pairs, mogn_k1_arr["tco"], rocs24_k1_arr["tco"], "pfam_id", "mean"),
            "rotmed_ens": paired_cluster_bootstrap_ci(etk_pairs, mogn_k1_arr["rot"], rocs24_k1_arr["rot"], "cluster", "median_diff"),
            "rotmed_pfam": paired_cluster_bootstrap_ci(etk_pairs, mogn_k1_arr["rot"], rocs24_k1_arr["rot"], "pfam_id", "median_diff"),
        },
        "flex_k10_mogn_minus_o3a": {
            "combo_ens": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["tco"], o3a_k10_arr["tco"], "cluster", "mean"),
            "combo_pfam": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["tco"], o3a_k10_arr["tco"], "pfam_id", "mean"),
            "rotmed_ens": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["rot"], o3a_k10_arr["rot"], "cluster", "median_diff"),
            "rotmed_pfam": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["rot"], o3a_k10_arr["rot"], "pfam_id", "median_diff"),
            "winrate_ens": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["tco"], o3a_k10_arr["tco"], "cluster", "win_rate"),
            "winrate_pfam": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["tco"], o3a_k10_arr["tco"], "pfam_id", "win_rate"),
        },
        "flex_k10_mogn_minus_rocs24": {
            "combo_ens": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["tco"], rocs24_k10_arr["tco"], "cluster", "mean"),
            "combo_pfam": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["tco"], rocs24_k10_arr["tco"], "pfam_id", "mean"),
            "rotmed_ens": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["rot"], rocs24_k10_arr["rot"], "cluster", "median_diff"),
            "rotmed_pfam": paired_cluster_bootstrap_ci(k10_pairs, mogn_k10_arr["rot"], rocs24_k10_arr["rot"], "pfam_id", "median_diff"),
        },
    }

    res["part2_mogn_detailed"] = {"crystal": mogn_c, "etkdg_k1": mogn_k1}
    res["part2_paired_cluster_bootstrap_cis"] = paired_cis
    res["part3_rocs_grad_k"] = rocs_k
    _save()
    print("  [MOGN 3-Stage Timing Cryst]", mogn_c["timing_breakdown_ms_per_pair"], flush=True)
    print("  [MOGN Centroid Err & Joint] Cryst:", mogn_c["trans_err_med_A"], "A /", mogn_c["joint_lt30_lt2A_pct"], "% | K1:", mogn_k1["trans_err_med_A"], "A /", mogn_k1["joint_lt30_lt2A_pct"], "%", flush=True)
    print("  [Paired CI K10 MOGN-O3A]", paired_cis["flex_k10_mogn_minus_o3a"], flush=True)
    print("  [Paired CI K10 MOGN-ROCS24]", paired_cis["flex_k10_mogn_minus_rocs24"], flush=True)

    # Part 4: Chiral classical baseline
    res["part4_chiral_classical_vs_mogn"] = run_part4_chiral_classical(db, lig_pack, mdl, device)
    _save()
    print(f"\n[DONE] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
