"""
jcim_v4_start_sweep.py
Unified, zero-training, monotonic start-budget sweep & synchronized timing benchmark on RTX 3090:
  - Identical script, identical GPU, identical batch size (BS=64 Crystal/K=1; BS=32 Flex K=10)
  - 5 warmup batches + explicit torch.cuda.synchronize() before every timed sweep
  - Strictly nested deterministic uniform O24 subsets for ROCS-Grad-k (zero 24-way peeking for k<24):
      k=1: {I}, k=2: {I, C2z}, k=4: Klein D2, k=6/8: greedy farthest-point in O24, k=24: full O24
  - 3-seed (42, 0, 1) SE(3)-ESP-MOGN top-k sweep (k in {1,2,4,8} Crystal/K1; {1,2,4,6}/conf Flex K10)
  - Full metrics: ComboTanimoto (All/Mod/Hard), RotMed (All/Hard), t_err (med/mean A),
    Joint <30 deg & <2 A (%), Total ms/pair, and MOGN 3-stage timing (GNN / O24 / SE3 refine).
"""
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch

sys.path.insert(0, "/home/huosimin/mogn_route_a/block3_lobster")
sys.path.insert(0, "/home/huosimin/mogn_route_a/route_b_se3_lobster")

from mogn_head import geodesic_angle_deg, get_octahedral_O24, svd_procrustes
from rocs_metrics import batched_combo_tanimoto_torch
from route_b_track1_se3_esp_mogn import (
    SE3ESPPharmOverlayNet,
    refine_se3_multicand,
    summarize_predictions,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SIGN_FLIPS_4 = np.array([
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
], dtype=np.float32)


def _pca_rh(pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    B = pos.shape[0]
    m = mask.unsqueeze(-1)
    cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu = (pos * m).sum(dim=1, keepdim=True) / cnt
    c = (pos - mu) * m
    cov = torch.einsum("bni,bnj->bij", c, c)
    evals, evecs = torch.linalg.eigh(cov.double())
    U = torch.flip(evecs, dims=[-1])
    det = torch.linalg.det(U)
    U = U.clone()
    U[det < 0, :, 2] *= -1.0
    return U.to(pos.dtype)


def build_nested_O24_subsets(device: torch.device):
    """
    Build strictly nested deterministic uniform subsets of O24:
      S1 = {I}
      S2 = {I, C2z}
      S4 = Klein D2 = {I, C2z, C2x, C2y}
      S6, S8 = greedy farthest-point expansion from S4 inside O24 (geodesic distance)
      S24 = full O24
    """
    O24_np = get_octahedral_O24(torch.device("cpu"), torch.float32).numpy()  # (24, 3, 3)

    def find_idx(target_mat):
        dists = [np.linalg.norm(O24_np[i] - target_mat) for i in range(24)]
        return int(np.argmin(dists))

    i_I = find_idx(np.diag([1.0, 1.0, 1.0]))
    i_C2z = find_idx(np.diag([-1.0, -1.0, 1.0]))
    i_C2x = find_idx(np.diag([1.0, -1.0, -1.0]))
    i_C2y = find_idx(np.diag([-1.0, 1.0, -1.0]))

    order = [i_I, i_C2z, i_C2x, i_C2y]

    # Geodesic distance matrix on O24
    gdist = np.zeros((24, 24), dtype=np.float64)
    for a in range(24):
        for b in range(24):
            tr = np.trace(O24_np[a].T @ O24_np[b])
            gdist[a, b] = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))

    while len(order) < 24:
        best_c, best_min_d = -1, -1.0
        for cand in range(24):
            if cand in order:
                continue
            md = min(gdist[cand, sel] for sel in order)
            if md > best_min_d + 1e-9:
                best_min_d = md
                best_c = cand
        order.append(best_c)

    O24_t = torch.tensor(O24_np, device=device, dtype=torch.float32)
    subsets = {}
    for k in (1, 2, 4, 6, 8, 24):
        idx = order[:k]
        subsets[k] = O24_t[idx]
        # Verify minimum pairwise angle
        if k > 1:
            sub_m = gdist[np.ix_(idx, idx)]
            min_ang = float(np.min(sub_m + np.eye(k) * 999.0))
        else:
            min_ang = 0.0
        print(f"  [Nested O24] k={k:2d}: idx={idx[:8]}{'...' if k>8 else ''} | min_pairwise_ang={min_ang:.1f}deg", flush=True)
    return subsets


def eval_rocs_grad_single(lig_pack, pairs, R_rands, device, O_sub, k_starts,
                          q_pack=None, etk_R_to_cryst=None, steps=30, batch_size=64, n_warmup=5):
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

    def run_batch(st, en):
        B = en - st
        qi = torch.from_numpy(q_ids[st:en]); ri = torch.from_numpy(r_ids[st:en])
        Rr = torch.from_numpy(R_rands[st:en]).to(device)
        pq0 = q_src["pos"][qi].to(device); mq = q_src["mask"][qi].to(device); aq = q_src["alpha"][qi].to(device)
        cpq0 = q_src["cpos"][qi].to(device); ctq = q_src["ctype"][qi].to(device); cmq = q_src["cmask"][qi].to(device)
        pr = lig_pack["pos"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)
        pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
        cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            Uq = _pca_rh(pq_in, mq); Ur = _pca_rh(pr, mr)
            R_4 = torch.stack([torch.einsum("bij,jk,blk->bil", Ur, flips[f_i], Uq) for f_i in range(4)], dim=1)
            # Identical PCA-4way anchor path for every k (strictly monotonic timing & nested O24 subsets; k=4 recovers all 4 PCA flips)
            p_tco = torch.full((B,), -1.0, device=device)
            p_R = R_4[:, 0].clone()
            for f_i in range(4):
                pa = torch.einsum("bij,bnj->bni", R_4[:, f_i], pq_in) * mq.unsqueeze(-1)
                ca = torch.einsum("bij,bnj->bni", R_4[:, f_i], cpq_in) * cmq.unsqueeze(-1)
                _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                bet = tco > p_tco
                p_tco = torch.where(bet, tco, p_tco)
                p_R = torch.where(bet.view(B, 1, 1), R_4[:, f_i], p_R)
            R0_k = torch.einsum("kij,bjm->bkim", O_sub, p_R)  # (B, k_starts, 3, 3)
            t0_k = torch.zeros((B, k_starts, 3), device=device)
        R_ref, t_ref, ts, tc, tco = refine_se3_multicand(
            R0_k, t0_k, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
            steps=steps, lr_rot=0.14, lr_trans=0.22
        )
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        return R_ref, t_ref, ts, tc, tco, dt, qi, ri

    # Warmup (5 batches)
    for wi in range(n_warmup):
        st_w = (wi * batch_size) % max(N - batch_size, 1)
        run_batch(st_w, min(N, st_w + batch_size))

    ts_l, tc_l, tco_l, rot_l, terr_l = [], [], [], [], []
    t_tot = 0.0
    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        R_ref, t_ref, ts, tc, tco, dt, qi, ri = run_batch(st, en)
        t_tot += dt
        with torch.no_grad():
            Rt = torch.from_numpy(R_true_all[st:en]).to(device)
            t_true = (lig_pack["centroid"][qi] - lig_pack["centroid"][ri]).to(device)
            rot = geodesic_angle_deg(R_ref, Rt)
            terr = torch.linalg.norm(t_ref - t_true, dim=-1)
            ts_l.append(ts.cpu().numpy()); tc_l.append(tc.cpu().numpy())
            tco_l.append(tco.cpu().numpy()); rot_l.append(rot.cpu().numpy()); terr_l.append(terr.cpu().numpy())

    ts = np.concatenate(ts_l); tc = np.concatenate(tc_l); tco = np.concatenate(tco_l)
    rot = np.where(has_Rt, np.concatenate(rot_l), np.nan)
    terr = np.concatenate(terr_l)
    joint = 100.0 * float(np.nanmean((rot < 30.0) & (terr < 2.0)))
    s = summarize_predictions(pairs, ts, tc, tco, rot, do_ci=False)
    return {
        "k_starts": k_starts,
        "all_combo": round(s["all_lt07"]["t_combo"], 4),
        "mod_combo": round(s["mod_lt04"]["t_combo"], 4),
        "hard_combo": round(s["hard_lt03"]["t_combo"], 4),
        "all_rot_med": round(s["all_lt07"]["rot_med_deg"], 2),
        "hard_rot_med": round(s["hard_lt03"]["rot_med_deg"], 2),
        "rot_lt30": round(s["all_lt07"]["rot_lt30"], 2),
        "trans_err_med_A": round(float(np.median(terr)), 3),
        "trans_err_mean_A": round(float(np.mean(terr)), 3),
        "joint_lt30_lt2A_pct": round(joint, 2),
        "ms_per_pair": round(1000.0 * t_tot / N, 3),
    }


def eval_rocs_grad_k10(lig_pack, k10_pack, pairs, R_rands, device, O_sub, k_starts,
                       steps=25, batch_size=32, n_warmup=5):
    valid_set = set(k10_pack["valid_qids"])
    sub_idx = [i for i, p in enumerate(pairs) if p["q_id"] in valid_set]
    sub_pairs = [pairs[i] for i in sub_idx]
    N = len(sub_pairs); K_conf = k10_pack["pos"].shape[1]
    q_ids = np.array([p["q_id"] for p in sub_pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in sub_pairs], dtype=np.int64)
    Rr_all = R_rands[sub_idx]
    flips = torch.tensor(SIGN_FLIPS_4, device=device, dtype=torch.float32)

    def run_conf_batch(st, en, record=True):
        B = en - st
        qi = torch.from_numpy(q_ids[st:en]); ri = torch.from_numpy(r_ids[st:en])
        Rr = torch.from_numpy(Rr_all[st:en]).to(device)
        pr = lig_pack["pos"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)
        t_true = (lig_pack["centroid"][qi] - lig_pack["centroid"][ri]).to(device)

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            Ur = _pca_rh(pr, mr)
        bt = torch.full((B,), -1.0, device=device)
        bts = torch.full((B,), -1.0, device=device)
        btc = torch.full((B,), -1.0, device=device)
        b_rot = np.full((B,), np.nan, dtype=np.float32)
        b_terr = np.full((B,), np.nan, dtype=np.float32)

        for ci in range(K_conf):
            cval = k10_pack["conf_valid"][qi, ci].numpy() > 0.5
            if not np.any(cval):
                continue
            pq0 = k10_pack["pos"][qi, ci].to(device); mq = k10_pack["mask"][qi, ci].to(device); aq = k10_pack["alpha"][qi, ci].to(device)
            cpq0 = k10_pack["cpos"][qi, ci].to(device); ctq = k10_pack["ctype"][qi, ci].to(device); cmq = k10_pack["cmask"][qi, ci].to(device)
            pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
            cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

            with torch.no_grad():
                Uq = _pca_rh(pq_in, mq)
                R_4 = torch.stack([torch.einsum("bij,jk,blk->bil", Ur, flips[f_i], Uq) for f_i in range(4)], dim=1)
                p_tco = torch.full((B,), -1.0, device=device)
                p_R = R_4[:, 0].clone()
                for f_i in range(4):
                    pa = torch.einsum("bij,bnj->bni", R_4[:, f_i], pq_in) * mq.unsqueeze(-1)
                    ca = torch.einsum("bij,bnj->bni", R_4[:, f_i], cpq_in) * cmq.unsqueeze(-1)
                    _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                    bet = tco > p_tco
                    p_tco = torch.where(bet, tco, p_tco)
                    p_R = torch.where(bet.view(B, 1, 1), R_4[:, f_i], p_R)
                R0_k = torch.einsum("kij,bjm->bkim", O_sub, p_R)
                t0_k = torch.zeros((B, k_starts, 3), device=device)

            R_ref, t_ref, ts_f, tc_f, tco_f = refine_se3_multicand(
                R0_k, t0_k, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
                steps=steps, lr_rot=0.14, lr_trans=0.22
            )
            if record:
                with torch.no_grad():
                    Rc2c = k10_pack["R_to_cryst"][qi, ci].to(device); h_rc = k10_pack["has_R_to_c"][qi, ci].numpy()
                    Rt = torch.matmul(Rc2c, Rr.transpose(-1, -2))
                    rot_f = geodesic_angle_deg(R_ref, Rt).cpu().numpy()
                    terr_f = torch.linalg.norm(t_ref - t_true, dim=-1).cpu().numpy()
                tco_np = tco_f.cpu().numpy(); bt_np = bt.cpu().numpy()
                cval_t = torch.from_numpy(cval).to(device)
                imp = cval_t & (tco_f > bt)
                bt = torch.where(imp, tco_f, bt)
                bts = torch.where(imp, ts_f, bts)
                btc = torch.where(imp, tc_f, btc)
                for b_i in range(B):
                    if cval[b_i] and tco_np[b_i] > bt_np[b_i]:
                        b_rot[b_i] = rot_f[b_i] if h_rc[b_i] else np.nan
                        b_terr[b_i] = terr_f[b_i]

        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        return bts.cpu().numpy(), btc.cpu().numpy(), bt.cpu().numpy(), b_rot, b_terr, dt

    for wi in range(n_warmup):
        st_w = (wi * batch_size) % max(N - batch_size, 1)
        run_conf_batch(st_w, min(N, st_w + batch_size), record=False)

    ts_l, tc_l, tco_l, rot_l, terr_l = [], [], [], [], []
    t_tot = 0.0
    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        ts_b, tc_b, tco_b, rot_b, terr_b, dt = run_conf_batch(st, en, record=True)
        t_tot += dt
        ts_l.append(ts_b); tc_l.append(tc_b); tco_l.append(tco_b); rot_l.append(rot_b); terr_l.append(terr_b)

    ts = np.concatenate(ts_l); tc = np.concatenate(tc_l); tco = np.concatenate(tco_l)
    rot = np.concatenate(rot_l); terr = np.concatenate(terr_l)
    joint = 100.0 * float(np.nanmean((rot < 30.0) & (terr < 2.0)))
    s = summarize_predictions(sub_pairs, ts, tc, tco, rot, do_ci=False)
    return {
        "k_starts_per_conf": k_starts,
        "all_combo": round(s["all_lt07"]["t_combo"], 4),
        "mod_combo": round(s["mod_lt04"]["t_combo"], 4),
        "hard_combo": round(s["hard_lt03"]["t_combo"], 4),
        "all_rot_med": round(s["all_lt07"]["rot_med_deg"], 2),
        "hard_rot_med": round(s["hard_lt03"]["rot_med_deg"], 2),
        "rot_lt30": round(s["all_lt07"]["rot_lt30"], 2),
        "trans_err_med_A": round(float(np.nanmedian(terr)), 3),
        "trans_err_mean_A": round(float(np.nanmean(terr)), 3),
        "joint_lt30_lt2A_pct": round(joint, 2),
        "ms_per_pair": round(1000.0 * t_tot / N, 2),
    }


def eval_mogn_single_sweep(mdl, lig_pack, pairs, R_rands, device, ks=(1, 2, 4, 8),
                           q_pack=None, etk_R_to_cryst=None, steps=30, batch_size=64, n_warmup=5, do_timing=True):
    """Evaluate MOGN across all k in ks simultaneously (shared GNN + O24 top-8 screen, exact per-k SE3 timing)."""
    mdl.eval()
    q_src = q_pack if q_pack is not None else lig_pack
    N = len(pairs); max_k = max(ks)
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

    def run_stage12(st, en):
        qi = torch.from_numpy(q_ids[st:en]); ri = torch.from_numpy(r_ids[st:en])
        Rr = torch.from_numpy(R_rands[st:en]).to(device)
        pq0 = q_src["pos"][qi].to(device); xq = q_src["x_feat"][qi].to(device); mq = q_src["mask"][qi].to(device); aq = q_src["alpha"][qi].to(device)
        cpq0 = q_src["cpos"][qi].to(device); ctq = q_src["ctype"][qi].to(device); cmq = q_src["cmask"][qi].to(device)
        pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)
        pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
        cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            gs = mdl.encoder(pq_in, xq[..., :mdl.in_scalar_dim], mq)
            gt = mdl.encoder(pr, xr[..., :mdl.in_scalar_dim], mr)
            k1s, ws = mdl.head.extract_descriptors(gs)
            k1t, vs = mdl.head.extract_descriptors(gt)
            a_src = mdl._compute_anchor(gs); a_tgt = mdl._compute_anchor(gt)
            R_init = svd_procrustes(torch.einsum("bci,bcj->bij", k1t, k1s))
        torch.cuda.synchronize(); t_enc = time.perf_counter() - t0

        torch.cuda.synchronize(); t1 = time.perf_counter()
        with torch.no_grad():
            _, _, _, R_top, _ = mdl.head.multistart_O24_decode(
                R_init, ws, vs, topk=max_k, gn_steps=4, return_candidates=True
            )
            t_top = a_tgt.unsqueeze(1) - torch.einsum("bkij,bj->bki", R_top, a_src)
        torch.cuda.synchronize(); t_o24 = time.perf_counter() - t1

        return (R_top, t_top, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, qi, ri, t_enc, t_o24)

    # Warmup 5 batches across all stages & every k
    if do_timing:
        for wi in range(n_warmup):
            st_w = (wi * batch_size) % max(N - batch_size, 1)
            pack = run_stage12(st_w, min(N, st_w + batch_size))
            R_top, t_top, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr = pack[:14]
            for k in ks:
                refine_se3_multicand(R_top[:, :k], t_top[:, :k], pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, steps=steps)
        torch.cuda.synchronize()

    buf = {k: {"ts": [], "tc": [], "tco": [], "rot": [], "terr": [], "t_ref": 0.0} for k in ks}
    t_enc_tot, t_o24_tot = 0.0, 0.0

    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        pack = run_stage12(st, en)
        R_top, t_top, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, qi, ri, dt_e, dt_o = pack
        t_enc_tot += dt_e; t_o24_tot += dt_o
        Rt = torch.from_numpy(R_true_all[st:en]).to(device)
        t_true = (lig_pack["centroid"][qi] - lig_pack["centroid"][ri]).to(device)

        for k in ks:
            torch.cuda.synchronize(); t2 = time.perf_counter()
            R_ref, t_ref, ts, tc, tco = refine_se3_multicand(
                R_top[:, :k], t_top[:, :k], pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, steps=steps
            )
            torch.cuda.synchronize(); buf[k]["t_ref"] += time.perf_counter() - t2
            with torch.no_grad():
                rot = geodesic_angle_deg(R_ref, Rt)
                terr = torch.linalg.norm(t_ref - t_true, dim=-1)
                buf[k]["ts"].append(ts.cpu().numpy()); buf[k]["tc"].append(tc.cpu().numpy())
                buf[k]["tco"].append(tco.cpu().numpy()); buf[k]["rot"].append(rot.cpu().numpy())
                buf[k]["terr"].append(terr.cpu().numpy())

    out = {}
    gnn_ms = round(1000.0 * t_enc_tot / N, 3)
    o24_ms = round(1000.0 * t_o24_tot / N, 3)
    for k in ks:
        ts = np.concatenate(buf[k]["ts"]); tc = np.concatenate(buf[k]["tc"]); tco = np.concatenate(buf[k]["tco"])
        rot = np.where(has_Rt, np.concatenate(buf[k]["rot"]), np.nan)
        terr = np.concatenate(buf[k]["terr"])
        joint = 100.0 * float(np.nanmean((rot < 30.0) & (terr < 2.0)))
        s = summarize_predictions(pairs, ts, tc, tco, rot, do_ci=False)
        ref_ms = round(1000.0 * buf[k]["t_ref"] / N, 3)
        out[str(k)] = {
            "k_starts": k,
            "all_combo": round(s["all_lt07"]["t_combo"], 4),
            "mod_combo": round(s["mod_lt04"]["t_combo"], 4),
            "hard_combo": round(s["hard_lt03"]["t_combo"], 4),
            "all_rot_med": round(s["all_lt07"]["rot_med_deg"], 2),
            "hard_rot_med": round(s["hard_lt03"]["rot_med_deg"], 2),
            "rot_lt30": round(s["all_lt07"]["rot_lt30"], 2),
            "trans_err_med_A": round(float(np.median(terr)), 3),
            "trans_err_mean_A": round(float(np.mean(terr)), 3),
            "joint_lt30_lt2A_pct": round(joint, 2),
            "timing_ms": {
                "gnn_encode_ms": gnn_ms,
                "o24_screen_ms": o24_ms,
                "se3_refine_ms": ref_ms,
                "total_ms": round(gnn_ms + o24_ms + ref_ms, 3),
            },
        }
    return out


def eval_mogn_k10_sweep(mdl, lig_pack, k10_pack, pairs, R_rands, device, ks=(1, 2, 4, 6),
                        steps=25, batch_size=32, n_warmup=5, do_timing=True):
    mdl.eval()
    valid_set = set(k10_pack["valid_qids"])
    sub_idx = [i for i, p in enumerate(pairs) if p["q_id"] in valid_set]
    sub_pairs = [pairs[i] for i in sub_idx]
    N = len(sub_pairs); K_conf = k10_pack["pos"].shape[1]; max_k = max(ks)
    q_ids = np.array([p["q_id"] for p in sub_pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in sub_pairs], dtype=np.int64)
    Rr_all = R_rands[sub_idx]

    if do_timing:
        for wi in range(n_warmup):
            st_w = (wi * batch_size) % max(N - batch_size, 1)
            en_w = min(N, st_w + batch_size)
            qi = torch.from_numpy(q_ids[st_w:en_w]); ri = torch.from_numpy(r_ids[st_w:en_w])
            Rr = torch.from_numpy(Rr_all[st_w:en_w]).to(device)
            pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device); mr = lig_pack["mask"][ri].to(device)
            ar = lig_pack["alpha"][ri].to(device); cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)
            with torch.no_grad():
                gt = mdl.encoder(pr, xr[..., :mdl.in_scalar_dim], mr)
                k1t, vs = mdl.head.extract_descriptors(gt); at = mdl._compute_anchor(gt)
                pq0 = k10_pack["pos"][qi, 0].to(device); xq = k10_pack["x_feat"][qi, 0].to(device); mq = k10_pack["mask"][qi, 0].to(device)
                aq = k10_pack["alpha"][qi, 0].to(device); cpq0 = k10_pack["cpos"][qi, 0].to(device); ctq = k10_pack["ctype"][qi, 0].to(device); cmq = k10_pack["cmask"][qi, 0].to(device)
                pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
                cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)
                gs = mdl.encoder(pq_in, xq[..., :mdl.in_scalar_dim], mq)
                k1s, ws = mdl.head.extract_descriptors(gs); a_s = mdl._compute_anchor(gs)
                R_init = svd_procrustes(torch.einsum("bci,bcj->bij", k1t, k1s))
                _, _, _, R_top, _ = mdl.head.multistart_O24_decode(R_init, ws, vs, topk=max_k, gn_steps=4, return_candidates=True)
                t_top = at.unsqueeze(1) - torch.einsum("bkij,bj->bki", R_top, a_s)
            for k in ks:
                refine_se3_multicand(R_top[:, :k], t_top[:, :k], pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, steps=steps)
        torch.cuda.synchronize()

    best = {k: {"ts": np.full((N,), -1.0, np.float32), "tc": np.full((N,), -1.0, np.float32),
                "tco": np.full((N,), -1.0, np.float32), "rot": np.full((N,), np.nan, np.float32),
                "terr": np.full((N,), np.nan, np.float32), "t_ref": 0.0} for k in ks}
    t_enc_tot, t_o24_tot = 0.0, 0.0

    for st in range(0, N, batch_size):
        en = min(N, st + batch_size); B = en - st
        qi = torch.from_numpy(q_ids[st:en]); ri = torch.from_numpy(r_ids[st:en])
        Rr = torch.from_numpy(Rr_all[st:en]).to(device)
        pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device); mr = lig_pack["mask"][ri].to(device)
        ar = lig_pack["alpha"][ri].to(device); cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)
        t_true = (lig_pack["centroid"][qi] - lig_pack["centroid"][ri]).to(device)

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            gt = mdl.encoder(pr, xr[..., :mdl.in_scalar_dim], mr)
            k1t, vs = mdl.head.extract_descriptors(gt); at = mdl._compute_anchor(gt)
        torch.cuda.synchronize(); t_enc_tot += time.perf_counter() - t0

        for ci in range(K_conf):
            cval = k10_pack["conf_valid"][qi, ci].numpy() > 0.5
            if not np.any(cval):
                continue
            pq0 = k10_pack["pos"][qi, ci].to(device); xq = k10_pack["x_feat"][qi, ci].to(device); mq = k10_pack["mask"][qi, ci].to(device)
            aq = k10_pack["alpha"][qi, ci].to(device); cpq0 = k10_pack["cpos"][qi, ci].to(device); ctq = k10_pack["ctype"][qi, ci].to(device); cmq = k10_pack["cmask"][qi, ci].to(device)
            pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
            cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)
            Rc2c = k10_pack["R_to_cryst"][qi, ci].to(device); h_rc = k10_pack["has_R_to_c"][qi, ci].numpy()
            Rt = torch.matmul(Rc2c, Rr.transpose(-1, -2))

            torch.cuda.synchronize(); t1 = time.perf_counter()
            with torch.no_grad():
                gs = mdl.encoder(pq_in, xq[..., :mdl.in_scalar_dim], mq)
                k1s, ws = mdl.head.extract_descriptors(gs); a_s = mdl._compute_anchor(gs)
                R_init = svd_procrustes(torch.einsum("bci,bcj->bij", k1t, k1s))
            torch.cuda.synchronize(); t_enc_tot += time.perf_counter() - t1

            torch.cuda.synchronize(); t2 = time.perf_counter()
            with torch.no_grad():
                _, _, _, R_top, _ = mdl.head.multistart_O24_decode(
                    R_init, ws, vs, topk=max_k, gn_steps=4, return_candidates=True
                )
                t_top = at.unsqueeze(1) - torch.einsum("bkij,bj->bki", R_top, a_s)
            torch.cuda.synchronize(); t_o24_tot += time.perf_counter() - t2

            for k in ks:
                torch.cuda.synchronize(); t3 = time.perf_counter()
                R_ref, t_ref, ts_f, tc_f, tco_f = refine_se3_multicand(
                    R_top[:, :k], t_top[:, :k], pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, steps=steps
                )
                torch.cuda.synchronize(); best[k]["t_ref"] += time.perf_counter() - t3
                with torch.no_grad():
                    rot_f = geodesic_angle_deg(R_ref, Rt).cpu().numpy()
                    terr_f = torch.linalg.norm(t_ref - t_true, dim=-1).cpu().numpy()
                ts_np, tc_np, tco_np = ts_f.cpu().numpy(), tc_f.cpu().numpy(), tco_f.cpu().numpy()
                bk = best[k]
                for b_i in range(B):
                    if not cval[b_i]:
                        continue
                    g_i = st + b_i
                    if tco_np[b_i] > bk["tco"][g_i]:
                        bk["tco"][g_i] = tco_np[b_i]; bk["ts"][g_i] = ts_np[b_i]; bk["tc"][g_i] = tc_np[b_i]
                        bk["rot"][g_i] = rot_f[b_i] if h_rc[b_i] else np.nan
                        bk["terr"][g_i] = terr_f[b_i]

    out = {}
    gnn_ms = round(1000.0 * t_enc_tot / N, 2)
    o24_ms = round(1000.0 * t_o24_tot / N, 2)
    for k in ks:
        bk = best[k]
        joint = 100.0 * float(np.nanmean((bk["rot"] < 30.0) & (bk["terr"] < 2.0)))
        s = summarize_predictions(sub_pairs, bk["ts"], bk["tc"], bk["tco"], bk["rot"], do_ci=False)
        ref_ms = round(1000.0 * bk["t_ref"] / N, 2)
        out[str(k)] = {
            "k_starts_per_conf": k,
            "all_combo": round(s["all_lt07"]["t_combo"], 4),
            "mod_combo": round(s["mod_lt04"]["t_combo"], 4),
            "hard_combo": round(s["hard_lt03"]["t_combo"], 4),
            "all_rot_med": round(s["all_lt07"]["rot_med_deg"], 2),
            "hard_rot_med": round(s["hard_lt03"]["rot_med_deg"], 2),
            "rot_lt30": round(s["all_lt07"]["rot_lt30"], 2),
            "trans_err_med_A": round(float(np.nanmedian(bk["terr"])), 3),
            "trans_err_mean_A": round(float(np.nanmean(bk["terr"])), 3),
            "joint_lt30_lt2A_pct": round(joint, 2),
            "timing_ms": {
                "gnn_encode_ms": gnn_ms,
                "o24_screen_ms": o24_ms,
                "se3_refine_ms": ref_ms,
                "total_ms": round(gnn_ms + o24_ms + ref_ms, 2),
            },
        }
    return out


def agg_3seed(per_seed_dict, ks):
    agg = {}
    for k in ks:
        sk = str(k)
        vals = [per_seed_dict[sd][sk] for sd in per_seed_dict]
        entry = {"k": k}
        for m in ("all_combo", "mod_combo", "hard_combo", "all_rot_med", "hard_rot_med",
                  "rot_lt30", "trans_err_med_A", "trans_err_mean_A", "joint_lt30_lt2A_pct"):
            arr = np.array([v[m] for v in vals], dtype=float)
            entry[m] = {"mean": round(float(arr.mean()), 4 if "combo" in m else 3 if "err" in m else 2),
                        "std": round(float(arr.std(ddof=1)), 4 if "combo" in m else 3 if "err" in m else 2)}
        # Timing from seed 42 (canonical warmed timing)
        entry["timing_ms"] = per_seed_dict["42"][sk]["timing_ms"]
        agg[sk] = entry
    return agg


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_json = "/home/huosimin/mogn_route_a/jcim_v3_final/jcim_v4_start_sweep_results.json"
    print(f"[START V4 START SWEEP] Device: {torch.cuda.get_device_name(0)}", flush=True)

    db = torch.load("/home/huosimin/mogn_route_a/block3_lobster/data/lobster_processed.pt", weights_only=False)
    lig_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_cryst_phys_esp.pt", weights_only=False)
    etk_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_etk_k1_phys_esp.pt", weights_only=False)
    k10_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_etkdg_k10.pt", weights_only=False)

    test_pairs = db["test_pairs"]; test_R_rand = db["test_R_rand"]; etkdg_map = db["etkdg_ligands"]
    etk_pairs, etk_R, etk_R_to_cryst = [], [], {}
    for i, p in enumerate(test_pairs):
        qid = p["q_id"]
        if qid in etkdg_map:
            etk_pairs.append(p); etk_R.append(test_R_rand[i])
            if qid not in etk_R_to_cryst:
                etk_R_to_cryst[qid] = etkdg_map[qid].get("R_etk_to_cryst", None)
    etk_R = np.stack(etk_R, axis=0)

    O_subs = build_nested_O24_subsets(device)
    res = {
        "device": torch.cuda.get_device_name(0),
        "protocol": "Unified script, BS=64 (Crystal/K1), BS=32 (Flex K10), 5 warmup batches, explicit torch.cuda.synchronize(), strictly nested uniform O24 subsets",
        "rocs_grad": {"crystal": {}, "etkdg_k1": {}, "flex_k10": {}},
        "mogn_3seed": {"crystal": {"per_seed": {}}, "etkdg_k1": {"per_seed": {}}, "flex_k10": {"per_seed": {}}},
    }

    def save():
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)

    # 1. ROCS-Grad-k Crystal & K=1 (k in {1, 2, 4, 8, 24}, BS=64)
    print("\n=== 1. ROCS-Grad-k Bound Crystal & ETKDG K=1 (BS=64, 5 warmup) ===", flush=True)
    for k in (1, 2, 4, 8, 24):
        rc = eval_rocs_grad_single(lig_pack, test_pairs, test_R_rand, device, O_subs[k], k, steps=30, batch_size=64, n_warmup=5)
        re = eval_rocs_grad_single(lig_pack, etk_pairs, etk_R, device, O_subs[k], k, q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, steps=30, batch_size=64, n_warmup=5)
        res["rocs_grad"]["crystal"][str(k)] = rc
        res["rocs_grad"]["etkdg_k1"][str(k)] = re
        save()
        print(f"  [ROCS-Grad-{k:2d}] Cryst: {rc['all_combo']:.4f} (H:{rc['hard_combo']:.4f}, Rot:{rc['all_rot_med']:.1f}deg, t:{rc['trans_err_med_A']:.3f}A, J:{rc['joint_lt30_lt2A_pct']:.1f}%, {rc['ms_per_pair']:.3f}ms) | "
              f"K1: {re['all_combo']:.4f} (Rot:{re['all_rot_med']:.1f}deg, J:{re['joint_lt30_lt2A_pct']:.1f}%, {re['ms_per_pair']:.3f}ms)", flush=True)

    # 2. MOGN 3-seed Crystal & K=1 (k in {1, 2, 4, 8}, BS=64)
    print("\n=== 2. SE(3)-ESP-MOGN 3-Seed Bound Crystal & ETKDG K=1 (BS=64, 5 warmup) ===", flush=True)
    for sd in (42, 0, 1):
        ckpt = torch.load(f"/home/huosimin/mogn_route_a/route_b_se3_lobster/results/B1_Full_SE3_ESP_IFT_seed{sd}.pt", map_location=device, weights_only=False)
        mdl = SE3ESPPharmOverlayNet(in_scalar_dim=28, active_ls=(1, 2, 3), c_per_l=12, c_kabsch=16,
                                    use_implicit_ift=True, ift_fwd_steps=5, use_esp_head=True, dropout=0.12, device=device).to(device)
        mdl.load_state_dict(ckpt["state_dict"]); mdl.eval()
        mc = eval_mogn_single_sweep(mdl, lig_pack, test_pairs, test_R_rand, device, ks=(1, 2, 4, 8), steps=30, batch_size=64, n_warmup=5, do_timing=(sd == 42))
        me = eval_mogn_single_sweep(mdl, lig_pack, etk_pairs, etk_R, device, ks=(1, 2, 4, 8), q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, steps=30, batch_size=64, n_warmup=5, do_timing=(sd == 42))
        res["mogn_3seed"]["crystal"]["per_seed"][str(sd)] = mc
        res["mogn_3seed"]["etkdg_k1"]["per_seed"][str(sd)] = me
        save()
        for k in (1, 2, 4, 8):
            c = mc[str(k)]; e = me[str(k)]
            print(f"  [MOGN s={sd} k={k}] Cryst: {c['all_combo']:.4f} (Rot:{c['all_rot_med']:.1f}deg, J:{c['joint_lt30_lt2A_pct']:.1f}%, {c['timing_ms']['total_ms']:.3f}ms) | "
                  f"K1: {e['all_combo']:.4f} (Rot:{e['all_rot_med']:.1f}deg, J:{e['joint_lt30_lt2A_pct']:.1f}%, {e['timing_ms']['total_ms']:.3f}ms)", flush=True)

    res["mogn_3seed"]["crystal"]["summary"] = agg_3seed(res["mogn_3seed"]["crystal"]["per_seed"], (1, 2, 4, 8))
    res["mogn_3seed"]["etkdg_k1"]["summary"] = agg_3seed(res["mogn_3seed"]["etkdg_k1"]["per_seed"], (1, 2, 4, 8))
    save()

    # 3. ROCS-Grad-k Flex K=10 (k in {1, 2, 4, 6, 24}/conf, BS=32)
    print("\n=== 3. ROCS-Grad-k Flexible K=10 (BS=32, 5 warmup) ===", flush=True)
    for k in (1, 2, 4, 6, 24):
        rk = eval_rocs_grad_k10(lig_pack, k10_pack, test_pairs, test_R_rand, device, O_subs[k], k, steps=25, batch_size=32, n_warmup=5)
        res["rocs_grad"]["flex_k10"][str(k)] = rk
        save()
        print(f"  [ROCS-Grad-{k:2d}/conf K10] All={rk['all_combo']:.4f} Hard={rk['hard_combo']:.4f} Rot={rk['all_rot_med']:.1f}deg t={rk['trans_err_med_A']:.3f}A J={rk['joint_lt30_lt2A_pct']:.1f}% ({rk['ms_per_pair']:.2f}ms)", flush=True)

    # 4. MOGN 3-seed Flex K=10 (k in {1, 2, 4, 6}/conf, BS=32)
    print("\n=== 4. SE(3)-ESP-MOGN 3-Seed Flexible K=10 (BS=32, 5 warmup) ===", flush=True)
    for sd in (42, 0, 1):
        ckpt = torch.load(f"/home/huosimin/mogn_route_a/route_b_se3_lobster/results/B1_Full_SE3_ESP_IFT_seed{sd}.pt", map_location=device, weights_only=False)
        mdl = SE3ESPPharmOverlayNet(in_scalar_dim=28, active_ls=(1, 2, 3), c_per_l=12, c_kabsch=16,
                                    use_implicit_ift=True, ift_fwd_steps=5, use_esp_head=True, dropout=0.12, device=device).to(device)
        mdl.load_state_dict(ckpt["state_dict"]); mdl.eval()
        mk = eval_mogn_k10_sweep(mdl, lig_pack, k10_pack, test_pairs, test_R_rand, device, ks=(1, 2, 4, 6), steps=25, batch_size=32, n_warmup=5, do_timing=(sd == 42))
        res["mogn_3seed"]["flex_k10"]["per_seed"][str(sd)] = mk
        save()
        for k in (1, 2, 4, 6):
            v = mk[str(k)]
            print(f"  [MOGN s={sd} k={k}/conf K10] All={v['all_combo']:.4f} Hard={v['hard_combo']:.4f} Rot={v['all_rot_med']:.1f}deg t={v['trans_err_med_A']:.3f}A J={v['joint_lt30_lt2A_pct']:.1f}% ({v['timing_ms']['total_ms']:.2f}ms)", flush=True)

    res["mogn_3seed"]["flex_k10"]["summary"] = agg_3seed(res["mogn_3seed"]["flex_k10"]["per_seed"], (1, 2, 4, 6))
    save()
    print(f"\n[DONE V4 START SWEEP] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
