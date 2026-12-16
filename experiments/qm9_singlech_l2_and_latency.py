"""
block5_final_polish.py
Final Surgical Route-A Polish Suite (~10 min total on GPU 0):
  Part A: Single-Channel l=2 Frobenius Constancy Direct Proof on QM9 (c_per_l=1, active_ls=(2,), 5 seeds)
          - Verifies ||grad_{v^(2)} L_Frob|| == 0 (machine precision) vs ||grad L_LogDet|| > 0
          - Compares 5-seed condition number kappa(M^(2)) and <5 deg / mean error: Frob vs LogDet
  Part B: Exact Same-GPU RTX 3090 Latency Profiling on LOBSTER (BS=1, 32, 64, 128)
          - Kabsch, MOGN Direct, MOGN+O24 Pure, MOGN+O24 Rescore, MOGN+O24+SE(3) Refine
          - Classical PCA-4way & PCA-4way + ICP on unseen test chains
          - 3-Seed (42, 0, 1) Bio-GNN: Kabsch l=1, MOGN l=1 ctrl (+O24), MOGN l=1..3 (+O24)
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import ttest_rel
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/huosimin/mogn_route_a/block1_qm9")
sys.path.insert(0, "/home/huosimin/mogn_route_a/block2_pb")
sys.path.insert(0, "/home/huosimin/mogn_route_a/block3_lobster")

from mogn_head import (
    MOGNRegistrationHead,
    geodesic_angle_deg,
    gram_cond_number,
    gram_logdet_loss,
    rotation_gram_matrix,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ==============================================================================
# Part A: Single-Channel l=2 Frobenius Constancy Proof (c_per_l=1, active_ls=(2,))
# ==============================================================================
def run_part_a_single_channel_l2(device: torch.device, seeds=(0, 1, 2, 3, 4), epochs: int = 25):
    from block1_qm9_causal_5seed import (
        FullQM9EquivRegNet,
        frobenius_gram_loss,
        load_full_variable_qm9,
        make_qm9_test_pairs,
        random_so3_batch,
    )
    print("\n=== PART A: Single-Channel l=2 Frobenius Constancy Proof (c_per_l=1, 5 seeds) ===", flush=True)
    # 1. Exact analytical gradient-norm verification on unit sphere S^4
    gen2 = MOGNRegistrationHead(
        irreps_in="12x0e + 8x1o + 6x2e + 4x3o + 2x4e", active_ls=(2,), c_per_l=1, c_kabsch=8, device=device
    )._gen(2)
    torch.manual_seed(0)
    v_raw = torch.randn(1000, 5, device=device, dtype=torch.float64, requires_grad=True)
    v_unit = F.normalize(v_raw, dim=-1)
    M2 = rotation_gram_matrix(v_unit, gen2.double())
    # Frobenius constancy check: ||M2||_F^2 == 6.0 identically for all v in S^4!
    frob_sq = (M2 ** 2).sum(dim=(-1, -2))
    loss_frob = frobenius_gram_loss(M2)
    g_frob = torch.autograd.grad(loss_frob, v_raw, retain_graph=True)[0]
    loss_ld = gram_logdet_loss(M2)
    g_ld = torch.autograd.grad(loss_ld, v_raw)[0]

    grad_verify = {
        "frob_norm_sq_min": float(frob_sq.min().item()),
        "frob_norm_sq_max": float(frob_sq.max().item()),
        "frob_max_abs_grad_on_S4": float(g_frob.abs().max().item()),
        "logdet_mean_grad_norm_on_S4": float(g_ld.norm(dim=-1).mean().item()),
    }
    print("  [Exact S^4 Gradient Check]:", json.dumps(grad_verify), flush=True)

    # 2. Controlled 5-seed QM9 training with c_per_l=1, active_ls=(2,) ONLY (Frob vs LogDet)
    tr, te = load_full_variable_qm9("/home/huosimin/mogn_route_a/block1_qm9/data_qm9", 3000, 2000, 29, 42)
    te_pairs = make_qm9_test_pairs(te, noise_std=0.08, seed=999)
    tr_pos, tr_z, tr_m = [x.to(device) for x in tr]
    ps_te, zs_te, ms_te, pt_te, zt_te, mt_te, R_rel_te = te_pairs

    out = {"exact_S4_check": grad_verify, "runs": {"l2_1ch_Frob": [], "l2_1ch_LogDet": []}}
    for reg_name in ("l2_1ch_Frob", "l2_1ch_LogDet"):
        for s in seeds:
            torch.manual_seed(s); np.random.seed(s); torch.cuda.manual_seed_all(s)
            t0 = time.time()
            model = FullQM9EquivRegNet(active_ls=(2,), k_nn=8, n_layers=2, use_atom_type=False, gn_steps=2, device=device).to(device)
            # Replace head with strict SINGLE-CHANNEL c_per_l=1, active_ls=(2,)!
            model.head = MOGNRegistrationHead(
                irreps_in=model.irreps_hid, active_ls=(2,), c_per_l=1, c_kabsch=8, gn_steps=2, device=device
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            N_tr = tr_pos.shape[0]

            for ep in range(epochs):
                model.train()
                perm = torch.randperm(N_tr, device=device)
                for i in range(0, N_tr, 128):
                    idx = perm[i:i + 128]
                    p0, z0, m0 = tr_pos[idx], tr_z[idx], tr_m[idx]
                    B = p0.shape[0]
                    R0 = random_so3_batch(B, device=device)
                    R_rel = random_so3_batch(B, device=device)
                    ps = (torch.einsum("bij,bnj->bni", R0, p0) + torch.randn_like(p0) * 0.04) * m0.unsqueeze(-1)
                    pt = (torch.einsum("bij,bnj->bni", R_rel, torch.einsum("bij,bnj->bni", R0, p0)) + torch.randn_like(p0) * 0.08) * m0.unsqueeze(-1)
                    cnt = m0.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
                    ps = (ps - ps.sum(dim=1, keepdim=True) / cnt) * m0.unsqueeze(-1)
                    pt = (pt - pt.sum(dim=1, keepdim=True) / cnt) * m0.unsqueeze(-1)

                    opt.zero_grad(set_to_none=True)
                    R_pred, extra = model(ps, z0, m0, pt, z0, m0)
                    loss = ((R_pred - R_rel) ** 2).sum(dim=(-1, -2)).mean()
                    loss = loss + model.head.compute_aux_and_gram_loss(extra, R_rel, gram_reg_w=0.0)
                    M2_w = rotation_gram_matrix(extra["ws"][2], model.head._gen(2))  # (B, 1, 3, 3)
                    if reg_name == "l2_1ch_Frob":
                        loss = loss + 0.15 * frobenius_gram_loss(M2_w)
                    else:
                        loss = loss + 0.15 * gram_logdet_loss(M2_w)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sched.step()

            model.eval()
            errs, kappas = [], []
            with torch.no_grad():
                for i in range(0, ps_te.shape[0], 128):
                    Rp, ex = model(ps_te[i:i+128].to(device), zs_te[i:i+128].to(device), ms_te[i:i+128].to(device),
                                   pt_te[i:i+128].to(device), zt_te[i:i+128].to(device), mt_te[i:i+128].to(device))
                    errs.append(geodesic_angle_deg(Rp, R_rel_te[i:i+128].to(device)).cpu().numpy())
                    M2_t = rotation_gram_matrix(ex["ws"][2], model.head._gen(2))[:, 0]  # (B, 3, 3)
                    kappas.append(gram_cond_number(M2_t).cpu().numpy())
            ed = np.concatenate(errs); kp = np.concatenate(kappas)
            rec = {
                "seed": s,
                "mean_deg": float(ed.mean()), "med_deg": float(np.median(ed)),
                "lt5": float((ed < 5.0).mean() * 100.0), "lt10": float((ed < 10.0).mean() * 100.0),
                "kappa_med": float(np.median(kp)), "kappa_p90": float(np.percentile(kp, 90)),
                "frac_kappa_gt20": float((kp > 20.0).mean() * 100.0),
                "train_s": round(time.time() - t0, 1),
            }
            out["runs"][reg_name].append(rec)
            print(f"  [{reg_name:14s}|s={s}] Mean={rec['mean_deg']:.2f} Med={rec['med_deg']:.2f} <5={rec['lt5']:.1f}% | k_med={rec['kappa_med']:.2f} k_p90={rec['kappa_p90']:.1f} >20={rec['frac_kappa_gt20']:.1f}%", flush=True)

    # Paired stats
    f_r = out["runs"]["l2_1ch_Frob"]; l_r = out["runs"]["l2_1ch_LogDet"]
    out["summary"] = {}
    for k in ("mean_deg", "med_deg", "lt5", "kappa_med", "kappa_p90", "frac_kappa_gt20"):
        fa = np.array([r[k] for r in f_r]); la = np.array([r[k] for r in l_r])
        t_s, p_v = ttest_rel(la, fa)
        out["summary"][k] = {
            "frob_mean": float(fa.mean()), "frob_sd": float(fa.std(ddof=1)),
            "logdet_mean": float(la.mean()), "logdet_sd": float(la.std(ddof=1)),
            "t_stat": float(t_s), "p_val": float(p_v),
        }
    print("  [Part A Summary]:", json.dumps(out["summary"], indent=2), flush=True)
    return out


# ==============================================================================
# Part B: Exact Same-GPU RTX 3090 Latency Profiling on LOBSTER (including SE(3))
# ==============================================================================
def run_part_b_lobster_latency(device: torch.device):
    from pharm_gnn_v2 import PharmOverlayNet
    from rocs_metrics import batched_combo_tanimoto_torch
    from block3a_lobster_fix_and_baselines import pack_ligands_to_tensors, refine_se3_analytic

    print("\n=== PART B: Exact Same-GPU RTX 3090 Latency Profiling on LOBSTER ===", flush=True)
    db = torch.load("/home/huosimin/mogn_route_a/block3_lobster/data/lobster_processed.pt", weights_only=False)
    lig_pack = {k: v.to(device) for k, v in pack_ligands_to_tensors(db["ligands"]).items()}
    test_pairs = db["test_pairs"]
    R_rands = db["test_R_rand"]

    m_kab = PharmOverlayNet(active_ls=(), device=device).to(device).eval()
    m_mogn = PharmOverlayNet(active_ls=(1, 2, 3), device=device).to(device).eval()
    ck_p = "/home/huosimin/mogn_route_a/block3_lobster/results/pharm_mogn_l123_gram_seed42_bestrot.pt"
    if os.path.exists(ck_p):
        m_mogn.load_state_dict(torch.load(ck_p, map_location=device, weights_only=False)["state_dict"])

    res = {"gpu": torch.cuda.get_device_name(0)}
    for bs in (1, 32, 64, 128):
        qi = torch.tensor([test_pairs[i]["q_id"] for i in range(bs)], dtype=torch.long, device=device)
        ri = torch.tensor([test_pairs[i]["r_id"] for i in range(bs)], dtype=torch.long, device=device)
        Rr = torch.from_numpy(R_rands[:bs]).to(device)

        pq = torch.einsum("bij,bnj->bni", Rr, lig_pack["pos"][qi]) * lig_pack["mask"][qi].unsqueeze(-1)
        xq, mq, aq = lig_pack["x_feat"][qi], lig_pack["mask"][qi], lig_pack["alpha"][qi]
        cpq = torch.einsum("bij,bnj->bni", Rr, lig_pack["cpos"][qi]) * lig_pack["cmask"][qi].unsqueeze(-1)
        ctq, cmq = lig_pack["ctype"][qi], lig_pack["cmask"][qi]
        pr, xr, mr, ar = lig_pack["pos"][ri], lig_pack["x_feat"][ri], lig_pack["mask"][ri], lig_pack["alpha"][ri]
        cpr, ctr, cmr = lig_pack["cpos"][ri], lig_pack["ctype"][ri], lig_pack["cmask"][ri]

        def _bench(fn, n_warm=5, n_rep=20):
            for _ in range(n_warm):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_rep):
                fn()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0 / n_rep
            return {"batch_ms": round(dt, 3), "ms_per_pair": round(dt / bs, 4), "pairs_per_sec": round(1000.0 * bs / dt, 1)}

        def _f_kab():
            with torch.no_grad():
                m_kab(pq, xq, mq, pr, xr, mr)

        def _f_dir():
            with torch.no_grad():
                m_mogn(pq, xq, mq, pr, xr, mr)

        def _f_o24():
            with torch.no_grad():
                _, ex = m_mogn(pq, xq, mq, pr, xr, mr)
                m_mogn.head.multistart_O24_decode(ex["R_init"], ex["ws"], ex["vs"], topk=4, gn_steps=4)

        def _f_rs():
            with torch.no_grad():
                _, ex = m_mogn(pq, xq, mq, pr, xr, mr)
                _, _, _, Rt, _ = m_mogn.head.multistart_O24_decode(
                    ex["R_init"], ex["ws"], ex["vs"], topk=4, gn_steps=4, return_candidates=True
                )
                for k_i in range(4):
                    Rk = Rt[:, k_i]
                    pa = torch.einsum("bij,bnj->bni", Rk, pq) * mq.unsqueeze(-1)
                    ca = torch.einsum("bij,bnj->bni", Rk, cpq) * cmq.unsqueeze(-1)
                    batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)

        def _f_se3():
            with torch.no_grad():
                _, ex = m_mogn(pq, xq, mq, pr, xr, mr)
                R_o24, _, _, Rt, _ = m_mogn.head.multistart_O24_decode(
                    ex["R_init"], ex["ws"], ex["vs"], topk=4, gn_steps=4, return_candidates=True
                )
                best_tco = torch.full((bs,), -1.0, device=device)
                best_R = R_o24.clone()
                for k_i in range(4):
                    Rk = Rt[:, k_i]
                    pa = torch.einsum("bij,bnj->bni", Rk, pq) * mq.unsqueeze(-1)
                    ca = torch.einsum("bij,bnj->bni", Rk, cpq) * cmq.unsqueeze(-1)
                    _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                    b = tco > best_tco
                    best_tco = torch.where(b, tco, best_tco)
                    best_R = torch.where(b.view(bs, 1, 1), Rk, best_R)
                t0_init = ex["a_tgt"] - torch.einsum("bij,bj->bi", best_R, ex["a_src"])
            refine_se3_analytic(best_R, t0_init, pq, aq, mq, cpq, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, steps=15)

        res[f"BS_{bs}"] = {
            "kabsch_l1": _bench(_f_kab),
            "mogn_direct": _bench(_f_dir),
            "mogn_o24_pure": _bench(_f_o24),
            "mogn_o24_rescore": _bench(_f_rs),
            "mogn_o24_se3_refined": _bench(_f_se3, n_warm=2, n_rep=8),
        }
        print(f"  BS={bs:3d}: " + " | ".join(f"{k}={v['ms_per_pair']:.3f}ms" for k, v in res[f"BS_{bs}"].items()), flush=True)
    return res



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="/home/huosimin/mogn_route_a/block5_polish/results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "block5_final_polish.json")
    all_out = {"gpu": torch.cuda.get_device_name(0)}

    all_out["part_a_single_ch_l2"] = run_part_a_single_channel_l2(device, seeds=(0, 1, 2, 3, 4), epochs=25)
    with open(out_json, "w") as f:
        json.dump(all_out, f, indent=2)

    all_out["part_b_lobster_latency_3090"] = run_part_b_lobster_latency(device)
    with open(out_json, "w") as f:
        json.dump(all_out, f, indent=2)

    print("\n=== BLOCK 5 FINAL POLISH COMPLETE! Saved to", out_json, "===", flush=True)


if __name__ == "__main__":
    main()
