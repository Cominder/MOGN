"""
run_fair_rocs24_crystal_k1.py
Runs the 100% fair, so3_exp_smooth-fixed ROCS-Grad-24 SE(3) (all 24 PCA-anchored octahedral starts
optimized in SE(3) with exact Grant-Pickup Gaussian overlap) on Crystal (2,000 pairs) and ETKDG-K1 (2,000 pairs),
with exact RTX 3090 latency and 132-ensemble cluster bootstrap 95% CIs, for apples-to-apples comparison
with Route-B SE(3)-ESP-Implicit-MOGN!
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
from mogn_head import geodesic_angle_deg, get_octahedral_O24
from rocs_metrics import SIGN_FLIPS_4, batched_combo_tanimoto_torch
from route_b_track1_se3_esp_mogn import refine_se3_multicand, summarize_predictions

torch.backends.cuda.matmul.allow_tf32 = True


def _pca_rh(pos, mask):
    cnt = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
    p0 = (pos - (pos * mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / cnt) * mask.unsqueeze(-1)
    cov = torch.einsum("bni,bnj->bij", p0, p0) / cnt.squeeze(-1).unsqueeze(-1)
    _, U = torch.linalg.eigh(cov.double())
    U = torch.flip(U, dims=[-1]).clone()
    det = torch.linalg.det(U)
    U[det < 0, :, 2] *= -1.0
    return U.float()


def eval_rocs24_smooth(lig_pack, pairs, R_rands, device, q_pack=None, etk_R_to_cryst=None, steps=30, batch_size=32):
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
    ts_l, tc_l, tco_l, rot_l = [], [], [], []
    t_tot = 0.0

    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        B = en - st
        qi = torch.from_numpy(q_ids[st:en]); ri = torch.from_numpy(r_ids[st:en])
        Rr = torch.from_numpy(R_rands[st:en]).to(device)
        Rt = torch.from_numpy(R_true_all[st:en]).to(device)

        pq0 = q_src["pos"][qi].to(device); mq = q_src["mask"][qi].to(device); aq = q_src["alpha"][qi].to(device)
        cpq0 = q_src["cpos"][qi].to(device); ctq = q_src["ctype"][qi].to(device); cmq = q_src["cmask"][qi].to(device)
        pr = lig_pack["pos"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)

        pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
        cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            Uq = _pca_rh(pq_in, mq); Ur = _pca_rh(pr, mr)
            p_tco = torch.full((B,), -1.0, device=device)
            p_R = torch.eye(3, device=device).unsqueeze(0).expand(B, 3, 3).clone()
            for f_i in range(4):
                Rf = torch.einsum("bij,jk,blk->bil", Ur, flips[f_i], Uq)
                pa = torch.einsum("bij,bnj->bni", Rf, pq_in) * mq.unsqueeze(-1)
                ca = torch.einsum("bij,bnj->bni", Rf, cpq_in) * cmq.unsqueeze(-1)
                _, _, tco = batched_combo_tanimoto_torch(pa, aq, mq, ca, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                bet = tco > p_tco
                p_tco = torch.where(bet, tco, p_tco)
                p_R = torch.where(bet.view(B, 1, 1), Rf, p_R)
            R0_24 = torch.einsum("kij,bjm->bkim", O24, p_R)
            t0_24 = torch.zeros((B, 24, 3), device=device)

        R_ref, _, ts, tc, tco = refine_se3_multicand(
            R0_24, t0_24, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr,
            steps=steps, lr_rot=0.14, lr_trans=0.22
        )
        torch.cuda.synchronize(); t_tot += time.perf_counter() - t0
        with torch.no_grad():
            rot = geodesic_angle_deg(R_ref, Rt)
            ts_l.append(ts.cpu().numpy()); tc_l.append(tc.cpu().numpy())
            tco_l.append(tco.cpu().numpy()); rot_l.append(rot.cpu().numpy())

    ts = np.concatenate(ts_l); tc = np.concatenate(tc_l); tco = np.concatenate(tco_l)
    rot = np.where(has_Rt, np.concatenate(rot_l), np.nan)
    return {
        "summary": summarize_predictions(pairs, ts, tc, tco, rot, do_ci=True),
        "ms_per_pair": round(1000.0 * t_tot / max(N, 1), 3),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db = torch.load("/home/huosimin/mogn_route_a/block3_lobster/data/lobster_processed.pt", weights_only=False)
    lig_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_cryst_phys_esp.pt", weights_only=False)
    etk_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_etk_k1_phys_esp.pt", weights_only=False)
    test_pairs = db["test_pairs"]; test_R_rand = db["test_R_rand"]; etkdg_map = db["etkdg_ligands"]

    etk_pairs, etk_R, etk_R_to_cryst = [], [], {}
    for i, p in enumerate(test_pairs):
        qid = p["q_id"]
        if qid in etkdg_map:
            etk_pairs.append(p); etk_R.append(test_R_rand[i])
            if qid not in etk_R_to_cryst:
                etk_R_to_cryst[qid] = etkdg_map[qid].get("R_etk_to_cryst", None)
    etk_R = np.stack(etk_R, axis=0)

    out = {"device": torch.cuda.get_device_name(0)}
    out["crystal_rocs24_smooth_se3"] = eval_rocs24_smooth(lig_pack, test_pairs, test_R_rand, device, steps=30)
    sc = out["crystal_rocs24_smooth_se3"]["summary"]
    print(f"[Fair ROCS24-SE3 Crystal] All={sc['all_lt07']['t_combo']:.4f} Hard={sc['hard_lt03']['t_combo']:.4f} "
          f"RotMed={sc['all_lt07']['rot_med_deg']:.1f}deg <30={sc['all_lt07']['rot_lt30']:.1f}% ({out['crystal_rocs24_smooth_se3']['ms_per_pair']}ms)", flush=True)

    out["etkdg_k1_rocs24_smooth_se3"] = eval_rocs24_smooth(lig_pack, etk_pairs, etk_R, device, q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, steps=30)
    se = out["etkdg_k1_rocs24_smooth_se3"]["summary"]
    print(f"[Fair ROCS24-SE3 ETK-K1 ] All={se['all_lt07']['t_combo']:.4f} Hard={se['hard_lt03']['t_combo']:.4f} "
          f"RotMed={se['all_lt07']['rot_med_deg']:.1f}deg <30={se['all_lt07']['rot_lt30']:.1f}% ({out['etkdg_k1_rocs24_smooth_se3']['ms_per_pair']}ms)", flush=True)

    out_p = "/home/huosimin/mogn_route_a/route_b_se3_lobster/results/fair_rocs24_crystal_k1.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
