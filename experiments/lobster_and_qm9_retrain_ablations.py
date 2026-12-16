"""
jcim_v3_retrain_ablations.py
GPT & Claude consensus retraining ablations (saves JSON progressively after EVERY seed!):
  Part A (~12 min): QM9 5-Seed Kabsch (l=1) + l=1..4 Multi-Order Cosine Auxiliary Supervision
                    (identical 2L lmax=4 backbone, 0.25 cosine aux on l=1..4 during training,
                     strictly Kabsch l=1 decoding at inference; 5 seeds 0..4, 25 epochs)
  Part B (~1.5 hr): LOBSTER Full-Config SE(3)-ESP-Kabsch (l=1) (3 seeds: 42, 0, 1, 20 epochs)
                    (identical 28D + 4-6 A Coulomb proxy + equivariant anchor + conf aug +
                     differentiable ComboTanimoto loss; ONLY switches rotation head to Kabsch l=1;
                     evaluated on Pure Neural & +Smooth SE(3) across Crystal, K=1, Flex K=10)
  Part C (~1.8 hr): LOBSTER Table 2 Intermediate Ablations (B1_A1_implicit_ift & B1_A2_plus_esp_phys)
                    seeds 0 & 1 (completing 3-seed mean +/- s.d. for every row of Table 2!)
"""
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3

sys.path.insert(0, "/home/huosimin/mogn_route_a/block1_qm9")
sys.path.insert(0, "/home/huosimin/mogn_route_a/block3_lobster")
sys.path.insert(0, "/home/huosimin/mogn_route_a/route_b_se3_lobster")

from mogn_head import (
    geodesic_angle_deg,
    get_octahedral_O24,
    svd_procrustes,
    wigner_D_gpu,
    build_exact_so3_generators,
)
from block1_qm9_causal_5seed import (
    FullQM9EquivRegNet,
    load_full_variable_qm9,
    make_qm9_test_pairs,
    random_so3_batch as qm9_random_so3,
)
from rocs_metrics import batched_combo_tanimoto_torch
from route_b_track1_se3_esp_mogn import (
    SE3ESPPharmOverlayNet,
    _precompute_self_overlaps,
    apply_conformational_aug,
    compute_esp_loss,
    differentiable_combo_tanimoto,
    evaluate_single_conf,
    random_so3_batch,
    refine_se3_multicand,
    sample_balanced_epoch_pairs,
    summarize_predictions,
    train_b1_model,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# PART A: QM9 5-Seed Kabsch (l=1) + l=1..4 Multi-Order Cosine Aux Supervision
# ==============================================================================
class KabschWithMultiOrderAuxHead(nn.Module):
    """
    Trains an auxiliary linear readout on l=1..4 with identical 0.25 cosine descriptor supervision
    as MOGN (l=1..4), but decodes rotation strictly via Kabsch (l=1) SVD at train and test time!
    """
    def __init__(self, irreps_in: o3.Irreps, c_kabsch: int = 8, c_per_l: int = 8, device: torch.device = None):
        super().__init__()
        self.active_ls = (1, 2, 3, 4)
        self.c_kabsch = c_kabsch
        self.c_per_l = c_per_l
        self.readout_kabsch = o3.Linear(irreps_in, o3.Irreps(f"{c_kabsch}x1o"))
        terms = [f"{c_per_l}x{l}{'e' if l % 2 == 0 else 'o'}" for l in self.active_ls]
        self.readout_mo_aux = o3.Linear(irreps_in, o3.Irreps(" + ".join(terms)))
        gens = build_exact_so3_generators(4, device=device)
        for l, g in gens.items():
            self.register_buffer(f"gen_{l}", g)

    def _extract_mo(self, g):
        B = g.shape[0]
        mo = self.readout_mo_aux(g)
        out, idx = {}, 0
        for l in self.active_ls:
            dim = self.c_per_l * (2 * l + 1)
            out[l] = F.normalize(mo[:, idx:idx + dim].reshape(B, self.c_per_l, 2 * l + 1), dim=-1, eps=1e-6)
            idx += dim
        return out

    def forward(self, g_s: torch.Tensor, g_t: torch.Tensor):
        B = g_s.shape[0]
        k1_s = self.readout_kabsch(g_s).reshape(B, self.c_kabsch, 3)
        k1_t = self.readout_kabsch(g_t).reshape(B, self.c_kabsch, 3)
        R = svd_procrustes(torch.einsum("bci,bcj->bij", k1_t, k1_s))
        extra = {"R_init": R}
        if self.training:
            extra["ws"] = self._extract_mo(g_s)
            extra["vs"] = self._extract_mo(g_t)
        return R, extra

    def aux_loss(self, extra: dict, R_true: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, device=R_true.device)
        for l in self.active_ls:
            D_true = wigner_D_gpu(R_true, getattr(self, f"gen_{l}"))
            u_true = torch.einsum("bij,bcj->bci", D_true, extra["ws"][l])
            loss = loss + 0.25 * (1.0 - (extra["vs"][l] * u_true).sum(dim=-1)).mean()
        return loss


def run_part_a_qm9_kabsch_mo_aux(device: torch.device, save_cb):
    print("\n=== Part A: QM9 5-Seed Kabsch (l=1) + l=1..4 Multi-Order Cosine Aux ===", flush=True)
    tr, te = load_full_variable_qm9("/home/huosimin/mogn_route_a/block1_qm9/data_qm9", 3000, 2000, 29, 42)
    tr_pos, tr_z, tr_mask = [t.to(device) for t in tr]
    te_ps, te_z, te_m, te_pt, _, _, te_Rt = [t.to(device) for t in make_qm9_test_pairs(te, 0.08, 999)]

    runs = []
    for sd in range(5):
        set_seed(sd)
        t0 = time.time()
        mdl = FullQM9EquivRegNet(active_ls=(), k_nn=8, n_layers=2, use_atom_type=False, device=device).to(device)
        mdl.head = KabschWithMultiOrderAuxHead(mdl.irreps_hid, c_kabsch=8, c_per_l=8, device=device).to(device)
        n_params_train = sum(p.numel() for p in mdl.parameters())
        n_params_infer = n_params_train - sum(p.numel() for p in mdl.head.readout_mo_aux.parameters())
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=1e-5)
        n_tr, bs = tr_pos.shape[0], 64

        for ep in range(25):
            mdl.train()
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, bs):
                idx = perm[st:st + bs]
                p, z, m = tr_pos[idx], tr_z[idx], tr_mask[idx]
                B = p.shape[0]
                R0 = qm9_random_so3(B, device); R_rel = qm9_random_so3(B, device)
                ps = (torch.einsum("bij,bnj->bni", R0, p) + torch.randn_like(p) * 0.04) * m.unsqueeze(-1)
                pt = (torch.einsum("bij,bnj->bni", R_rel, torch.einsum("bij,bnj->bni", R0, p)) + torch.randn_like(p) * 0.08) * m.unsqueeze(-1)
                cnt = m.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
                ps = (ps - ps.sum(dim=1, keepdim=True) / cnt) * m.unsqueeze(-1)
                pt = (pt - pt.sum(dim=1, keepdim=True) / cnt) * m.unsqueeze(-1)

                opt.zero_grad(set_to_none=True)
                g_s = mdl.encode(ps, z, m); g_t = mdl.encode(pt, z, m)
                Rp, ex = mdl.head(g_s, g_t)
                loss = ((Rp - R_rel) ** 2).sum(dim=(-1, -2)).mean() + mdl.head.aux_loss(ex, R_rel)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            sched.step()

        mdl.eval()
        errs = []
        with torch.no_grad():
            for st in range(0, te_ps.shape[0], 128):
                en = min(te_ps.shape[0], st + 128)
                Rp, _ = mdl.head(mdl.encode(te_ps[st:en], te_z[st:en], te_m[st:en]),
                                 mdl.encode(te_pt[st:en], te_z[st:en], te_m[st:en]))
                errs.append(geodesic_angle_deg(Rp, te_Rt[st:en]).cpu().numpy())
        e = np.concatenate(errs)
        rec = {
            "seed": sd, "params_train": n_params_train, "params_infer": n_params_infer,
            "mean_deg": round(float(e.mean()), 2), "med_deg": round(float(np.median(e)), 2),
            "lt5_pct": round(float(100.0 * np.mean(e < 5.0)), 2),
            "lt10_pct": round(float(100.0 * np.mean(e < 10.0)), 2),
            "train_s": round(time.time() - t0, 1),
        }
        runs.append(rec)
        print(f"  [Kabsch_l1+MO_Aux_l1..4|s={sd}] Mean={rec['mean_deg']:.2f}deg Med={rec['med_deg']:.2f}deg <5={rec['lt5_pct']:.2f}% <10={rec['lt10_pct']:.2f}% ({rec['train_s']}s)", flush=True)
        save_cb("part_a_qm9_kabsch_mo_aux", {
            "per_seed": runs,
            "params_infer": n_params_infer, "params_train": n_params_train,
            "mean_deg": {"mean": round(float(np.mean([r["mean_deg"] for r in runs])), 2), "std": round(float(np.std([r["mean_deg"] for r in runs], ddof=1)), 2) if len(runs) > 1 else 0.0},
            "med_deg": {"mean": round(float(np.mean([r["med_deg"] for r in runs])), 2), "std": round(float(np.std([r["med_deg"] for r in runs], ddof=1)), 2) if len(runs) > 1 else 0.0},
            "lt5_pct": {"mean": round(float(np.mean([r["lt5_pct"] for r in runs])), 2), "std": round(float(np.std([r["lt5_pct"] for r in runs], ddof=1)), 2) if len(runs) > 1 else 0.0},
            "lt10_pct": {"mean": round(float(np.mean([r["lt10_pct"] for r in runs])), 2), "std": round(float(np.std([r["lt10_pct"] for r in runs], ddof=1)), 2) if len(runs) > 1 else 0.0},
        })


# ==============================================================================
# PART B: LOBSTER Full-Config SE(3)-ESP-Kabsch (l=1) (3 Seeds: 42, 0, 1)
# ==============================================================================
def eval_kabsch_se3_single(mdl, lig_pack, pairs, R_rands, device, q_pack=None, etk_R_to_cryst=None, topk_se3=8, refine_steps=30, batch_size=64):
    """Evaluate SE(3)-ESP-Kabsch (l=1): Pure Neural SE(3) + fair top-8 O24 Combo-screened Smooth SE(3)."""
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

    O24 = get_octahedral_O24(device, torch.float32)
    out_buf = {k: {"ts": [], "tc": [], "tco": [], "rot": []} for k in ("direct_so3", "direct_se3", "top8_se3_ref")}

    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        B = en - st
        qi = torch.from_numpy(q_ids[st:en]); ri = torch.from_numpy(r_ids[st:en])
        Rr = torch.from_numpy(R_rands[st:en]).to(device); Rt = torch.from_numpy(R_true_all[st:en]).to(device)
        pq0 = q_src["pos"][qi].to(device); xq = q_src["x_feat"][qi].to(device); mq = q_src["mask"][qi].to(device); aq = q_src["alpha"][qi].to(device)
        cpq0 = q_src["cpos"][qi].to(device); ctq = q_src["ctype"][qi].to(device); cmq = q_src["cmask"][qi].to(device)
        pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device); mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)
        pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
        cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

        with torch.no_grad():
            Rp, ex = mdl(pq_in, xq, mq, pr, xr, mr)
            t_p = ex["t_pred"]
            # Pure SO(3)
            pa0 = torch.einsum("bij,bnj->bni", Rp, pq_in) * mq.unsqueeze(-1)
            ca0 = torch.einsum("bij,bnj->bni", Rp, cpq_in) * cmq.unsqueeze(-1)
            ts0, tc0, tco0 = batched_combo_tanimoto_torch(pa0, aq, mq, ca0, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
            rot0 = geodesic_angle_deg(Rp, Rt)
            out_buf["direct_so3"]["ts"].append(ts0.cpu().numpy()); out_buf["direct_so3"]["tc"].append(tc0.cpu().numpy())
            out_buf["direct_so3"]["tco"].append(tco0.cpu().numpy()); out_buf["direct_so3"]["rot"].append(rot0.cpu().numpy())

            # Pure SE(3)
            pa1 = (pa0 + t_p.unsqueeze(1)) * mq.unsqueeze(-1)
            ca1 = (ca0 + t_p.unsqueeze(1)) * cmq.unsqueeze(-1)
            ts1, tc1, tco1 = batched_combo_tanimoto_torch(pa1, aq, mq, ca1, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
            out_buf["direct_se3"]["ts"].append(ts1.cpu().numpy()); out_buf["direct_se3"]["tc"].append(tc1.cpu().numpy())
            out_buf["direct_se3"]["tco"].append(tco1.cpu().numpy()); out_buf["direct_se3"]["rot"].append(rot0.cpu().numpy())

            # Top-8 starts around Kabsch Rp via O24 Combo screening + equivariant anchor translation
            R_24 = torch.einsum("kij,bjm->bkim", O24, Rp)
            sc24 = []
            for ki in range(24):
                tk = ex["a_tgt"] - torch.einsum("bij,bj->bi", R_24[:, ki], ex["a_src"])
                pak = (torch.einsum("bij,bnj->bni", R_24[:, ki], pq_in) + tk.unsqueeze(1)) * mq.unsqueeze(-1)
                cak = (torch.einsum("bij,bnj->bni", R_24[:, ki], cpq_in) + tk.unsqueeze(1)) * cmq.unsqueeze(-1)
                _, _, tcok = batched_combo_tanimoto_torch(pak, aq, mq, cak, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                sc24.append(tcok)
            topi = torch.topk(torch.stack(sc24, dim=1), k=topk_se3, dim=1, largest=True).indices
            R_topk = R_24[torch.arange(B, device=device).unsqueeze(1), topi]
            t_topk = ex["a_tgt"].unsqueeze(1) - torch.einsum("bkij,bj->bki", R_topk, ex["a_src"])

        R_ref, _, ts_r, tc_r, tco_r = refine_se3_multicand(
            R_topk, t_topk, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, steps=refine_steps
        )
        with torch.no_grad():
            rot_r = geodesic_angle_deg(R_ref, Rt)
            out_buf["top8_se3_ref"]["ts"].append(ts_r.cpu().numpy()); out_buf["top8_se3_ref"]["tc"].append(tc_r.cpu().numpy())
            out_buf["top8_se3_ref"]["tco"].append(tco_r.cpu().numpy()); out_buf["top8_se3_ref"]["rot"].append(rot_r.cpu().numpy())

    summaries = {}
    for k, b in out_buf.items():
        ts = np.concatenate(b["ts"]); tc = np.concatenate(b["tc"]); tco = np.concatenate(b["tco"])
        rot = np.where(has_Rt, np.concatenate(b["rot"]), np.nan)
        summaries[k] = summarize_predictions(pairs, ts, tc, tco, rot, do_ci=True)
    return summaries


def eval_kabsch_se3_k10(mdl, lig_pack, k10_pack, pairs, R_rands, device, topk_se3=6, refine_steps=25, batch_size=32):
    mdl.eval()
    valid_set = set(k10_pack["valid_qids"])
    sub_idx = [i for i, p in enumerate(pairs) if p["q_id"] in valid_set]
    sub_pairs = [pairs[i] for i in sub_idx]
    N = len(sub_pairs); K_conf = k10_pack["pos"].shape[1]
    O24 = get_octahedral_O24(device, torch.float32)

    best_ts = np.full((N,), -1.0, dtype=np.float32); best_tc = np.full((N,), -1.0, dtype=np.float32)
    best_tco = np.full((N,), -1.0, dtype=np.float32); best_rot = np.full((N,), np.nan, dtype=np.float32)
    pure_ts = np.full((N,), -1.0, dtype=np.float32); pure_tc = np.full((N,), -1.0, dtype=np.float32)
    pure_tco = np.full((N,), -1.0, dtype=np.float32); pure_rot = np.full((N,), np.nan, dtype=np.float32)

    q_ids = np.array([p["q_id"] for p in sub_pairs], dtype=np.int64)
    r_ids = np.array([p["r_id"] for p in sub_pairs], dtype=np.int64)
    Rr_all = R_rands[sub_idx]

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size); B = end - start
        qi = torch.from_numpy(q_ids[start:end]); ri = torch.from_numpy(r_ids[start:end])
        Rr = torch.from_numpy(Rr_all[start:end]).to(device)
        pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device)
        mr = lig_pack["mask"][ri].to(device); ar = lig_pack["alpha"][ri].to(device)
        cpr = lig_pack["cpos"][ri].to(device); ctr = lig_pack["ctype"][ri].to(device); cmr = lig_pack["cmask"][ri].to(device)

        with torch.no_grad():
            gt = mdl.encoder(pr, xr[..., :mdl.in_scalar_dim], mr)
            k1t, _ = mdl.head.extract_descriptors(gt); at = mdl._compute_anchor(gt)

        for ci in range(K_conf):
            cval = k10_pack["conf_valid"][qi, ci].numpy() > 0.5
            if not np.any(cval):
                continue
            pq0 = k10_pack["pos"][qi, ci].to(device); xq = k10_pack["x_feat"][qi, ci].to(device)
            mq = k10_pack["mask"][qi, ci].to(device); aq = k10_pack["alpha"][qi, ci].to(device)
            cpq0 = k10_pack["cpos"][qi, ci].to(device); ctq = k10_pack["ctype"][qi, ci].to(device); cmq = k10_pack["cmask"][qi, ci].to(device)
            Rc2c = k10_pack["R_to_cryst"][qi, ci].to(device); h_rc = k10_pack["has_R_to_c"][qi, ci].numpy()
            Rt = torch.matmul(Rc2c, Rr.transpose(-1, -2))
            pq_in = torch.einsum("bij,bnj->bni", Rr, pq0) * mq.unsqueeze(-1)
            cpq_in = torch.einsum("bij,bnj->bni", Rr, cpq0) * cmq.unsqueeze(-1)

            with torch.no_grad():
                gs = mdl.encoder(pq_in, xq[..., :mdl.in_scalar_dim], mq)
                k1s, _ = mdl.head.extract_descriptors(gs); a_s = mdl._compute_anchor(gs)
                Rp = svd_procrustes(torch.einsum("bci,bcj->bij", k1t, k1s))
                tp = at - torch.einsum("bij,bj->bi", Rp, a_s)
                pap = (torch.einsum("bij,bnj->bni", Rp, pq_in) + tp.unsqueeze(1)) * mq.unsqueeze(-1)
                cap = (torch.einsum("bij,bnj->bni", Rp, cpq_in) + tp.unsqueeze(1)) * cmq.unsqueeze(-1)
                ts_p, tc_p, tco_p = batched_combo_tanimoto_torch(pap, aq, mq, cap, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                rot_p = geodesic_angle_deg(Rp, Rt).cpu().numpy()
                ts_p_np, tc_p_np, tco_p_np = ts_p.cpu().numpy(), tc_p.cpu().numpy(), tco_p.cpu().numpy()

                R_24 = torch.einsum("kij,bjm->bkim", O24, Rp)
                sc24 = []
                for ki in range(24):
                    tk = at - torch.einsum("bij,bj->bi", R_24[:, ki], a_s)
                    pak = (torch.einsum("bij,bnj->bni", R_24[:, ki], pq_in) + tk.unsqueeze(1)) * mq.unsqueeze(-1)
                    cak = (torch.einsum("bij,bnj->bni", R_24[:, ki], cpq_in) + tk.unsqueeze(1)) * cmq.unsqueeze(-1)
                    _, _, tcok = batched_combo_tanimoto_torch(pak, aq, mq, cak, ctq, cmq, pr, ar, mr, cpr, ctr, cmr)
                    sc24.append(tcok)
                topi = torch.topk(torch.stack(sc24, dim=1), k=topk_se3, dim=1, largest=True).indices
                R_topk = R_24[torch.arange(B, device=device).unsqueeze(1), topi]
                t_topk = at.unsqueeze(1) - torch.einsum("bkij,bj->bki", R_topk, a_s)

            R_ref, _, ts_f, tc_f, tco_f = refine_se3_multicand(
                R_topk, t_topk, pq_in, aq, mq, cpq_in, ctq, cmq, pr, ar, mr, cpr, ctr, cmr, steps=refine_steps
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

    return {
        "k10_pure_se3": summarize_predictions(sub_pairs, pure_ts, pure_tc, pure_tco, pure_rot, do_ci=True),
        "k10_top6_se3_ref": summarize_predictions(sub_pairs, best_ts, best_tc, best_tco, best_rot, do_ci=True),
    }


def train_lobster_se3_esp_kabsch(lig_pack, train_ens_pairs, val_pairs, val_R_rand, device, seed, epochs=20, save_dir="results"):
    """Exact mirror of train_b1_model (full 28D + 4-6 A ESP + anchor + conf aug + Combo loss), ONLY switching head to Kabsch (l=1)!"""
    set_seed(seed)
    model = SE3ESPPharmOverlayNet(
        in_scalar_dim=28, active_ls=(), c_per_l=12, c_kabsch=16,
        use_implicit_ift=False, ift_fwd_steps=0, use_esp_head=True, dropout=0.12, device=device
    ).to(device)
    # Build generators on head so compute_esp_loss works identically!
    gens = build_exact_so3_generators(3, device=device)
    for l, g in gens.items():
        model.head.register_buffer(f"gen_{l}", g)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training LOBSTER Full-Config SE(3)-ESP-Kabsch (l=1) (seed={seed}, params={n_params:,}) ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    gpu_pack = {k: v.to(device) for k, v in lig_pack.items()}
    with torch.no_grad():
        N_lig = gpu_pack["pos"].shape[0]
        vaa_all = torch.zeros((N_lig,), device=device); caa_all = torch.zeros((N_lig,), device=device)
        for st in range(0, N_lig, 256):
            en = min(N_lig, st + 256)
            va, ca = _precompute_self_overlaps(
                gpu_pack["pos"][st:en], gpu_pack["alpha"][st:en], gpu_pack["mask"][st:en],
                gpu_pack["cpos"][st:en], gpu_pack["ctype"][st:en], gpu_pack["cmask"][st:en]
            )
            vaa_all[st:en] = va; caa_all[st:en] = ca

    rng = np.random.default_rng(seed)
    best_score, best_ep, best_state = -1e9, 0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        q_ids, r_ids = sample_balanced_epoch_pairs(train_ens_pairs, 20000, rng)
        for start in range(0, 20000, 64):
            end = min(20000, start + 64)
            qi = torch.from_numpy(q_ids[start:end]).to(device); ri = torch.from_numpy(r_ids[start:end]).to(device)
            B = qi.shape[0]
            pq0 = gpu_pack["pos"][qi]; xq = gpu_pack["x_feat"][qi]; mq = gpu_pack["mask"][qi]
            pr0 = gpu_pack["pos"][ri]; xr = gpu_pack["x_feat"][ri]; mr = gpu_pack["mask"][ri]
            pq_aug = apply_conformational_aug(pq0, mq, iso_sigma=0.08, bend_sigma=0.08)
            pr_aug = apply_conformational_aug(pr0, mr, iso_sigma=0.05, bend_sigma=0.05)
            Rr = random_so3_batch(B, device); R_true = Rr.transpose(-1, -2)
            pq_in = torch.einsum("bij,bnj->bni", Rr, pq_aug) * mq.unsqueeze(-1)

            opt.zero_grad(set_to_none=True)
            R_pred, extra = model(pq_in, xq, mq, pr_aug, xr, mr)
            loss_rot = ((R_pred - R_true) ** 2).sum(dim=(-1, -2)).mean()
            t_true = gpu_pack["centroid"][qi] - gpu_pack["centroid"][ri]
            t_pred_gtR = extra["a_tgt"] - torch.einsum("bij,bj->bi", R_true, extra["a_src"])
            loss_trans = (0.45 * F.smooth_l1_loss(extra["t_pred"], t_true)
                          + 0.25 * F.smooth_l1_loss(t_pred_gtR, t_true)
                          + 0.001 * (extra["a_src"] ** 2).mean())

            aq = gpu_pack["alpha"][qi]; ar = gpu_pack["alpha"][ri]
            cpq_in = torch.einsum("bij,bnj->bni", Rr, gpu_pack["cpos"][qi]) * gpu_pack["cmask"][qi].unsqueeze(-1)
            ctq = gpu_pack["ctype"][qi]; cmq = gpu_pack["cmask"][qi]
            cpr = gpu_pack["cpos"][ri]; ctr = gpu_pack["ctype"][ri]; cmr = gpu_pack["cmask"][ri]
            pa_pred = (torch.einsum("bij,bnj->bni", R_pred, pq_in) + extra["t_pred"].unsqueeze(1)) * mq.unsqueeze(-1)
            ca_pred = (torch.einsum("bij,bnj->bni", R_pred, cpq_in) + extra["t_pred"].unsqueeze(1)) * cmq.unsqueeze(-1)
            _, _, tco_pred = differentiable_combo_tanimoto(
                pa_pred, aq, mq, ca_pred, ctq, cmq, pr0, ar, mr, cpr, ctr, cmr,
                vaa_all[qi], vaa_all[ri], caa_all[qi], caa_all[ri]
            )
            loss_combo = 0.65 * (2.0 - tco_pred).mean()
            loss_esp = 0.18 * compute_esp_loss(
                model, extra, gpu_pack["esp_sh"][qi], gpu_pack["esp_valid"][qi], Rr,
                gpu_pack["esp_sh"][ri], gpu_pack["esp_valid"][ri]
            )
            loss = loss_rot + loss_trans + loss_combo + loss_esp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            v_sum = eval_kabsch_se3_single(model, lig_pack, val_pairs, val_R_rand, device, topk_se3=1, refine_steps=1, batch_size=128)
            vd = v_sum["direct_so3"]["all_lt07"]; vs = v_sum["direct_se3"]["all_lt07"]
            comp = float(vs["t_combo"] + 0.005 * vd["rot_lt30"] - 0.003 * vd["rot_med_deg"])
            if comp > best_score:
                best_score = comp; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [SE3-ESP-Kabsch|s={seed}] Ep {ep:02d}/{epochs} | VAL SO3={vd['t_combo']:.4f} SE3={vs['t_combo']:.4f} RotMed={vd['rot_med_deg']:.1f}deg (best={best_ep}, {time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(best_state)
    os.makedirs(save_dir, exist_ok=True)
    torch.save({"state_dict": best_state, "best_ep": best_ep, "n_params": n_params},
               os.path.join(save_dir, f"SE3_ESP_Kabsch_l1_seed{seed}.pt"))
    return model, {"seed": seed, "n_params": n_params, "best_ep": best_ep, "train_time_s": round(time.time() - t0, 1)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "/home/huosimin/mogn_route_a/jcim_v3_final"
    ckpt_dir = os.path.join(out_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "jcim_v3_retrain_results.json")

    res = {"device": torch.cuda.get_device_name(0)}
    if os.path.isfile(out_json):
        res = json.load(open(out_json))

    def save_cb(key, val):
        res[key] = val
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)

    # 1. Part A (~12 min): QM9 Kabsch (l=1) + l=1..4 multi-order aux
    if "part_a_qm9_kabsch_mo_aux" not in res or len(res["part_a_qm9_kabsch_mo_aux"].get("per_seed", [])) < 5:
        run_part_a_qm9_kabsch_mo_aux(device, save_cb)

    # Load LOBSTER caches once for Parts B & C
    db = torch.load("/home/huosimin/mogn_route_a/block3_lobster/data/lobster_processed.pt", weights_only=False)
    lig_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_cryst_phys_esp.pt", weights_only=False)
    etk_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_etk_k1_phys_esp.pt", weights_only=False)
    k10_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_etkdg_k10.pt", weights_only=False)
    train_ens_pairs = db["train_ens_pairs"]; val_pairs = db["val_pairs"]; val_R_rand = db["val_R_rand"]
    test_pairs = db["test_pairs"]; test_R_rand = db["test_R_rand"]; etkdg_map = db["etkdg_ligands"]
    etk_pairs, etk_R, etk_R_to_cryst = [], [], {}
    for i, p in enumerate(test_pairs):
        qid = p["q_id"]
        if qid in etkdg_map:
            etk_pairs.append(p); etk_R.append(test_R_rand[i])
            if qid not in etk_R_to_cryst:
                etk_R_to_cryst[qid] = etkdg_map[qid].get("R_etk_to_cryst", None)
    etk_R = np.stack(etk_R, axis=0)

    # 2. Part B (~1.5 hr): LOBSTER Full-Config SE(3)-ESP-Kabsch (l=1) (3 seeds: 42, 0, 1)
    kb_runs = res.get("part_b_lobster_se3_esp_kabsch", {}).get("per_seed", [])
    done_sd = {r["seed"] for r in kb_runs}
    for sd in (42, 0, 1):
        if sd in done_sd:
            continue
        mdl, tr_meta = train_lobster_se3_esp_kabsch(lig_pack, train_ens_pairs, val_pairs, val_R_rand, device, seed=sd, epochs=20, save_dir=ckpt_dir)
        c_sum = eval_kabsch_se3_single(mdl, lig_pack, test_pairs, test_R_rand, device, topk_se3=8, refine_steps=30)
        e_sum = eval_kabsch_se3_single(mdl, lig_pack, etk_pairs, etk_R, device, q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, topk_se3=8, refine_steps=30)
        k10_sum = eval_kabsch_se3_k10(mdl, lig_pack, k10_pack, test_pairs, test_R_rand, device, topk_se3=6, refine_steps=25)
        kb_runs.append({"seed": sd, "train": tr_meta, "crystal": c_sum, "etkdg_k1": e_sum, "etkdg_k10": k10_sum})
        save_cb("part_b_lobster_se3_esp_kabsch", {"per_seed": kb_runs})
        print(f"  [SE3-ESP-Kabsch s={sd}] PureSE3 Cryst={c_sum['direct_se3']['all_lt07']['t_combo']:.4f} (Rot={c_sum['direct_se3']['all_lt07']['rot_med_deg']:.1f}deg) | "
              f"Top8-SE3 Cryst={c_sum['top8_se3_ref']['all_lt07']['t_combo']:.4f} (Rot={c_sum['top8_se3_ref']['all_lt07']['rot_med_deg']:.1f}deg) | "
              f"K10 Pure={k10_sum['k10_pure_se3']['all_lt07']['t_combo']:.4f} Ref={k10_sum['k10_top6_se3_ref']['all_lt07']['t_combo']:.4f} (Rot={k10_sum['k10_top6_se3_ref']['all_lt07']['rot_med_deg']:.1f}deg)", flush=True)

    # 3. Part C: Complete 3-seed Table 2 Intermediate Ablations (B1_A1_implicit_ift & B1_A2_plus_esp_phys seeds 0, 1)
    ab_res = res.get("part_c_lobster_interm_seeds01", {})
    ab_specs = [
        ("B1_A1_implicit_ift", dict(in_scalar_dim=24, use_implicit_ift=True, use_esp_loss=False, use_diff_combo=False, use_conf_aug=False)),
        ("B1_A2_plus_esp_phys", dict(in_scalar_dim=28, use_implicit_ift=True, use_esp_loss=True, use_diff_combo=False, use_conf_aug=True)),
    ]
    for aname, kwargs in ab_specs:
        ab_res.setdefault(aname, [])
        done_a = {r["seed"] for r in ab_res[aname]}
        for sd in (0, 1):
            if sd in done_a:
                continue
            mdl, tr_meta = train_b1_model(
                aname, lig_pack, train_ens_pairs, val_pairs, val_R_rand, device,
                epochs=20, seed=sd, save_dir=ckpt_dir, **kwargs
            )
            c_sum, _, c_t = evaluate_single_conf(mdl, lig_pack, test_pairs, test_R_rand, device, batch_size=64, do_ci=True)
            e_sum, _, _ = evaluate_single_conf(mdl, lig_pack, etk_pairs, etk_R, device, q_pack=etk_pack, etk_R_to_cryst=etk_R_to_cryst, batch_size=64, do_ci=True)
            ab_res[aname].append({"seed": sd, "train": tr_meta, "crystal": c_sum, "etkdg_k1": e_sum, "timings": c_t})
            save_cb("part_c_lobster_interm_seeds01", ab_res)
            sp = c_sum["o24_pure_se3"]["all_lt07"]
            print(f"  [{aname}|s={sd}] PureSE3 Cryst={sp['t_combo']:.4f} (Rot={sp['rot_med_deg']:.1f}deg)", flush=True)

    print(f"\n[DONE] All retrain ablations complete -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
