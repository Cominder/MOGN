"""
track_b1_lobster_chirality_o3.py
Route B — Track B1-Chirality (Resolving Claude Review §3.7 on Real Drug Stereoisomers):
  Zero-retraining O(3) Chirality & Enantiomer Discrimination on Real Chiral Drug Ligands
  from the LOBSTER 2024 Held-Out Test Set (using our trained Route-B SE(3)-ESP-Implicit-MOGN).

  Evaluates TWO real medicinal-chemistry chirality tests:
    1. Enantiomer Self-Discrimination (n chiral LOBSTER drugs):
         Active enantiomer (SO(3) rotated + 0.15 A noise) vs. Mirror enantiomer (-R + 0.15 A noise).
         Reports SO(3) energy enantiomer AUROC, Dual-Branch O(3) chirality accuracy, and pose recovery!
    2. Cross-Scaffold Stereoselective Pocket Overlay (chiral LOBSTER test pairs):
         Does MOGN's multi-order SO(3) energy distinguish the true co-crystallized enantiomer
         from its mirror-image stereoisomer when overlaid onto a DIFFERENT-scaffold reference ligand
         bound in the same protein pocket?
"""
import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/home/huosimin/mogn_route_a/block3_lobster")
sys.path.insert(0, "/home/huosimin/mogn_route_a/route_b_se3_lobster")
from mogn_head import geodesic_angle_deg
from route_b_track1_se3_esp_mogn import SE3ESPPharmOverlayNet, random_so3_batch

torch.backends.cuda.matmul.allow_tf32 = True


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db = torch.load("/home/huosimin/mogn_route_a/block3_lobster/data/lobster_processed.pt", weights_only=False)
    lig_pack = torch.load("/home/huosimin/mogn_route_a/route_b_se3_lobster/data_cache/lobster_cryst_phys_esp.pt", weights_only=False)
    ligs = db["ligands"]
    test_pairs = db["test_pairs"]
    test_R_rand = db["test_R_rand"]

    # Identify all truly chiral test query ligands via RDKit CIP chiral center perception
    test_qids = sorted(set(int(p["q_id"]) for p in test_pairs))
    chiral_qids = []
    for qid in test_qids:
        mb = ligs[qid].get("mol_block", "")
        mol = Chem.MolFromMolBlock(mb, removeHs=True, sanitize=True) if mb else None
        if mol is None:
            continue
        Chem.AssignStereochemistryFrom3D(mol)
        centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False)
        if len(centers) >= 1:
            chiral_qids.append(qid)
    chiral_set = set(chiral_qids)
    chiral_pairs = [(i, p) for i, p in enumerate(test_pairs) if int(p["q_id"]) in chiral_set]
    print(f"=== LOBSTER 2024 Real Drug O(3) Chirality Test: {len(chiral_qids)} chiral drugs, {len(chiral_pairs)} chiral cross-scaffold pairs ===", flush=True)

    # Load trained Route-B Full SE(3)-ESP-Implicit-MOGN checkpoints (3 seeds)
    ckpt_dir = "/home/huosimin/mogn_route_a/route_b_se3_lobster/results"
    seed_results = []
    for sd in (42, 0, 1):
        ckpt_p = os.path.join(ckpt_dir, f"B1_Full_SE3_ESP_IFT_seed{sd}.pt")
        if not os.path.isfile(ckpt_p):
            continue
        mdl = SE3ESPPharmOverlayNet(
            in_scalar_dim=28, active_ls=(1, 2, 3), c_per_l=12, c_kabsch=16,
            use_implicit_ift=True, ift_fwd_steps=5, use_esp_head=True, dropout=0.12, device=device
        ).to(device)
        mdl.load_state_dict(torch.load(ckpt_p, weights_only=False)["state_dict"])
        mdl.eval()

        torch.manual_seed(2026 + sd)
        # --- Test 1: Chiral Drug Self-Enantiomer Discrimination (Proper R vs Mirror -R, sigma=0.15 A) ---
        E_prop_list, E_mir_list = [], []
        o3_correct_prop, o3_correct_mir = [], []
        rot_prop_so3, rot_mir_so3, rot_mir_o3 = [], [], []

        qi_all = torch.tensor(chiral_qids, dtype=torch.long)
        with torch.no_grad():
            for st in range(0, len(qi_all), 64):
                qi = qi_all[st:st + 64]
                B = len(qi)
                pos = lig_pack["pos"][qi].to(device)
                xf = lig_pack["x_feat"][qi].to(device)
                mk = lig_pack["mask"][qi].to(device)
                Rr = random_so3_batch(B, device)
                Rt = Rr.transpose(-1, -2)

                # Proper rotated query + 0.15 A conformational noise
                p_prop = (torch.einsum("bij,bnj->bni", Rr, pos) + torch.randn_like(pos) * 0.15) * mk.unsqueeze(-1)
                # Mirror-image enantiomer (-I @ Rr) + 0.15 A noise
                p_mir = (-torch.einsum("bij,bnj->bni", Rr, pos) + torch.randn_like(pos) * 0.15) * mk.unsqueeze(-1)

                # Pure SO(3) O24 decode on proper vs mirror
                _, ex_p = mdl(p_prop, xf, mk, pos, xf, mk)
                Rp_p, _, Ep_p = mdl.head.multistart_O24_decode(ex_p["R_init"], ex_p["ws"], ex_p["vs"], topk=4, gn_steps=4, return_candidates=True)[:3]
                _, ex_m = mdl(p_mir, xf, mk, pos, xf, mk)
                Rp_m, _, Ep_m = mdl.head.multistart_O24_decode(ex_m["R_init"], ex_m["ws"], ex_m["vs"], topk=4, gn_steps=4, return_candidates=True)[:3]

                # Dual-Branch O(3): also test reflected input (-p_prop and -p_mir)!
                _, ex_p_inv = mdl(-p_prop, xf, mk, pos, xf, mk)
                _, _, Ep_p_inv = mdl.head.multistart_O24_decode(ex_p_inv["R_init"], ex_p_inv["ws"], ex_p_inv["vs"], topk=4, gn_steps=4, return_candidates=True)[:3]
                _, ex_m_inv = mdl(-p_mir, xf, mk, pos, xf, mk)
                Rp_m_inv, _, Ep_m_inv = mdl.head.multistart_O24_decode(ex_m_inv["R_init"], ex_m_inv["ws"], ex_m_inv["vs"], topk=4, gn_steps=4, return_candidates=True)[:3]

                E_prop_list.append(Ep_p.cpu().numpy())
                E_mir_list.append(Ep_m.cpu().numpy())
                o3_correct_prop.append((Ep_p < Ep_p_inv).cpu().numpy())
                o3_correct_mir.append((Ep_m_inv < Ep_m).cpu().numpy())
                rot_prop_so3.append(geodesic_angle_deg(Rp_p, Rt).cpu().numpy())
                rot_mir_so3.append(geodesic_angle_deg(Rp_m, Rt).cpu().numpy())
                rot_mir_o3.append(geodesic_angle_deg(Rp_m_inv, Rt).cpu().numpy())

        Ep_arr = np.concatenate(E_prop_list)
        Em_arr = np.concatenate(E_mir_list)
        auroc_self = float(roc_auc_score(
            np.concatenate([np.zeros_like(Ep_arr), np.ones_like(Em_arr)]),
            np.concatenate([Ep_arr, Em_arr]),
        ))
        acc_prop = float(100.0 * np.mean(np.concatenate(o3_correct_prop)))
        acc_mir = float(100.0 * np.mean(np.concatenate(o3_correct_mir)))

        # --- Test 2: Cross-Scaffold Stereoselective Pocket Discrimination (True vs Mirror Query -> Diff-Scaffold Ref!) ---
        cs_e_true, cs_e_mir = [], []
        with torch.no_grad():
            for st in range(0, len(chiral_pairs), 64):
                sub = chiral_pairs[st:st + 64]
                qi = torch.tensor([p["q_id"] for _, p in sub], dtype=torch.long)
                ri = torch.tensor([p["r_id"] for _, p in sub], dtype=torch.long)
                Rr = torch.from_numpy(np.stack([test_R_rand[i] for i, _ in sub], axis=0)).to(device)

                pq = lig_pack["pos"][qi].to(device); xq = lig_pack["x_feat"][qi].to(device); mq = lig_pack["mask"][qi].to(device)
                pr = lig_pack["pos"][ri].to(device); xr = lig_pack["x_feat"][ri].to(device); mr = lig_pack["mask"][ri].to(device)

                p_t = torch.einsum("bij,bnj->bni", Rr, pq) * mq.unsqueeze(-1)
                p_m = -p_t

                _, ex_t = mdl(p_t, xq, mq, pr, xr, mr)
                _, _, Et = mdl.head.multistart_O24_decode(ex_t["R_init"], ex_t["ws"], ex_t["vs"], topk=4, gn_steps=4, return_candidates=True)[:3]
                _, ex_m = mdl(p_m, xq, mq, pr, xr, mr)
                _, _, Em = mdl.head.multistart_O24_decode(ex_m["R_init"], ex_m["ws"], ex_m["vs"], topk=4, gn_steps=4, return_candidates=True)[:3]
                cs_e_true.append(Et.cpu().numpy())
                cs_e_mir.append(Em.cpu().numpy())

        cst = np.concatenate(cs_e_true)
        csm = np.concatenate(cs_e_mir)
        cs_pref_true_pct = float(100.0 * np.mean(cst < csm))
        cs_auroc = float(roc_auc_score(
            np.concatenate([np.zeros_like(cst), np.ones_like(csm)]),
            np.concatenate([cst, csm]),
        ))

        r = {
            "seed": sd,
            "self_enantiomer_auroc": round(auroc_self, 4),
            "o3_dual_branch_overall_acc_pct": round(0.5 * (acc_prop + acc_mir), 2),
            "o3_proper_acc_pct": round(acc_prop, 2),
            "o3_mirror_acc_pct": round(acc_mir, 2),
            "self_proper_rot_med_deg": round(float(np.median(np.concatenate(rot_prop_so3))), 2),
            "self_mirror_so3_rot_med_deg": round(float(np.median(np.concatenate(rot_mir_so3))), 2),
            "self_mirror_o3_recovered_rot_med_deg": round(float(np.median(np.concatenate(rot_mir_o3))), 2),
            "cross_scaffold_true_enantiomer_pref_pct": round(cs_pref_true_pct, 2),
            "cross_scaffold_enantiomer_auroc": round(cs_auroc, 4),
        }
        seed_results.append(r)
        print(f"  [Seed {sd}] Self Enantiomer AUROC={r['self_enantiomer_auroc']:.4f} | O(3) Acc={r['o3_dual_branch_overall_acc_pct']:.1f}% "
              f"(Mirror rot: {r['self_mirror_so3_rot_med_deg']:.1f} -> {r['self_mirror_o3_recovered_rot_med_deg']:.1f}deg) | "
              f"Cross-Scaffold Active-Enantiomer Pref={r['cross_scaffold_true_enantiomer_pref_pct']:.1f}% (AUROC={r['cross_scaffold_enantiomer_auroc']:.4f})", flush=True)

    out = {
        "n_chiral_test_drugs": len(chiral_qids),
        "n_chiral_cross_scaffold_pairs": len(chiral_pairs),
        "per_seed": seed_results,
        "summary_mean": {
            k: round(float(np.mean([r[k] for r in seed_results])), 4)
            for k in seed_results[0].keys() if k != "seed"
        } if seed_results else {},
    }
    out_p = "/home/huosimin/mogn_route_a/route_b_se3_lobster/results/track_b1_lobster_chirality_o3.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
