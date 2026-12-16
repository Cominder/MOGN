"""
jcim_patch_experiments.py
Targeted high-ROI GPU experiments for the ACS JCIM submission:
  Part A: QM9 5-Seed Strong l=1 Causal Controls (identical split/protocol to block1_qm9_causal_5seed.py):
            1. Kabsch_l1_UnitNorm    (isolates unit-sphere normalization effect on l=1 vs MOGN l=1 ctrl!)
            2. Equiv_6D_GramSchmidt  (standard equivariant 6D Gram-Schmidt rotation head!)
            3. Kabsch_l1_Wide64_50ep (8x wider l=1 readout + 2x longer 50-epoch training + equal 0.25 aux loss!)
  Part B: Remark 3 Body-Frame Constant-Hessian (H_0) Equivalence & CUDA Speedup Benchmark:
            - Verifies exact machine-precision equivalence between spatial-frame recomputed H^{(t)}
              and left-invariant body-frame precomputed H_0 + A_0 = (H_0 + damp*I)^{-1}.
            - Measures exact CUDA-synchronized head latency at BS in {1, 32, 64, 128} for T=2, T=5, and +O24.
"""
import json
import math
import os
import sys
import tempfile
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from rdkit import Chem
from rdkit.Chem import rdMolAlign
from posebusters import PoseBusters

sys.path.insert(0, "/home/huosimin/mogn_route_a/block1_qm9")
sys.path.insert(0, "/home/huosimin/mogn_route_a/block3_lobster")

from mogn_head import (
    MOGNRegistrationHead,
    geodesic_angle_deg,
    get_octahedral_O24,
    rotation_gram_matrix,
    so3_exp,
    svd_procrustes,
    wigner_D_gpu,
)
from block1_qm9_causal_5seed import (
    FullQM9EquivRegNet,
    load_full_variable_qm9,
    make_qm9_test_pairs,
    random_so3_batch,
)
from route_b_track2_posebusters_receptor_docking import (
    PocketMOGNNet,
    collate_dock_batch,
    refine_docking_vina_se3,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# Part A: QM9 5-Seed Strong l=1 Causal Controls
# ==============================================================================
class UnitNormKabschHead(nn.Module):
    """Exact l=1 Kabsch SVD with unit-sphere normalization of each l=1 channel before SVD."""
    def __init__(self, irreps_in: o3.Irreps, c_kabsch: int = 8):
        super().__init__()
        self.c_kabsch = c_kabsch
        self.readout_kabsch = o3.Linear(irreps_in, o3.Irreps(f"{c_kabsch}x1o"))

    def forward(self, g_s: torch.Tensor, g_t: torch.Tensor):
        B = g_s.shape[0]
        k1_s = F.normalize(self.readout_kabsch(g_s).reshape(B, self.c_kabsch, 3), dim=-1, eps=1e-6)
        k1_t = F.normalize(self.readout_kabsch(g_t).reshape(B, self.c_kabsch, 3), dim=-1, eps=1e-6)
        M = torch.einsum("bci,bcj->bij", k1_t, k1_s)
        R = svd_procrustes(M)
        return R, {"R_init": R, "k1_s": k1_s, "k1_t": k1_t}


class Equiv6DGramSchmidtHead(nn.Module):
    """Equivariant 6D Gram-Schmidt rotation readout (Zhou et al. CVPR 2019): constructs local frames from 2x1o."""
    def __init__(self, irreps_in: o3.Irreps):
        super().__init__()
        self.readout_6d = o3.Linear(irreps_in, o3.Irreps("2x1o"))

    @staticmethod
    def _gs_frame(v2: torch.Tensor) -> torch.Tensor:
        a1 = v2[:, 0, :]
        a2 = v2[:, 1, :]
        b1 = F.normalize(a1, dim=-1, eps=1e-6)
        b2 = F.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1, eps=1e-6)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack([b1, b2, b3], dim=-1)  # (B, 3, 3)

    def forward(self, g_s: torch.Tensor, g_t: torch.Tensor):
        B = g_s.shape[0]
        v_s = self.readout_6d(g_s).reshape(B, 2, 3)
        v_t = self.readout_6d(g_t).reshape(B, 2, 3)
        F_s = self._gs_frame(v_s)
        F_t = self._gs_frame(v_t)
        R = torch.matmul(F_t, F_s.transpose(-1, -2))
        return R, {"R_init": R, "k1_s": v_s, "k1_t": v_t}


class WideKabschHead(nn.Module):
    """High-capacity wide l=1 Kabsch SVD head (c_kabsch=64, 8x wider than default!)."""
    def __init__(self, irreps_in: o3.Irreps, c_kabsch: int = 64):
        super().__init__()
        self.c_kabsch = c_kabsch
        self.readout_kabsch = o3.Linear(irreps_in, o3.Irreps(f"{c_kabsch}x1o"))

    def forward(self, g_s: torch.Tensor, g_t: torch.Tensor):
        B = g_s.shape[0]
        k1_s = self.readout_kabsch(g_s).reshape(B, self.c_kabsch, 3)
        k1_t = self.readout_kabsch(g_t).reshape(B, self.c_kabsch, 3)
        M = torch.einsum("bci,bcj->bij", k1_t, k1_s)
        R = svd_procrustes(M)
        return R, {"R_init": R, "k1_s": k1_s, "k1_t": k1_t}


def run_part_a_qm9_l1_controls(device: torch.device):
    print("\n=== Part A: QM9 5-Seed Strong l=1 Causal Controls ===", flush=True)
    tr, te = load_full_variable_qm9("/home/huosimin/mogn_route_a/block1_qm9/data_qm9", 3000, 2000, 29, 42)
    tr_pos, tr_z, tr_mask = [t.to(device) for t in tr]
    te_ps, te_z, te_m, te_pt, _, _, te_Rt = [t.to(device) for t in make_qm9_test_pairs(te, 0.08, 999)]

    specs = [
        ("Kabsch_l1_UnitNorm",    "unit_kabsch", 25, False),
        ("Equiv_6D_GramSchmidt",  "gs6d",        25, False),
        ("Kabsch_l1_Wide64_50ep", "wide64",      50, True),
    ]
    out = {}
    for name, htype, epochs, use_aux in specs:
        runs = []
        for sd in range(5):
            set_seed(sd)
            t0 = time.time()
            mdl = FullQM9EquivRegNet(active_ls=(), k_nn=8, n_layers=2, use_atom_type=False, device=device).to(device)
            if htype == "unit_kabsch":
                mdl.head = UnitNormKabschHead(mdl.irreps_hid, c_kabsch=8).to(device)
            elif htype == "gs6d":
                mdl.head = Equiv6DGramSchmidtHead(mdl.irreps_hid).to(device)
            elif htype == "wide64":
                mdl.head = WideKabschHead(mdl.irreps_hid, c_kabsch=64).to(device)
            # Clean forward using mdl.encode + mdl.head
            n_params = sum(p.numel() for p in mdl.parameters())
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            n_tr = tr_pos.shape[0]
            bs = 64  # moderate batch size keeps GPU 0 cool & fast!

            for ep in range(epochs):
                mdl.train()
                perm = torch.randperm(n_tr, device=device)
                for st in range(0, n_tr, bs):
                    idx = perm[st:st + bs]
                    p, z, m = tr_pos[idx], tr_z[idx], tr_mask[idx]
                    B = p.shape[0]
                    R0 = random_so3_batch(B, device)
                    R_rel = random_so3_batch(B, device)
                    ps = (torch.einsum("bij,bnj->bni", R0, p) + torch.randn_like(p) * 0.04) * m.unsqueeze(-1)
                    pt = (torch.einsum("bij,bnj->bni", R_rel, torch.einsum("bij,bnj->bni", R0, p)) + torch.randn_like(p) * 0.08) * m.unsqueeze(-1)
                    cnt = m.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
                    ps = (ps - ps.sum(dim=1, keepdim=True) / cnt) * m.unsqueeze(-1)
                    pt = (pt - pt.sum(dim=1, keepdim=True) / cnt) * m.unsqueeze(-1)

                    opt.zero_grad(set_to_none=True)
                    g_s = mdl.encode(ps, z, m)
                    g_t = mdl.encode(pt, z, m)
                    Rp, ex = mdl.head(g_s, g_t)
                    loss = ((Rp - R_rel) ** 2).sum(dim=(-1, -2)).mean()
                    if use_aux:
                        ks_n = F.normalize(ex["k1_s"], dim=-1, eps=1e-6)
                        kt_n = F.normalize(ex["k1_t"], dim=-1, eps=1e-6)
                        u_gt = torch.einsum("bij,bcj->bci", R_rel, ks_n)
                        loss = loss + 0.25 * (1.0 - (kt_n * u_gt).sum(dim=-1)).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                sched.step()

            mdl.eval()
            errs = []
            with torch.no_grad():
                for st in range(0, te_ps.shape[0], 128):
                    en = min(te_ps.shape[0], st + 128)
                    g_s = mdl.encode(te_ps[st:en], te_z[st:en], te_m[st:en])
                    g_t = mdl.encode(te_pt[st:en], te_z[st:en], te_m[st:en])
                    Rp, _ = mdl.head(g_s, g_t)
                    errs.append(geodesic_angle_deg(Rp, te_Rt[st:en]).cpu().numpy())
            e = np.concatenate(errs)
            rec = {
                "seed": sd, "params": n_params,
                "mean_deg": round(float(e.mean()), 2),
                "med_deg": round(float(np.median(e)), 2),
                "lt5_pct": round(float(100.0 * np.mean(e < 5.0)), 2),
                "lt10_pct": round(float(100.0 * np.mean(e < 10.0)), 2),
                "train_s": round(time.time() - t0, 1),
            }
            runs.append(rec)
            print(f"  [{name:22s}|s={sd}] Mean={rec['mean_deg']:.2f}deg Med={rec['med_deg']:.2f}deg <5={rec['lt5_pct']:.2f}% <10={rec['lt10_pct']:.2f}% ({rec['train_s']}s)", flush=True)

        out[name] = {
            "per_seed": runs,
            "params": runs[0]["params"],
            "mean_deg": {"mean": round(float(np.mean([r["mean_deg"] for r in runs])), 2), "std": round(float(np.std([r["mean_deg"] for r in runs], ddof=1)), 2)},
            "med_deg": {"mean": round(float(np.mean([r["med_deg"] for r in runs])), 2), "std": round(float(np.std([r["med_deg"] for r in runs], ddof=1)), 2)},
            "lt5_pct": {"mean": round(float(np.mean([r["lt5_pct"] for r in runs])), 2), "std": round(float(np.std([r["lt5_pct"] for r in runs], ddof=1)), 2)},
            "lt10_pct": {"mean": round(float(np.mean([r["lt10_pct"] for r in runs])), 2), "std": round(float(np.std([r["lt10_pct"] for r in runs], ddof=1)), 2)},
        }
        print(f"  ==> [{name}] 5-seed: <5deg = {out[name]['lt5_pct']['mean']:.2f} +/- {out[name]['lt5_pct']['std']:.2f}%, "
              f"Med = {out[name]['med_deg']['mean']:.2f}deg, Mean = {out[name]['mean_deg']['mean']:.2f}deg", flush=True)
    return out


# ==============================================================================
# Part B: Remark 3 Body-Frame Constant-Hessian (H_0) Equivalence & Speedup
# ==============================================================================
@torch.no_grad()
def gn_refine_body_frame_H0(head: MOGNRegistrationHead, R_init: torch.Tensor, ws: dict, vs: dict, steps: int = 2):
    """
    Left-invariant (body-frame) Riemannian Gauss-Newton using Remark 3's exact SO(3) covariance:
        H_body == H_0 = sum_{l,c} alpha_{l,c} M(w_c^{(l)})  [CONSTANT across all T iterations & O_24 starts!]
    Precomputes L_w = {l: einsum('aij,ncj->ncai', gl, ws[l])} and A_0 = (H_0 + damp*I)^{-1} ONCE!
    """
    B = R_init.shape[0]
    I3 = torch.eye(3, device=R_init.device, dtype=R_init.dtype)
    H0 = torch.zeros((B, 3, 3), device=R_init.device, dtype=R_init.dtype)
    Lw_cache = {}
    alpha_cache = {}
    for l in head.active_ls:
        gl = head._gen(l)
        alpha = F.softplus(head.log_weights[str(l)])
        alpha_cache[l] = alpha
        Lw = torch.einsum("aij,ncj->ncai", gl, ws[l])
        Lw_cache[l] = Lw
        H0 = H0 + torch.einsum("c,ncai,ncbi->nab", alpha, Lw, Lw)

    damp = 0.05 * (H0.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1) + 1e-3)
    H0_inv = torch.linalg.inv(H0 + damp * I3)  # (B, 3, 3) precomputed ONCE!

    R = R_init
    for _ in range(steps):
        grad_body = torch.zeros((B, 3), device=R.device, dtype=R.dtype)
        for l in head.active_ls:
            D = wigner_D_gpu(R, head._gen(l))
            # D^T v = einsum('bji,bcj->bci', D, vs[l]); by Lemma 1, (L_a w)^T w == 0!
            Dt_v = torch.einsum("bji,bcj->bci", D, vs[l])
            grad_body = grad_body - torch.einsum("c,ncai,nci->na", alpha_cache[l], Lw_cache[l], Dt_v)
        d_omega = -torch.einsum("bij,bj->bi", H0_inv, grad_body)
        sn = torch.linalg.norm(d_omega, dim=-1, keepdim=True).clamp(min=1e-6)
        d_omega = d_omega * torch.clamp(0.6 / sn, max=1.0)
        # Left-invariant (body-frame) update: R <- R @ exp(d_omega_body)
        R = torch.matmul(R.double(), so3_exp(d_omega).double()).to(R.dtype)
    return R, H0


@torch.no_grad()
def multistart_O24_body_frame_H0(head: MOGNRegistrationHead, R_init: torch.Tensor, ws: dict, vs: dict,
                                 topk: int = 4, gn_steps: int = 3):
    """O_24 multi-start sharing ONE precomputed H_0 & (H_0 + damp*I)^{-1} across all topk candidates & steps!"""
    B = R_init.shape[0]
    O24 = get_octahedral_O24(R_init.device, R_init.dtype)
    I3 = torch.eye(3, device=R_init.device, dtype=R_init.dtype)

    # Precompute H_0, H_0_inv, and Lw ONCE for the entire O_24 multi-start decode!
    H0 = torch.zeros((B, 3, 3), device=R_init.device, dtype=R_init.dtype)
    Lw_cache, alpha_cache = {}, {}
    for l in head.active_ls:
        gl = head._gen(l)
        alpha = F.softplus(head.log_weights[str(l)])
        alpha_cache[l] = alpha
        Lw = torch.einsum("aij,ncj->ncai", gl, ws[l])
        Lw_cache[l] = Lw
        H0 = H0 + torch.einsum("c,ncai,ncbi->nab", alpha, Lw, Lw)
    damp = 0.05 * (H0.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1) + 1e-3)
    H0_inv = torch.linalg.inv(H0 + damp * I3)

    # Batched screening over all 24 starts simultaneously (24*B)!
    R_cands = torch.einsum("kij,bjm->kbim", O24, R_init)  # (24, B, 3, 3)
    E_stack = torch.stack([head.eval_energy(R_cands[k], ws, vs) for k in range(24)], dim=0)
    top_idx = torch.topk(E_stack, k=topk, dim=0, largest=False).indices
    ar = torch.arange(B, device=R_init.device)

    best_E = torch.full((B,), float("inf"), device=R_init.device, dtype=R_init.dtype)
    best_R = R_init.clone()
    for j in range(topk):
        Rj = R_cands[top_idx[j], ar]
        for _ in range(gn_steps):
            gb = torch.zeros((B, 3), device=R_init.device, dtype=R_init.dtype)
            for l in head.active_ls:
                D = wigner_D_gpu(Rj, head._gen(l))
                Dt_v = torch.einsum("bji,bcj->bci", D, vs[l])
                gb = gb - torch.einsum("c,ncai,nci->na", alpha_cache[l], Lw_cache[l], Dt_v)
            dw = -torch.einsum("bij,bj->bi", H0_inv, gb)
            sn = torch.linalg.norm(dw, dim=-1, keepdim=True).clamp(min=1e-6)
            dw = dw * torch.clamp(0.6 / sn, max=1.0)
            Rj = torch.matmul(Rj.double(), so3_exp(dw).double()).to(Rj.dtype)
        Ej = head.eval_energy(Rj, ws, vs)
        bet = Ej < best_E
        best_E = torch.where(bet, Ej, best_E)
        best_R = torch.where(bet.view(B, 1, 1), Rj, best_R)
    return best_R, H0


def run_part_b_h0_speedup(device: torch.device):
    print("\n=== Part B: Remark 3 Body-Frame Constant-Hessian (H_0) Equivalence & Speedup ===", flush=True)
    set_seed(42)
    irreps = o3.Irreps("24x0e + 16x1o + 16x2e + 16x3o")
    head = MOGNRegistrationHead(irreps, active_ls=(1, 2, 3), c_per_l=12, c_kabsch=16, gn_steps=5, device=device).to(device)
    head.eval()

    # 1. Exact equivalence test on B=512 random instances
    B_eq = 512
    g_s = torch.randn(B_eq, irreps.dim, device=device)
    g_t = torch.randn(B_eq, irreps.dim, device=device)
    with torch.no_grad():
        _, ws = head.extract_descriptors(g_s)
        _, vs = head.extract_descriptors(g_t)
        R0 = random_so3_batch(B_eq, device)
        R_sp, H_sp = head.gn_refine(R0, ws, vs, steps=5)
        R_bf, H0 = gn_refine_body_frame_H0(head, R0, ws, vs, steps=5)
        diff_deg = geodesic_angle_deg(R_sp, R_bf)
        # Verify H_sp == R_sp_prev @ H0 @ R_sp_prev^T eigenvalues identically match!
        eig_sp = torch.linalg.eigvalsh(H_sp)
        eig_bf = torch.linalg.eigvalsh(H0)
        max_eig_diff = float((eig_sp - eig_bf).abs().max().item())

    out = {
        "equivalence_B512_T5": {
            "max_angle_diff_deg": round(float(diff_deg.max().item()), 6),
            "mean_angle_diff_deg": round(float(diff_deg.mean().item()), 6),
            "max_hessian_eigenvalue_diff": float(f"{max_eig_diff:.3e}"),
        },
        "latency_benchmarks_ms_per_mol": {},
    }
    print(f"  [Equivalence T=5, B=512] max_diff={out['equivalence_B512_T5']['max_angle_diff_deg']:.6f}deg, "
          f"mean_diff={out['equivalence_B512_T5']['mean_angle_diff_deg']:.6f}deg, eig_diff={max_eig_diff:.2e}", flush=True)

    # 2. CUDA-synchronized head latency benchmark across BS in {1, 32, 64, 128}
    for bs in (1, 32, 64, 128):
        gs = torch.randn(bs, irreps.dim, device=device)
        gt = torch.randn(bs, irreps.dim, device=device)
        with torch.no_grad():
            _, ws = head.extract_descriptors(gs)
            _, vs = head.extract_descriptors(gt)
            R0 = random_so3_batch(bs, device)

        def _bench(fn, n_warm=10, n_rep=60):
            for _ in range(n_warm):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_rep):
                fn()
            torch.cuda.synchronize()
            return 1000.0 * (time.perf_counter() - t0) / (n_rep * bs)

        sp_t2 = _bench(lambda: head.gn_refine(R0, ws, vs, steps=2))
        bf_t2 = _bench(lambda: gn_refine_body_frame_H0(head, R0, ws, vs, steps=2))
        sp_t5 = _bench(lambda: head.gn_refine(R0, ws, vs, steps=5))
        bf_t5 = _bench(lambda: gn_refine_body_frame_H0(head, R0, ws, vs, steps=5))
        sp_o24 = _bench(lambda: head.multistart_O24_decode(R0, ws, vs, topk=4, gn_steps=3), n_warm=5, n_rep=25)
        bf_o24 = _bench(lambda: multistart_O24_body_frame_H0(head, R0, ws, vs, topk=4, gn_steps=3), n_warm=5, n_rep=25)

        out["latency_benchmarks_ms_per_mol"][f"BS_{bs}"] = {
            "T2_spatial_ms": round(sp_t2, 4), "T2_bodyH0_ms": round(bf_t2, 4), "T2_speedup": round(sp_t2 / bf_t2, 2),
            "T5_spatial_ms": round(sp_t5, 4), "T5_bodyH0_ms": round(bf_t5, 4), "T5_speedup": round(sp_t5 / bf_t5, 2),
            "O24_spatial_ms": round(sp_o24, 4), "O24_bodyH0_ms": round(bf_o24, 4), "O24_speedup": round(sp_o24 / bf_o24, 2),
        }
        r = out["latency_benchmarks_ms_per_mol"][f"BS_{bs}"]
        print(f"  [BS={bs:3d}] T2: {r['T2_spatial_ms']:.3f}->{r['T2_bodyH0_ms']:.3f}ms ({r['T2_speedup']}x) | "
              f"T5: {r['T5_spatial_ms']:.3f}->{r['T5_bodyH0_ms']:.3f}ms ({r['T5_speedup']}x) | "
              f"O24: {r['O24_spatial_ms']:.3f}->{r['O24_bodyH0_ms']:.3f}ms ({r['O24_speedup']}x)", flush=True)
    return out


# ==============================================================================
# ==============================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "/home/huosimin/mogn_route_a/jcim_v2_patches"
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "jcim_patch_results.json")

    res = {"device": torch.cuda.get_device_name(0)}
    # Run fastest parts first (Part B: 10s, then Part A: ~20 min) so we see immediate wins!
    res["part_b_body_frame_H0"] = run_part_b_h0_speedup(device)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    res["part_a_qm9_strong_l1_5seed"] = run_part_a_qm9_l1_controls(device)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE] JCIM Patch Experiments Complete! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
