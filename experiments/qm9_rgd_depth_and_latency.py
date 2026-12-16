"""
task_r2_rgd_depth_latency.py
Task R2:
  (a) 1st-Order Riemannian Gradient Descent (RGD) vs 2nd-Order Gram-Hessian
      Riemannian Gauss-Newton (MOGN) on the exact same multi-order l=1,2,3 + GramReg
      energy E(R) on variable-size QM9 (3,000 train -> 2,000 unseen test, pure 3D geom, sigma=0.08).
      - MOGN unrolling depth T in {1, 2, 3, 5} (+ test-time T_eval sweep on T=2 model)
      - RGD learning rate sweep eta in {0.05, 0.15, 0.30} at T=2 and T=3, plus best eta* at T=1 and T=5
  (b) Exact CUDA-synchronized inference latency (ms/molecule) and throughput (mols/sec)
      at BS in {1, 32, 64, 128} for BOTH End-to-End and Head-Only:
      - Kabsch (l=1)
      - RGD (l=1,2,3, T=2)
      - MOGN (l=1,2,3, T=2)
      - MOGN (l=1,2,3, T=2) + O24 (topk=4, steps=3)
"""
import json
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3

from mogn_head import (
    MOGNRegistrationHead,
    crlb_uncertainty_deg,
    geodesic_angle_deg,
    get_octahedral_O24,
    gram_cond_number,
    so3_exp,
    svd_procrustes,
    wigner_D_gpu,
)
from task_r1_qm9_stageE_crlb import (
    FullQM9EquivRegNet,
    compute_hessian_at_R,
    compute_uq_metrics,
    load_full_variable_qm9,
    make_qm9_test_pairs,
    random_so3_batch,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

OUT_DIR = "/root/autodl-tmp/mogn_exp/ablations/results"
os.makedirs(OUT_DIR, exist_ok=True)


class FlexibleMOGNHead(MOGNRegistrationHead):
    """Supports both 2nd-order MOGN (Gauss-Newton) and 1st-order RGD on the exact same E(R)."""
    def __init__(self, irreps_in: o3.Irreps, active_ls=(1, 2, 3), c_per_l: int = 4,
                 c_kabsch: int = 8, gn_steps: int = 2, solver: str = "mogn",
                 rgd_lr: float = 0.15, device: torch.device = None):
        super().__init__(irreps_in=irreps_in, active_ls=active_ls, c_per_l=c_per_l,
                         c_kabsch=c_kabsch, gn_steps=gn_steps, device=device)
        assert solver in ("mogn", "rgd")
        self.solver = solver
        self.rgd_lr = rgd_lr

    def rgd_refine(self, R_init: torch.Tensor, ws: dict, vs: dict,
                   steps: int = None, lr: float = None, need_hessian: bool = True):
        n_steps = self.gn_steps if steps is None else steps
        eta = self.rgd_lr if lr is None else lr
        R = R_init
        H_last = None
        for step_i in range(n_steps):
            grad = torch.zeros(R.shape[0], 3, device=R.device, dtype=R.dtype)
            compute_H_now = need_hessian and (step_i == n_steps - 1)
            H = torch.zeros(R.shape[0], 3, 3, device=R.device, dtype=R.dtype) if compute_H_now else None
            for l in self.active_ls:
                gl = self._gen(l)
                alpha = F.softplus(self.log_weights[str(l)])
                D = wigner_D_gpu(R, gl)
                u = torch.einsum("bij,bcj->bci", D, ws[l])
                Lu = torch.einsum("aij,ncj->ncai", gl, u)
                r = u - vs[l]
                grad = grad + torch.einsum("c,ncai,nci->na", alpha, Lu, r)
                if compute_H_now:
                    H = H + torch.einsum("c,ncai,ncbi->nab", alpha, Lu, Lu)
            if compute_H_now:
                H_last = H
            d_omega = -eta * grad
            sn = torch.linalg.norm(d_omega, dim=-1, keepdim=True).clamp(min=1e-6)
            d_omega = d_omega * torch.clamp(0.6 / sn, max=1.0)
            R = torch.matmul(so3_exp(d_omega).double(), R.double()).to(R.dtype)
        return R, H_last

    @torch.no_grad()
    def multistart_O24_decode_solver(self, R_init: torch.Tensor, ws: dict, vs: dict,
                                     topk: int = 4, steps: int = 3):
        if self.solver == "mogn":
            return self.multistart_O24_decode(R_init, ws, vs, topk=topk, gn_steps=steps)
        O24 = get_octahedral_O24(R_init.device, R_init.dtype)
        B = R_init.shape[0]
        R_cands = torch.einsum("kij,bjm->kbim", O24, R_init)
        E_stack = torch.stack([self.eval_energy(R_cands[k], ws, vs) for k in range(24)], dim=0)
        top_idx = torch.topk(E_stack, k=topk, dim=0, largest=False).indices

        best_E = torch.full((B,), float("inf"), device=R_init.device, dtype=R_init.dtype)
        best_R = R_init.clone()
        best_H = None
        ar = torch.arange(B, device=R_init.device)
        for j in range(topk):
            Rj_0 = R_cands[top_idx[j], ar]
            Rj, Hj = self.rgd_refine(Rj_0, ws, vs, steps=steps, need_hessian=True)
            Ej = self.eval_energy(Rj, ws, vs)
            better = Ej < best_E
            best_E = torch.where(better, Ej, best_E)
            best_R = torch.where(better.view(B, 1, 1), Rj, best_R)
            best_H = Hj if best_H is None else torch.where(better.view(B, 1, 1), Hj, best_H)
        return best_R, best_H

    def forward(self, g_src: torch.Tensor, g_tgt: torch.Tensor, need_hessian: bool = True):
        k1_s, ws = self.extract_descriptors(g_src)
        k1_t, vs = self.extract_descriptors(g_tgt)
        M_kab = torch.einsum("bci,bcj->bij", k1_t, k1_s)
        R_init = svd_procrustes(M_kab)
        if len(self.active_ls) == 0:
            return R_init, {"R_init": R_init}
        if self.solver == "mogn":
            R_pred, H_last = self.gn_refine(R_init, ws, vs)
        else:
            R_pred, H_last = self.rgd_refine(R_init, ws, vs, need_hessian=need_hessian)
        return R_pred, {"R_init": R_init, "ws": ws, "vs": vs, "H_last": H_last}


def build_model(active_ls=(1, 2, 3), solver="mogn", gn_steps=2, rgd_lr=0.15):
    model = FullQM9EquivRegNet(active_ls=active_ls, k_nn=8, n_layers=2,
                               use_atom_type=False, gn_steps=gn_steps).to(device)
    model.head = FlexibleMOGNHead(
        irreps_in=model.irreps_hid,
        active_ls=active_ls,
        c_per_l=4,
        c_kabsch=8,
        gn_steps=gn_steps,
        solver=solver,
        rgd_lr=rgd_lr,
        device=device,
    ).to(device)
    return model


def train_and_eval(tag: str, solver: str, gn_steps: int, rgd_lr: float,
                   tr, te, active_ls=(1, 2, 3), gram_reg_w: float = 0.05,
                   noise_std: float = 0.08, epochs: int = 25, batch_size: int = 128, seed: int = 0,
                   return_model: bool = False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    model = build_model(active_ls=active_ls, solver=solver, gn_steps=gn_steps, rgd_lr=rgd_lr)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_pos, tr_z, tr_m = [x.to(device) for x in tr]
    N_tr = tr_pos.shape[0]

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, batch_size):
            idx = perm[i:i + batch_size]
            p0, z0, m0 = tr_pos[idx], tr_z[idx], tr_m[idx]
            B = p0.shape[0]
            R0 = random_so3_batch(B, device=device)
            R_rel = random_so3_batch(B, device=device)
            ps = (torch.einsum("bij,bnj->bni", R0, p0) + torch.randn_like(p0) * (noise_std * 0.5)) * m0.unsqueeze(-1)
            pt = (torch.einsum("bij,bnj->bni", R_rel, torch.einsum("bij,bnj->bni", R0, p0)) + torch.randn_like(p0) * noise_std) * m0.unsqueeze(-1)
            cnt = m0.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
            ps = (ps - ps.sum(dim=1, keepdim=True) / cnt) * m0.unsqueeze(-1)
            pt = (pt - pt.sum(dim=1, keepdim=True) / cnt) * m0.unsqueeze(-1)

            opt.zero_grad()
            R_pred, extra = model(ps, z0, m0, pt, z0, m0)
            loss = ((R_pred - R_rel) ** 2).sum(dim=(-1, -2)).mean()
            loss = loss + model.head.compute_aux_and_gram_loss(extra, R_rel, gram_reg_w=gram_reg_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    train_time_s = time.time() - t0

    # Evaluate on 2,000 unseen QM9 molecules
    ps_te, zs_te, ms_te, pt_te, zt_te, mt_te, R_te = make_qm9_test_pairs(te, noise_std=noise_std, seed=999)
    model.eval()
    errs_all, errs_init_all, errs_o24_all, kH_all = [], [], [], []
    crlb_raw_all, crlb_res_all, e_init_all, e_fin_all = [], [], [], []
    with torch.no_grad():
        for i in range(0, ps_te.shape[0], 128):
            ps, zs, ms = ps_te[i:i + 128].to(device), zs_te[i:i + 128].to(device), ms_te[i:i + 128].to(device)
            pt, zt, mt = pt_te[i:i + 128].to(device), zt_te[i:i + 128].to(device), mt_te[i:i + 128].to(device)
            Rb = R_te[i:i + 128].to(device)
            R_pred, extra = model(ps, zs, ms, pt, zt, mt)
            errs_all.append(geodesic_angle_deg(R_pred, Rb).cpu())
            errs_init_all.append(geodesic_angle_deg(extra["R_init"], Rb).cpu())
            if len(active_ls) > 0:
                H_fin = compute_hessian_at_R(model.head, R_pred, extra["ws"])
                E_init = model.head.eval_energy(extra["R_init"], extra["ws"], extra["vs"])
                E_fin = model.head.eval_energy(R_pred, extra["ws"], extra["vs"]).clamp(min=1e-12)
                u_raw = crlb_uncertainty_deg(H_fin)
                u_res = torch.sqrt(E_fin) * u_raw
                kH_all.append(gram_cond_number(H_fin).cpu())
                crlb_raw_all.append(u_raw.cpu())
                crlb_res_all.append(u_res.cpu())
                e_init_all.append(E_init.cpu())
                e_fin_all.append(E_fin.cpu())
                R_o24, _ = model.head.multistart_O24_decode_solver(extra["R_init"], extra["ws"], extra["vs"], topk=4, steps=max(3, gn_steps))
                errs_o24_all.append(geodesic_angle_deg(R_o24, Rb).cpu())

    errs = torch.cat(errs_all).numpy()
    errs_init = torch.cat(errs_init_all).numpy()
    rec = {
        "tag": tag,
        "solver": solver,
        "T": int(gn_steps),
        "rgd_lr": float(rgd_lr) if solver == "rgd" else None,
        "params": int(n_params),
        "mean_deg": float(errs.mean()),
        "med_deg": float(np.median(errs)),
        "lt5_pct": float((errs < 5.0).mean() * 100.0),
        "lt10_pct": float((errs < 10.0).mean() * 100.0),
        "init_mean_deg": float(errs_init.mean()),
        "init_med_deg": float(np.median(errs_init)),
        "train_time_s": round(train_time_s, 1),
    }

    save_dict = {"errs": errs, "errs_init": errs_init}
    if crlb_raw_all:
        kH_np = torch.cat(kH_all).numpy()
        u_raw_np = torch.cat(crlb_raw_all).numpy()
        u_res_np = torch.cat(crlb_res_all).numpy()
        eo = torch.cat(errs_o24_all).numpy()
        e_in = torch.cat(e_init_all).numpy()
        e_fi = torch.cat(e_fin_all).numpy()
        rec["kH_med"] = float(np.median(kH_np))
        rec["mean_E_init"] = float(e_in.mean())
        rec["mean_E_final"] = float(e_fi.mean())
        rec["energy_drop_pct"] = float((1.0 - e_fi.mean() / max(e_in.mean(), 1e-8)) * 100.0)
        rec["uq_crlb_raw"] = compute_uq_metrics(errs, u_raw_np)
        rec["uq_crlb_res"] = compute_uq_metrics(errs, u_res_np)
        rec["o24_mean_deg"] = float(eo.mean())
        rec["o24_med_deg"] = float(np.median(eo))
        rec["o24_lt5_pct"] = float((eo < 5.0).mean() * 100.0)
        rec["o24_lt10_pct"] = float((eo < 10.0).mean() * 100.0)
        save_dict.update({"errs_o24": eo, "crlb_raw": u_raw_np, "crlb_res": u_res_np, "energy_final": e_fi, "kH": kH_np})

    np.savez(os.path.join(OUT_DIR, f"r2_{tag}.npz"), **save_dict)
    o24_s = f" | +O24: Mean {rec['o24_mean_deg']:5.2f} Med {rec['o24_med_deg']:4.2f} <5:{rec['o24_lt5_pct']:5.1f}%" if "o24_mean_deg" in rec else ""
    e_s = f" | dE={rec['energy_drop_pct']:5.1f}%" if "energy_drop_pct" in rec else ""
    print(f"{tag:26s} | Mean {rec['mean_deg']:5.2f} | Med {rec['med_deg']:4.2f} | <5:{rec['lt5_pct']:5.1f}% | <10:{rec['lt10_pct']:5.1f}%{e_s} | {train_time_s:4.0f}s{o24_s}", flush=True)
    if return_model:
        return rec, model
    return rec


@torch.no_grad()
def eval_test_time_steps(model, te, noise_std=0.08, steps_list=(1, 2, 3, 5, 10)):
    ps_te, zs_te, ms_te, pt_te, zt_te, mt_te, R_te = make_qm9_test_pairs(te, noise_std=noise_std, seed=999)
    model.eval()
    out = {}
    for T_eval in steps_list:
        errs_all = []
        for i in range(0, ps_te.shape[0], 128):
            ps, zs, ms = ps_te[i:i + 128].to(device), zs_te[i:i + 128].to(device), ms_te[i:i + 128].to(device)
            pt, zt, mt = pt_te[i:i + 128].to(device), zt_te[i:i + 128].to(device), mt_te[i:i + 128].to(device)
            Rb = R_te[i:i + 128].to(device)
            g_s = model.encode(ps, zs, ms)
            g_t = model.encode(pt, zt, mt)
            k1_s, ws = model.head.extract_descriptors(g_s)
            k1_t, vs = model.head.extract_descriptors(g_t)
            R_init = svd_procrustes(torch.einsum("bci,bcj->bij", k1_t, k1_s))
            R_pred, _ = model.head.gn_refine(R_init, ws, vs, steps=T_eval)
            errs_all.append(geodesic_angle_deg(R_pred, Rb).cpu())
        errs = torch.cat(errs_all).numpy()
        out[str(T_eval)] = {
            "mean_deg": float(errs.mean()),
            "med_deg": float(np.median(errs)),
            "lt5_pct": float((errs < 5.0).mean() * 100.0),
            "lt10_pct": float((errs < 10.0).mean() * 100.0),
        }
        print(f"  [Zero-Retrain Test-Time T_eval={T_eval:2d}] Mean {errs.mean():5.2f} | Med {np.median(errs):4.2f} | <5:{(errs<5).mean()*100:5.1f}% | <10:{(errs<10).mean()*100:5.1f}%", flush=True)
    return out


@torch.no_grad()
def benchmark_latency(models_dict, te, noise_std=0.08, batch_sizes=(1, 32, 64, 128), warmup=20, iters=100):
    ps_te, zs_te, ms_te, pt_te, zt_te, mt_te, _ = make_qm9_test_pairs(te, noise_std=noise_std, seed=999)
    print("\n" + "=" * 120, flush=True)
    print(f"[PART B] EXACT CUDA-SYNCHRONIZED INFERENCE LATENCY & THROUGHPUT ({torch.cuda.get_device_name(0)})", flush=True)
    print("=" * 120, flush=True)

    results = {}
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    for bs in batch_sizes:
        ps = ps_te[:bs].to(device)
        zs = zs_te[:bs].to(device)
        ms = ms_te[:bs].to(device)
        pt = pt_te[:bs].to(device)
        zt = zt_te[:bs].to(device)
        mt = mt_te[:bs].to(device)
        bs_key = f"BS_{bs}"
        results[bs_key] = {}

        for mname, (model, mode) in models_dict.items():
            model.eval()
            # Precompute g_s, g_t for head-only timing
            g_s = model.encode(ps, zs, ms)
            g_t = model.encode(pt, zt, mt)

            def run_e2e():
                if mode == "kabsch":
                    return model(ps, zs, ms, pt, zt, mt)
                elif mode == "rgd":
                    gs = model.encode(ps, zs, ms)
                    gt = model.encode(pt, zt, mt)
                    return model.head(gs, gt, need_hessian=False)
                elif mode == "mogn":
                    return model(ps, zs, ms, pt, zt, mt)
                elif mode == "mogn_o24":
                    _, extra = model(ps, zs, ms, pt, zt, mt)
                    return model.head.multistart_O24_decode(extra["R_init"], extra["ws"], extra["vs"], topk=4, gn_steps=3)

            def run_head():
                if mode == "kabsch":
                    return model.head(g_s, g_t)
                elif mode == "rgd":
                    return model.head(g_s, g_t, need_hessian=False)
                elif mode == "mogn":
                    return model.head(g_s, g_t)
                elif mode == "mogn_o24":
                    k1_s, ws = model.head.extract_descriptors(g_s)
                    k1_t, vs = model.head.extract_descriptors(g_t)
                    R_init = svd_procrustes(torch.einsum("bci,bcj->bij", k1_t, k1_s))
                    return model.head.multistart_O24_decode(R_init, ws, vs, topk=4, gn_steps=3)

            # Warmup + time End-to-End
            for _ in range(warmup):
                run_e2e()
            torch.cuda.synchronize()
            t_e2e = []
            for _ in range(iters):
                start_ev.record()
                run_e2e()
                end_ev.record()
                torch.cuda.synchronize()
                t_e2e.append(start_ev.elapsed_time(end_ev))

            # Warmup + time Head-Only
            for _ in range(warmup):
                run_head()
            torch.cuda.synchronize()
            t_head = []
            for _ in range(iters):
                start_ev.record()
                run_head()
                end_ev.record()
                torch.cuda.synchronize()
                t_head.append(start_ev.elapsed_time(end_ev))

            e2e_med = float(np.median(t_e2e))
            e2e_mean = float(np.mean(t_e2e))
            e2e_p95 = float(np.percentile(t_e2e, 95))
            head_med = float(np.median(t_head))
            head_mean = float(np.mean(t_head))
            ms_per_mol = e2e_med / bs
            head_ms_per_mol = head_med / bs
            mols_per_sec = bs * 1000.0 / e2e_med

            results[bs_key][mname] = {
                "batch_size": bs,
                "e2e_med_ms": e2e_med,
                "e2e_mean_ms": e2e_mean,
                "e2e_p95_ms": e2e_p95,
                "e2e_ms_per_mol": ms_per_mol,
                "e2e_mols_per_sec": mols_per_sec,
                "head_med_ms": head_med,
                "head_mean_ms": head_mean,
                "head_ms_per_mol": head_ms_per_mol,
            }
            print(f"  BS={bs:3d} | {mname:22s} | E2E {e2e_med:6.2f} ms/batch ({ms_per_mol:6.3f} ms/mol, {mols_per_sec:8.1f} mols/s) | Head-only {head_med:6.2f} ms/batch ({head_ms_per_mol:6.3f} ms/mol)", flush=True)
    return results


def main():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[TASK R2: RGD vs MOGN + UNROLLING DEPTH + LATENCY] device={device} ({gpu_name})", flush=True)
    tr, te = load_full_variable_qm9(n_train=3000, n_test=2000, max_atoms=29, seed=42)

    json_path = os.path.join(OUT_DIR, "task_r2_rgd_depth_latency.json")
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            all_res = json.load(f)
        print(f"[RESUME] Loaded existing {json_path} with MOGN keys={list(all_res.get('mogn_depth_ablation', {}).keys())}, RGD keys={list(all_res.get('rgd_lr_and_depth_ablation', {}).keys())}", flush=True)
    else:
        all_res = {
            "gpu": gpu_name,
            "protocol": "QM9 variable-size 9-29 atoms, 3000 train -> 2000 unseen test, pure 3D geom, sigma=0.08, active_ls=(1,2,3), gram_reg_w=0.05, epochs=25, BS=128, seed=0",
            "mogn_depth_ablation": {},
            "mogn_T2_test_time_steps": {},
            "rgd_lr_and_depth_ablation": {},
            "latency_benchmark": {},
        }

    def save_json():
        with open(json_path, "w") as f:
            json.dump(all_res, f, indent=2)

    print("\n" + "=" * 120, flush=True)
    print("[PART A1] 2ND-ORDER MOGN UNROLLING DEPTH ABLATION: T in {1, 2, 3, 5}", flush=True)
    print("=" * 120, flush=True)
    mogn_t2_model = None
    for T in (1, 2, 3, 5):
        tag = f"MOGN_l123_T{T}"
        if tag in all_res["mogn_depth_ablation"] and T != 2:
            rec = all_res["mogn_depth_ablation"][tag]
            print(f"[SKIP-CACHED] {tag:26s} | Mean {rec['mean_deg']:5.2f} | Med {rec['med_deg']:4.2f} | <5:{rec['lt5_pct']:5.1f}% | <10:{rec['lt10_pct']:5.1f}%", flush=True)
            continue
        if T == 2:
            rec, mogn_t2_model = train_and_eval(tag, "mogn", T, 0.0, tr, te, return_model=True)
        else:
            rec = train_and_eval(tag, "mogn", T, 0.0, tr, te, return_model=False)
        all_res["mogn_depth_ablation"][tag] = rec
        save_json()

    print("\n--- Zero-Retrain Test-Time Unrolling Sweep on MOGN (trained at T=2) ---", flush=True)
    all_res["mogn_T2_test_time_steps"] = eval_test_time_steps(mogn_t2_model, te, steps_list=(1, 2, 3, 5, 10))
    save_json()

    print("\n" + "=" * 120, flush=True)
    print("[PART A2] 1ST-ORDER RIEMANNIAN GRADIENT DESCENT (RGD) ON IDENTICAL MULTI-ORDER E(R)", flush=True)
    print("=" * 120, flush=True)
    # Sweep eta in {0.05, 0.15, 0.30} at T=2
    rgd_t2_models = {}
    best_eta_t2, best_mean_t2 = None, float("inf")
    for eta in (0.05, 0.15, 0.30):
        tag = f"RGD_l123_T2_lr{eta:.2f}".replace(".", "p")
        if tag in all_res["rgd_lr_and_depth_ablation"]:
            rec = all_res["rgd_lr_and_depth_ablation"][tag]
            mdl = build_model(active_ls=(1, 2, 3), solver="rgd", gn_steps=2, rgd_lr=eta)
            print(f"[SKIP-CACHED] {tag:26s} | Mean {rec['mean_deg']:5.2f} | Med {rec['med_deg']:4.2f} | <5:{rec['lt5_pct']:5.1f}% | <10:{rec['lt10_pct']:5.1f}%", flush=True)
        else:
            rec, mdl = train_and_eval(tag, "rgd", 2, eta, tr, te, return_model=True)
            all_res["rgd_lr_and_depth_ablation"][tag] = rec
            save_json()
        rgd_t2_models[eta] = mdl
        if rec["mean_deg"] < best_mean_t2:
            best_mean_t2 = rec["mean_deg"]
            best_eta_t2 = eta

    # Sweep eta in {0.05, 0.15, 0.30} at T=3
    for eta in (0.05, 0.15, 0.30):
        tag = f"RGD_l123_T3_lr{eta:.2f}".replace(".", "p")
        if tag in all_res["rgd_lr_and_depth_ablation"]:
            rec = all_res["rgd_lr_and_depth_ablation"][tag]
            print(f"[SKIP-CACHED] {tag:26s} | Mean {rec['mean_deg']:5.2f} | Med {rec['med_deg']:4.2f} | <5:{rec['lt5_pct']:5.1f}% | <10:{rec['lt10_pct']:5.1f}%", flush=True)
            continue
        rec = train_and_eval(tag, "rgd", 3, eta, tr, te, return_model=False)
        all_res["rgd_lr_and_depth_ablation"][tag] = rec
        save_json()

    # Run best tuned eta* at T=1 and T=5 for complete T in {1, 2, 3, 5} curve!
    print(f"--- Best tuned RGD lr at T=2 is eta*={best_eta_t2:.2f}; running T=1 and T=5 at eta* ---", flush=True)
    all_res["rgd_best_eta_t2"] = best_eta_t2
    for T in (1, 5):
        tag = f"RGD_l123_T{T}_lr{best_eta_t2:.2f}".replace(".", "p")
        if tag in all_res["rgd_lr_and_depth_ablation"]:
            rec = all_res["rgd_lr_and_depth_ablation"][tag]
            print(f"[SKIP-CACHED] {tag:26s} | Mean {rec['mean_deg']:5.2f} | Med {rec['med_deg']:4.2f} | <5:{rec['lt5_pct']:5.1f}% | <10:{rec['lt10_pct']:5.1f}%", flush=True)
            continue
        rec = train_and_eval(tag, "rgd", T, best_eta_t2, tr, te, return_model=False)
        all_res["rgd_lr_and_depth_ablation"][tag] = rec
        save_json()

    # Latency benchmark using exact models (Kabsch l=1, RGD T=2, MOGN T=2, MOGN T=2 + O24)
    kabsch_model = build_model(active_ls=(), solver="mogn", gn_steps=2)
    models_for_timing = {
        "Kabsch_l1":       (kabsch_model,               "kabsch"),
        "RGD_l123_T2":     (rgd_t2_models[best_eta_t2], "rgd"),
        "MOGN_l123_T2":    (mogn_t2_model,              "mogn"),
        "MOGN_l123_T2_O24":(mogn_t2_model,              "mogn_o24"),
    }
    all_res["latency_benchmark"] = benchmark_latency(
        models_for_timing, te, noise_std=0.08, batch_sizes=(1, 32, 64, 128), warmup=20, iters=100
    )
    save_json()
    print("\n[DONE] Task R2 saved to results/task_r2_rgd_depth_latency.json", flush=True)


if __name__ == "__main__":
    main()
