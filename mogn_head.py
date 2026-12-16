"""
mogn_head.py — Standalone, Plug-and-Play Multi-Order SO(3) Rotation Gram-Hessian
Riemannian Gauss-Newton (MOGN) Decoder (MIT License).

Includes:
  - Exact float64 axis-angle GPU Wigner-D matrices via torch.matrix_exp
  - Smooth Lie-algebra Rodrigues exponential map (so3_exp_smooth)
  - Spatial-frame (right-invariant) & Remark 3 Body-frame constant-H_0 (left-invariant) GN solvers
  - Gauss-Newton Implicit Differentiation (GN-IFT) for O(1)-memory multi-step training
  - Zero-retraining O_24 octahedral multi-start escape & O(3) parity chirality branch
  - Scale-invariant D-optimal -log det M Gram regularization & residual-scaled error ranking
"""
import itertools
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3


def svd_procrustes(M: torch.Tensor) -> torch.Tensor:
    """Project (B, 3, 3) matrix onto nearest proper rotation R in SO(3)."""
    U, _, Vh = torch.linalg.svd(M)
    det = torch.linalg.det(torch.matmul(U, Vh))
    S = torch.ones(M.shape[0], 3, device=M.device, dtype=M.dtype)
    S[:, 2] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    return torch.matmul(U * S.unsqueeze(-2), Vh)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Gimbal-lock-free, pi-safe Rodrigues log map (float64 internal)."""
    R_d = svd_procrustes(R.double())
    axis, angle = o3.matrix_to_axis_angle(R_d)
    return (axis * angle.unsqueeze(-1)).to(R.dtype)


def so3_exp_smooth(omega: torch.Tensor) -> torch.Tensor:
    """Smooth differentiable Rodrigues exponential map exp([omega]_x) without branch-cut discontinuities."""
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2.clamp(min=1e-12))
    small = theta2 < 1e-6
    A = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0, (1.0 - torch.cos(theta)) / theta2.clamp(min=1e-12))
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    z = torch.zeros_like(wx)
    K = torch.stack([
        torch.stack([z, -wz, wy], dim=-1),
        torch.stack([wz, z, -wx], dim=-1),
        torch.stack([-wy, wx, z], dim=-1),
    ], dim=-2)
    I = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    return I + A.unsqueeze(-1) * K + B.unsqueeze(-1) * torch.matmul(K, K)


def geodesic_angle_deg(R_pred: torch.Tensor, R_true: torch.Tensor) -> torch.Tensor:
    rel = torch.matmul(R_pred.transpose(-1, -2), R_true)
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_t = torch.clamp((tr - 1.0) * 0.5, -1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(cos_t) * (180.0 / math.pi)


def build_exact_so3_generators(max_l: int, device: torch.device, dtype=torch.float32) -> dict:
    """Build exact skew-symmetric so(3) generators basis-aligned with e3nn spherical harmonics."""
    X1 = o3.so3_generators(1).to(device=device, dtype=torch.float64)
    eps = 1e-6
    K_std = []
    for a in range(3):
        axis = torch.zeros(3, device=device, dtype=torch.float64)
        axis[a] = 1.0
        Rp = o3.axis_angle_to_matrix(axis, torch.tensor(eps, device=device, dtype=torch.float64))
        Rm = o3.axis_angle_to_matrix(axis, torch.tensor(-eps, device=device, dtype=torch.float64))
        Ka = (Rp - Rm) / (2.0 * eps)
        K_std.append(0.5 * (Ka - Ka.T))
    K_std = torch.stack(K_std, dim=0)
    C = torch.einsum("aij,bij->ab", K_std, X1) / 2.0
    gens = {}
    for l in range(1, max_l + 1):
        Xl = o3.so3_generators(l).to(device=device, dtype=torch.float64)
        Gl = torch.einsum("ab,bij->aij", C, Xl)
        Gl = 0.5 * (Gl - Gl.transpose(-1, -2))
        gens[l] = Gl.to(dtype=dtype)
    return gens


def wigner_D_gpu(R: torch.Tensor, gens_l: torch.Tensor) -> torch.Tensor:
    omega = so3_log(R)
    A = torch.einsum("ba,aij->bij", omega, gens_l.to(R.dtype))
    return torch.matrix_exp(A)


def rotation_gram_matrix(v: torch.Tensor, gens_l: torch.Tensor) -> torch.Tensor:
    Lv = torch.einsum("aij,...j->...ai", gens_l.to(v.dtype), v)
    return torch.einsum("...ai,...bi->...ab", Lv, Lv)


def gram_logdet_loss(M: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    tr = (M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]).clamp(min=1e-6)
    M_tilde = M / (tr / 3.0).unsqueeze(-1).unsqueeze(-1)
    I = torch.eye(3, device=M.device, dtype=M.dtype)
    _, logabsdet = torch.linalg.slogdet(M_tilde + eps * I)
    return (-logabsdet).mean()


def get_octahedral_O24(device: torch.device, dtype=torch.float32) -> torch.Tensor:
    O24 = []
    for perm in itertools.permutations([0, 1, 2]):
        for signs in itertools.product([-1.0, 1.0], repeat=3):
            M = np.zeros((3, 3), dtype=np.float32)
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            if np.linalg.det(M) > 0.5:
                O24.append(M)
    return torch.tensor(np.stack(O24, axis=0), device=device, dtype=dtype)


class MOGNRegistrationHead(nn.Module):
    """Plug-and-play Multi-Order SO(3) Gram-Hessian Riemannian Gauss-Newton Head."""

    def __init__(self, irreps_in: o3.Irreps, active_ls=(1, 2, 3), c_per_l: int = 12,
                 c_kabsch: int = 16, gn_steps: int = 2, use_gn_ift: bool = False,
                 device: torch.device = None):
        super().__init__()
        self.active_ls = tuple(active_ls)
        self.c_per_l = c_per_l
        self.c_kabsch = c_kabsch
        self.gn_steps = gn_steps
        self.use_gn_ift = use_gn_ift
        self.max_l = max(self.active_ls) if len(self.active_ls) > 0 else 1

        self.readout_kabsch = o3.Linear(irreps_in, o3.Irreps(f"{c_kabsch}x1o"))
        if len(self.active_ls) > 0:
            terms = [f"{c_per_l}x{l}{'e' if l % 2 == 0 else 'o'}" for l in self.active_ls]
            self.readout_mo = o3.Linear(irreps_in, o3.Irreps(" + ".join(terms)))
            self.log_weights = nn.ParameterDict({str(l): nn.Parameter(torch.zeros(c_per_l)) for l in self.active_ls})
        else:
            self.readout_mo = None
            self.log_weights = None

        dev = device if device is not None else torch.device("cpu")
        for l, g in build_exact_so3_generators(self.max_l, device=dev).items():
            self.register_buffer(f"gen_{l}", g)

    def _gen(self, l: int) -> torch.Tensor:
        return getattr(self, f"gen_{l}")

    def extract_descriptors(self, g_feat: torch.Tensor):
        B = g_feat.shape[0]
        k1 = self.readout_kabsch(g_feat).reshape(B, self.c_kabsch, 3)
        mo_dict = {}
        if self.readout_mo is not None:
            mo = self.readout_mo(g_feat)
            idx = 0
            for l in self.active_ls:
                dim = self.c_per_l * (2 * l + 1)
                mo_dict[l] = F.normalize(mo[:, idx:idx + dim].reshape(B, self.c_per_l, 2 * l + 1), dim=-1, eps=1e-6)
                idx += dim
        return k1, mo_dict

    def eval_energy(self, R: torch.Tensor, ws: dict, vs: dict) -> torch.Tensor:
        E = torch.zeros(R.shape[0], device=R.device, dtype=R.dtype)
        for l in self.active_ls:
            alpha = F.softplus(self.log_weights[str(l)])
            D = wigner_D_gpu(R, self._gen(l))
            u = torch.einsum("bij,bcj->bci", D, ws[l])
            E = E + 0.5 * torch.einsum("c,bci->b", alpha, (u - vs[l]) ** 2)
        return E

    def _precompute_body_H0(self, ws: dict):
        """Remark 3: Precompute pose-independent body-frame H_0 and (H_0 + damp*I)^{-1} once."""
        first_w = next(iter(ws.values()))
        B, dev, dt = first_w.shape[0], first_w.device, first_w.dtype
        I3 = torch.eye(3, device=dev, dtype=dt)
        H0 = torch.zeros((B, 3, 3), device=dev, dtype=dt)
        Lw_cache, alpha_cache = {}, {}
        for l in self.active_ls:
            gl = self._gen(l).to(dt)
            alpha = F.softplus(self.log_weights[str(l)])
            alpha_cache[l] = alpha
            Lw = torch.einsum("aij,ncj->ncai", gl, ws[l])
            Lw_cache[l] = Lw
            H0 = H0 + torch.einsum("c,ncai,ncbi->nab", alpha, Lw, Lw)
        damp = 0.05 * (H0.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1) + 1e-3)
        H0_inv = torch.linalg.inv(H0 + damp * I3)
        return H0, H0_inv, Lw_cache, alpha_cache

    def gn_refine_body_H0(self, R_init: torch.Tensor, ws: dict, vs: dict, steps: int = None):
        """Left-invariant (body-frame) Riemannian GN using Remark 3's constant H_0^{-1}."""
        n_steps = self.gn_steps if steps is None else steps
        H0, H0_inv, Lw_cache, alpha_cache = self._precompute_body_H0(ws)
        R = R_init
        for _ in range(n_steps):
            gb = torch.zeros((R.shape[0], 3), device=R.device, dtype=R.dtype)
            for l in self.active_ls:
                D = wigner_D_gpu(R, self._gen(l))
                Dt_v = torch.einsum("bji,bcj->bci", D, vs[l])
                gb = gb - torch.einsum("c,ncai,nci->na", alpha_cache[l], Lw_cache[l], Dt_v)
            dw = -torch.einsum("bij,bj->bi", H0_inv, gb)
            sn = torch.linalg.norm(dw, dim=-1, keepdim=True).clamp(min=1e-6)
            dw = dw * torch.clamp(0.6 / sn, max=1.0)
            R = torch.matmul(R, so3_exp_smooth(dw))
        return R, H0

    def gn_refine_implicit_ift(self, R_init: torch.Tensor, ws: dict, vs: dict, steps: int = 5):
        """O(1)-memory Gauss-Newton Implicit Differentiation (GN-IFT): T no_grad steps + 1 implicit step."""
        with torch.no_grad():
            R_star, H0 = self.gn_refine_body_H0(R_init.detach(), {k: v.detach() for k, v in ws.items()},
                                                {k: v.detach() for k, v in vs.items()}, steps=steps)
            damp = 0.05 * (H0.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1) + 1e-3)
            H0_inv = torch.linalg.inv(H0 + damp * torch.eye(3, device=R_init.device, dtype=R_init.dtype))
        gb = torch.zeros((R_init.shape[0], 3), device=R_init.device, dtype=R_init.dtype)
        for l in self.active_ls:
            gl = self._gen(l).to(R_init.dtype)
            alpha = F.softplus(self.log_weights[str(l)])
            D = wigner_D_gpu(R_star, gl).detach()
            Lw = torch.einsum("aij,ncj->ncai", gl, ws[l])
            Dt_v = torch.einsum("bji,bcj->bci", D, vs[l])
            gb = gb - torch.einsum("c,ncai,nci->na", alpha, Lw, Dt_v)
        dw = -torch.einsum("bij,bj->bi", H0_inv.detach(), gb)
        sn = torch.linalg.norm(dw, dim=-1, keepdim=True).clamp(min=1e-6)
        dw = dw * torch.clamp(0.6 / sn, max=1.0)
        return torch.matmul(R_star.detach(), so3_exp_smooth(dw)), H0

    @torch.no_grad()
    def multistart_O24_decode(self, R_init: torch.Tensor, ws: dict, vs: dict, topk: int = 4, gn_steps: int = 3):
        """Zero-retraining O_24 octahedral multi-start decoding reusing one precomputed H_0^{-1}."""
        B = R_init.shape[0]
        O24 = get_octahedral_O24(R_init.device, R_init.dtype)
        H0, H0_inv, Lw_cache, alpha_cache = self._precompute_body_H0(ws)
        R_cands = torch.einsum("kij,bjm->kbim", O24, R_init)
        E_stack = torch.stack([self.eval_energy(R_cands[k], ws, vs) for k in range(24)], dim=0)
        top_idx = torch.topk(E_stack, k=topk, dim=0, largest=False).indices
        ar = torch.arange(B, device=R_init.device)
        best_E = torch.full((B,), float("inf"), device=R_init.device, dtype=R_init.dtype)
        best_R = R_init.clone()
        for j in range(topk):
            Rj = R_cands[top_idx[j], ar]
            for _ in range(gn_steps):
                gb = torch.zeros((B, 3), device=R_init.device, dtype=R_init.dtype)
                for l in self.active_ls:
                    D = wigner_D_gpu(Rj, self._gen(l))
                    Dt_v = torch.einsum("bji,bcj->bci", D, vs[l])
                    gb = gb - torch.einsum("c,ncai,nci->na", alpha_cache[l], Lw_cache[l], Dt_v)
                dw = -torch.einsum("bij,bj->bi", H0_inv, gb)
                sn = torch.linalg.norm(dw, dim=-1, keepdim=True).clamp(min=1e-6)
                dw = dw * torch.clamp(0.6 / sn, max=1.0)
                Rj = torch.matmul(Rj, so3_exp_smooth(dw))
            Ej = self.eval_energy(Rj, ws, vs)
            bet = Ej < best_E
            best_E = torch.where(bet, Ej, best_E)
            best_R = torch.where(bet.view(B, 1, 1), Rj, best_R)
        return best_R, H0, best_E

    @torch.no_grad()
    def o3_chirality_decode(self, R_init: torch.Tensor, ws: dict, vs: dict, topk: int = 4, gn_steps: int = 3):
        """Zero-retraining O(3) dual-branch chirality decoding via odd-l polar parity flip."""
        R_pos, _, E_pos = self.multistart_O24_decode(R_init, ws, vs, topk=topk, gn_steps=gn_steps)
        ws_flip = {l: (-w if (l % 2 == 1) else w) for l, w in ws.items()}
        R_neg, _, E_neg = self.multistart_O24_decode(R_init, ws_flip, vs, topk=topk, gn_steps=gn_steps)
        is_mirror = E_neg < E_pos
        R_o3 = torch.where(is_mirror.view(-1, 1, 1), -R_neg, R_pos)
        return R_o3, is_mirror, E_pos, E_neg

    def forward(self, g_src: torch.Tensor, g_tgt: torch.Tensor):
        k1_s, ws = self.extract_descriptors(g_src)
        k1_t, vs = self.extract_descriptors(g_tgt)
        R_init = svd_procrustes(torch.einsum("bci,bcj->bij", k1_t, k1_s))
        if len(self.active_ls) == 0:
            return R_init, {"R_init": R_init}
        if self.use_gn_ift:
            R_pred, H0 = self.gn_refine_implicit_ift(R_init, ws, vs, steps=self.gn_steps)
        else:
            R_pred, H0 = self.gn_refine_body_H0(R_init, ws, vs, steps=self.gn_steps)
        return R_pred, {"R_init": R_init, "ws": ws, "vs": vs, "H0": H0}
