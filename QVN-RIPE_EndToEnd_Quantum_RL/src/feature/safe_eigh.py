"""Memory-safe, cuSOLVER-free Differentiable Symmetric Eigensolver (Cyclic Jacobi + Implicit Spectral Backward).

Solves the PyTorch 2.x + CUDA 12/13 cuSOLVER batched workspace OOM bug (where
torch.linalg.eigh / eigvalsh attempts to allocate 50-90+ GiB on large batches of
tiny 6x6 / 8x8 SPD density matrices), while also preventing NaN gradients on
degenerate (repeated) eigenvalues via Lorentzian broadening.
"""

from __future__ import annotations
from contextlib import nullcontext
from typing import Tuple
import torch


def amp_autocast(device_type: str = "cuda", enabled: bool = True, dtype: torch.dtype = torch.float16):
    """Cross-version AMP autocast without PyTorch 2.4+ deprecation warnings."""
    if not enabled:
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast(device_type=device_type, enabled=False)
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device_type, enabled=True, dtype=dtype)
    return torch.cuda.amp.autocast(enabled=True, dtype=dtype)


def make_grad_scaler(enabled: bool = True):
    """Cross-version GradScaler without PyTorch 2.4+ deprecation warnings."""
    if not enabled:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


@torch.no_grad()
def _jacobi_eigh_forward_impl(A_flat: torch.Tensor, num_sweeps: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch batched Cyclic Jacobi eigensolver on (M, r, r) fp32 symmetric matrices.
    Uses ZERO cuSOLVER workspace and ZERO autograd intermediates.
    """
    r = A_flat.shape[-1]
    M = (0.5 * (A_flat + A_flat.transpose(-2, -1))).clone()
    B = M.shape[0]
    V = torch.eye(r, device=M.device, dtype=torch.float32).unsqueeze(0).expand(B, r, r).clone()

    for _ in range(num_sweeps):
        for p in range(r):
            for q in range(p + 1, r):
                app = M[:, p, p]
                aqq = M[:, q, q]
                apq = M[:, p, q]
                mask = apq.abs() > 1e-10
                if not mask.any():
                    continue
                tau = (aqq - app) / (2.0 * apq.abs().clamp(min=1e-12)) * torch.where(apq >= 0, 1.0, -1.0)
                t = torch.where(
                    mask,
                    torch.where(tau >= 0, 1.0, -1.0) / (tau.abs() + torch.sqrt(1.0 + tau * tau)),
                    torch.zeros_like(apq),
                )
                c = torch.rsqrt(1.0 + t * t)
                s = t * c
                cu, su = c.unsqueeze(-1), s.unsqueeze(-1)

                mp = M[:, :, p].clone()
                mq = M[:, :, q].clone()
                M[:, :, p] = cu * mp - su * mq
                M[:, :, q] = su * mp + cu * mq

                mp_r = M[:, p, :].clone()
                mq_r = M[:, q, :].clone()
                M[:, p, :] = cu * mp_r - su * mq_r
                M[:, q, :] = su * mp_r + cu * mq_r

                vp = V[:, :, p].clone()
                vq = V[:, :, q].clone()
                V[:, :, p] = cu * vp - su * vq
                V[:, :, q] = su * vp + cu * vq

    evals = M.diagonal(dim1=-2, dim2=-1)
    evals, idx = torch.sort(evals, dim=-1)
    V = torch.gather(V, -1, idx.unsqueeze(-2).expand_as(V))
    return evals, V


class SafeSymEighFn(torch.autograd.Function):
    """Chunked, cuSOLVER-free differentiable symmetric eigendecomposition for tiny SPD matrices."""

    @staticmethod
    def forward(ctx, A: torch.Tensor, num_sweeps: int = 5, chunk_size: int = 16384):
        orig_shape = A.shape[:-2]
        r = A.shape[-1]
        A_flat = A.reshape(-1, r, r).float()
        N = A_flat.shape[0]
        if N <= chunk_size:
            evals, evecs = _jacobi_eigh_forward_impl(A_flat, num_sweeps=num_sweeps)
        else:
            ev_list, vec_list = [], []
            for start in range(0, N, chunk_size):
                ev_c, vec_c = _jacobi_eigh_forward_impl(A_flat[start:start + chunk_size], num_sweeps=num_sweeps)
                ev_list.append(ev_c)
                vec_list.append(vec_c)
            evals = torch.cat(ev_list, dim=0)
            evecs = torch.cat(vec_list, dim=0)
        evals = evals.reshape(*orig_shape, r)
        evecs = evecs.reshape(*orig_shape, r, r)
        ctx.save_for_backward(evals, evecs)
        ctx.orig_dtype = A.dtype
        return evals, evecs

    @staticmethod
    def backward(ctx, grad_evals, grad_evecs):
        evals, evecs = ctx.saved_tensors
        r = evals.shape[-1]
        grad_inner = torch.zeros_like(evecs)
        if grad_evals is not None:
            grad_inner = grad_inner + torch.diag_embed(grad_evals.float())
        if grad_evecs is not None:
            diff = evals.unsqueeze(-2) - evals.unsqueeze(-1)
            F_mat = diff / (diff * diff + 1e-12)
            eye = torch.eye(r, device=evals.device, dtype=torch.float32)
            F_mat = F_mat * (1.0 - eye)
            vt_gv = torch.matmul(evecs.transpose(-2, -1), grad_evecs.float())
            grad_inner = grad_inner + F_mat * vt_gv
        grad_A = torch.matmul(torch.matmul(evecs, grad_inner), evecs.transpose(-2, -1))
        grad_A = 0.5 * (grad_A + grad_A.transpose(-2, -1))
        return grad_A.to(ctx.orig_dtype), None, None


def safe_eigh(A: torch.Tensor, num_sweeps: int = 5, chunk_size: int = 16384) -> Tuple[torch.Tensor, torch.Tensor]:
    """Drop-in memory-safe replacement for torch.linalg.eigh on tiny SPD matrices (r <= 16)."""
    return SafeSymEighFn.apply(A, num_sweeps, chunk_size)


def safe_eigvalsh(A: torch.Tensor, num_sweeps: int = 5, chunk_size: int = 16384) -> torch.Tensor:
    """Drop-in memory-safe replacement for torch.linalg.eigvalsh on tiny SPD matrices (r <= 16)."""
    evals, _ = SafeSymEighFn.apply(A, num_sweeps, chunk_size)
    return evals
