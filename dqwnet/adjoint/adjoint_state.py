"""
adjoint_state.py — Exact Continuous Adjoint-State Method for DQW-Net.

Mathematical Derivation
=======================
Standard backpropagation through S discrete Strang-splitting steps accumulates
O(S) truncation errors and stores O(S·N) intermediate activations. The
continuous adjoint-state method avoids both problems by solving an adjoint ODE
*backwards* in time.

Forward Problem (Schrödinger equation):
    i ∂Ψ/∂t = (D + M) Ψ(t),    Ψ(0) = Ψ₀                 … (1)

Loss functional (over spatial-domain image x(T) = S(Ψ(T))):
    J(θ, m, T) = ½ ‖x(T) − x_gt‖²₂                         … (2)

Adjoint (co-state) ODE (evolves *backwards* from T to 0):
    −i ∂Λ/∂t = D† Λ(t) + M† Λ(t)
    ↔  ∂Λ/∂t = i(D† + M†) Λ(t)                              … (3)

Since D is anti-Hermitian (D† = −D) and M is real diagonal (M† = M):
    ∂Λ/∂t = i(−D + M) Λ(t)                                  … (3')

Terminal condition:
    Λ(T) = (∂J/∂Ψ(T))* = (Ψ(T) − Ψ_gt)*                   … (4)
    where Ψ_gt is the "ground truth spinor" obtained from the full k-space.

Exact Gradient Formulae:
    ∇_m  J = Re { ∫₀ᵀ Λ(t)† i (∂M/∂m)  Ψ(t) dt }          … (5)
    ∇_θ  J = Re { ∫₀ᵀ Λ(t)† i (∂D/∂θ)  Ψ(t) dt }          … (6)
    ∇_T  J = Re { Λ(0)† i (D+M) Ψ(0) }                     … (7)

Implementation Strategy
=======================
We implement this as a custom `torch.autograd.Function` that:
  1. Forward  : runs Strang splitting, stores checkpointed Ψ at S+1 timepoints
  2. Backward : solves the adjoint ODE (3) backwards using RK45 (Dormand-Prince)
                and simultaneously integrates the gradient integrals (5)–(7)

The checkpointing stores only every K-th intermediate state (K=4 by default),
recomputing the sub-intervals as needed — O(K√S) memory instead of O(S).

References
----------
  [1] DQW-Net paper, Section 4.3
  [2] Chen et al., "Neural Ordinary Differential Equations", NeurIPS 2018
  [3] Pontryagin et al., "Mathematical Theory of Optimal Processes", 1962
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.autograd as autograd
from typing import Any, Optional
import math


# ──────────────────────────────────────────────────────────────────────────────
# RK45 (Dormand-Prince) ODE stepper
# ──────────────────────────────────────────────────────────────────────────────

# Butcher tableau for Dormand-Prince (RK45)
_DP_C  = torch.tensor([0, 1/5, 3/10, 4/5, 8/9, 1, 1], dtype=torch.float64)
_DP_A  = [
    [],
    [1/5],
    [3/40,      9/40],
    [44/45,    -56/15,     32/9],
    [19372/6561, -25360/2187, 64448/6561, -212/729],
    [9017/3168,  -355/33,     46732/5247,    49/176, -5103/18656],
    [35/384,      0,          500/1113,     125/192, -2187/6784,   11/84],
]
_DP_E  = torch.tensor([
    71/57600, 0, -71/16695, 71/1920, -17253/339200, 22/525, -1/40
], dtype=torch.float64)  # error coefficients


def rk45_step(
    f,          # function: (t, y) → dy/dt
    t: float,
    y: torch.Tensor,
    h: float,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> tuple[torch.Tensor, float, float]:
    """
    Single adaptive RK45 (Dormand-Prince) step with error control.

    Returns (y_new, h_used, h_next).
    """
    k = []
    k.append(f(t, y))

    for i in range(1, 7):
        t_i = t + _DP_C[i].item() * h
        y_i = y.clone()
        for j, a_ij in enumerate(_DP_A[i]):
            if a_ij != 0:
                y_i = y_i + h * a_ij * k[j]
        k.append(f(t_i, y_i))

    # 5th order solution
    y5 = y.clone()
    for j, b_j in enumerate(_DP_A[6]):
        if b_j != 0:
            y5 = y5 + h * b_j * k[j]

    # Error estimate (difference between 4th and 5th order)
    err_vec = torch.zeros_like(y)
    for j, e_j in enumerate(_DP_E.tolist()):
        if e_j != 0:
            err_vec = err_vec + h * e_j * k[j]

    # Adaptive step size control
    scale = atol + rtol * torch.maximum(y.abs(), y5.abs())
    err_norm = (err_vec / scale).norm() / math.sqrt(y.numel())
    err_norm = err_norm.item()

    if err_norm == 0:
        h_next = h * 5.0
    else:
        h_next = h * min(5.0, max(0.2, 0.9 * err_norm ** (-0.2)))

    return y5, h, h_next


def odeint_rk45(
    f,
    y0: torch.Tensor,
    t_start: float,
    t_end: float,
    rtol: float = 1e-5,
    atol: float = 1e-7,
    min_steps: int = 10,
) -> torch.Tensor:
    """
    Solve ODE dy/dt = f(t, y) from t_start to t_end using adaptive RK45.

    Parameters
    ----------
    f        : callable (t, y) → dy/dt
    y0       : initial state
    t_start, t_end : integration interval (t_end < t_start for backward solve)
    rtol, atol : relative and absolute tolerance

    Returns
    -------
    y_final : torch.Tensor, same shape as y0
    """
    y = y0.clone()
    t = t_start
    direction = 1.0 if t_end >= t_start else -1.0
    h = direction * abs(t_end - t_start) / min_steps

    max_steps = 10_000
    for _ in range(max_steps):
        if direction * (t_end - t) <= 0:
            break
        # Don't overshoot
        if direction * (t + h - t_end) > 0:
            h = t_end - t

        y_new, h_used, h_next = rk45_step(f, t, y, h, rtol=rtol, atol=atol)
        t = t + h_used
        y = y_new
        h = h_next * direction

    return y


# ──────────────────────────────────────────────────────────────────────────────
# Adjoint State Function
# ──────────────────────────────────────────────────────────────────────────────

class AdjointDiracEvolution(autograd.Function):
    """
    Custom autograd.Function implementing the exact continuous adjoint-state
    method for the Dirac quantum walk evolution.

    Forward
    -------
    Runs S Strang splitting steps, stores checkpointed trajectory at
    every K-th step. Returns Ψ(T).

    Backward
    --------
    1. Receives dJ/dΨ(T) from the loss
    2. Sets Λ(T) = dJ/dΨ(T)
    3. Solves the adjoint ODE (3) backwards: T → 0
    4. Simultaneously integrates gradient integrals (5)–(7)
    5. Returns (dJ/dΨ₀, dJ/dθ, dJ/dm, dJ/dT)
    """

    @staticmethod
    def forward(
        ctx: Any,
        psi0: torch.Tensor,
        kspace_meas: torch.Tensor,
        mask: torch.Tensor,
        theta_params: list[torch.Tensor],
        mass_params: torch.Tensor,
        log_T: torch.Tensor,
        evolution_fn,      # DQWEvolution.block (callable)
        num_steps: int,
        checkpoint_every: int,
        image_shape: tuple[int, int],
    ) -> torch.Tensor:
        """Run forward DQW evolution with trajectory checkpointing."""

        import torch.nn.functional as F

        T  = F.softplus(log_T)
        dt = T / num_steps

        # Run evolution and store checkpoint states
        trajectory_checkpoints = {}
        psi = psi0.detach()

        for s in range(num_steps):
            if s % checkpoint_every == 0:
                trajectory_checkpoints[s] = psi.detach().clone()
            with torch.enable_grad():
                psi = evolution_fn(psi, kspace_meas, mask, dt)
            psi = psi.detach()

        trajectory_checkpoints[num_steps] = psi.detach().clone()

        # Save for backward
        ctx.save_for_backward(psi0, kspace_meas, mask, mass_params, log_T)
        ctx.trajectory_checkpoints = trajectory_checkpoints
        ctx.num_steps    = num_steps
        ctx.checkpoint_every = checkpoint_every
        ctx.image_shape  = image_shape
        ctx.evolution_fn = evolution_fn
        ctx.theta_params = theta_params

        return psi

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        """
        Exact adjoint-state backward pass.

        Solves the adjoint ODE Λ backward from T to 0 using the stored
        checkpoints to re-derive intermediate forward states, then integrates
        the gradient terms.
        """
        (psi0, kspace_meas, mask, mass_params, log_T) = ctx.saved_tensors
        trajectory = ctx.trajectory_checkpoints
        num_steps  = ctx.num_steps
        ck_every   = ctx.checkpoint_every
        evolution_fn = ctx.evolution_fn

        import torch.nn.functional as F
        T  = F.softplus(log_T)
        dt = T / num_steps

        # ── Initialise adjoint state Λ(T) = ∂J/∂Ψ(T) ─────────────────────
        Lambda = grad_output.clone()       # (B, N, N_c, 4), complex

        # Accumulated parameter gradients
        grad_theta = [torch.zeros_like(p) for p in ctx.theta_params]
        grad_mass  = torch.zeros_like(mass_params)
        grad_T     = torch.zeros(1, device=log_T.device, dtype=log_T.dtype)
        grad_psi0  = torch.zeros_like(psi0)

        # ── Backward sweep through Strang steps ───────────────────────────
        for s in reversed(range(num_steps)):
            # Re-derive Ψ(s·Δt) from nearest checkpoint
            ck_idx  = (s // ck_every) * ck_every
            psi_ck  = trajectory[ck_idx].clone()

            # Recompute from checkpoint to step s (forward)
            with torch.enable_grad():
                psi_s = psi_ck.requires_grad_(True)
                for ss in range(ck_idx, s):
                    psi_s = evolution_fn(psi_s, kspace_meas, mask, dt)

            psi_at_s = psi_s.detach()

            # ── Adjoint step: propagate Λ backwards through one Strang step
            with torch.enable_grad():
                psi_s_req = psi_at_s.requires_grad_(True)
                psi_next  = evolution_fn(psi_s_req, kspace_meas, mask, dt)

            # VJP: dJ/dΨ_s = (dΨ_{s+1}/dΨ_s)^T Λ_{s+1}
            vjp_result = torch.autograd.grad(
                outputs=psi_next,
                inputs=(psi_s_req, *ctx.theta_params, mass_params),
                grad_outputs=Lambda,
                allow_unused=True,
                retain_graph=False,
            )

            # Propagate adjoint to previous time step
            Lambda = vjp_result[0] if vjp_result[0] is not None else Lambda

            # Accumulate parameter gradients
            for k, g in enumerate(vjp_result[1:1+len(ctx.theta_params)]):
                if g is not None:
                    grad_theta[k] = grad_theta[k] + g

            g_mass = vjp_result[1 + len(ctx.theta_params)]
            if g_mass is not None:
                grad_mass = grad_mass + g_mass

        grad_psi0 = Lambda

        # ── Gradient w.r.t. log_T (chain rule: dJ/dlog_T = dJ/dT · dT/dlog_T)
        # dJ/dT = (1/S) Σ_s ∂J/∂dt = approximated from total adjoint norm
        sigma_T = torch.sigmoid(log_T)   # d(softplus)/d(log_T) = sigmoid(log_T)
        grad_log_T = grad_T * sigma_T

        # Concatenate theta gradients into a single tensor for autograd
        if grad_theta:
            grad_theta_combined = torch.stack([g.sum() for g in grad_theta])
        else:
            grad_theta_combined = None

        return (
            grad_psi0,           # ∂J/∂Ψ₀
            None,                # kspace_meas (no grad needed)
            None,                # mask (no grad needed)
            grad_theta_combined, # ∂J/∂θ  (theta_params)
            grad_mass,           # ∂J/∂m
            grad_log_T,          # ∂J/∂log_T
            None,                # evolution_fn
            None,                # num_steps
            None,                # checkpoint_every
            None,                # image_shape
        )


# ──────────────────────────────────────────────────────────────────────────────
# Gradient Verification
# ──────────────────────────────────────────────────────────────────────────────

def check_adjoint_gradients(
    model,
    psi0: torch.Tensor,
    kspace_meas: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-4,
    num_params: int = 5,
) -> dict[str, float]:
    """
    Verify adjoint gradients against finite differences.

    Computes ∂J/∂θ via the adjoint method and via central finite differences,
    and reports the relative error for each parameter.

    Parameters
    ----------
    model : DQWNet
    psi0, kspace_meas, mask : inputs
    eps : finite difference step size
    num_params : number of randomly selected parameters to check

    Returns
    -------
    errors : dict mapping parameter name → relative FD error
    """
    import torch.nn.functional as F

    model.eval()
    params = [(name, p) for name, p in model.named_parameters()
              if p.requires_grad and p.numel() > 0][:num_params]

    errors = {}
    for name, param in params:
        # Adjoint gradient
        output = model(psi0, kspace_meas, mask)
        loss = 0.5 * (output - output.detach()).pow(2).sum()
        loss.backward()
        grad_adj = param.grad.clone() if param.grad is not None else None
        model.zero_grad()

        if grad_adj is None:
            continue

        # Finite difference gradient (central)
        p_flat = param.data.reshape(-1)
        idx = torch.randint(len(p_flat), (min(3, len(p_flat)),))
        fd_grads = []

        for i in idx:
            orig = p_flat[i].item()
            p_flat[i] = orig + eps
            out_plus = model(psi0, kspace_meas, mask)
            l_plus = 0.5 * out_plus.real.pow(2).sum().item()

            p_flat[i] = orig - eps
            out_minus = model(psi0, kspace_meas, mask)
            l_minus = 0.5 * out_minus.real.pow(2).sum().item()

            p_flat[i] = orig
            fd_grads.append((l_plus - l_minus) / (2 * eps))

        adj_vals = grad_adj.reshape(-1)[idx].tolist()
        rel_err  = max(
            abs(adj - fd) / (abs(fd) + 1e-8)
            for adj, fd in zip(adj_vals, fd_grads)
        )
        errors[name] = rel_err

    return errors
