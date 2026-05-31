"""
mass_evolution.py — Closed-form mass-term evolution e^{−iMΔt/2}.

Mathematical Background
-----------------------
The mass matrix M = diag(m₁, m₂, m₃, m₄) is a real diagonal 4×4 matrix
acting on the spinor components. Because M is diagonal, the evolution operator
e^{−iMΔt} is computed analytically:

    (e^{−iMΔt})_{kk} = e^{−i mₖ Δt}    (complex scalar, unit magnitude)

This is a per-component phase rotation — no matrix inversion required.

For the Strang splitting, we apply the half-step e^{−iMΔt/2} twice per
full step (once before, once after the Dirac evolution), giving second-order
accuracy in the full operator split.

References
----------
  [1] DQW-Net paper, Eq. (4): Ψ_{s+½} = e^{−iMΔt/2} Ψ_s
  [2] Strang, G., "On the Construction and Comparison of Difference Schemes",
      SIAM J. Numer. Anal., 1968
"""

from __future__ import annotations

import torch
import torch.nn as nn
import math


class MassEvolution(nn.Module):
    """
    Learnable mass-term evolution operator e^{−iMΔt/2}.

    The 4 mass parameters m = [m₁, m₂, m₃, m₄] control the *topological
    energy gap* of the quantum walk. A non-zero mass term allows the walk to
    tunnel through under-sampled (missing) k-space regions without losing
    quantum phase coherence.

    Learnable Parameters
    --------------------
    mass : Tensor (4,)
        The four mass terms m₁…m₄, initialised near zero and unconstrained
        (both positive and negative masses are physically meaningful).

    Forward
    -------
    forward(psi, dt) → e^{−iMΔt/2} Ψ   (half-step evolution)
    """

    def __init__(
        self,
        init_mass: float = 0.1,
        dtype: torch.dtype = torch.complex64,
    ):
        """
        Parameters
        ----------
        init_mass : float
            Initial value of all mass terms. Small positive value gives a
            slight energy gap without disrupting early training.
        dtype : torch.dtype
            Complex dtype for all operations.
        """
        super().__init__()
        self.dtype = dtype
        # Learnable mass terms m₁, m₂, m₃, m₄ ∈ ℝ
        self.mass = nn.Parameter(
            init_mass * torch.ones(4, dtype=torch.float32)
        )

    def forward(self, psi: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """
        Apply the half-step mass evolution Ψ → e^{−iMΔt/2} Ψ.

        Since M is diagonal, this is a per-spinor-component complex phase
        rotation — no matrix multiply needed:

            Ψ_out[..., k] = e^{−i mₖ dt/2} · Ψ[..., k]

        Parameters
        ----------
        psi : complex Tensor, shape (B, N, 4) or (B, N, N_c, 4)
            Spinor field.
        dt : scalar Tensor (positive real)
            Full time step Δt. This function applies the *half* step dt/2.

        Returns
        -------
        psi_out : complex Tensor, same shape as psi
        """
        half_dt = 0.5 * dt   # scalar

        # Phase factors: e^{−i mₖ dt/2} for each spinor component k
        phases = torch.exp(-1j * self.mass.to(psi.dtype) * half_dt.to(psi.dtype))
        # phases: (4,) → broadcast to (..., 4)

        return psi * phases   # element-wise broadcast along last dim

    def get_mass_matrix(self) -> torch.Tensor:
        """Return the diagonal mass matrix M = diag(m₁, m₂, m₃, m₄) ∈ ℝ^{4×4}."""
        return torch.diag(self.mass)

    def get_evolution_matrix(self, dt: float) -> torch.Tensor:
        """
        Return the explicit half-step evolution matrix e^{−iMdt/2} ∈ ℂ^{4×4}.

        Useful for verification and debugging.
        """
        phases = torch.exp(-1j * self.mass * (dt / 2))
        return torch.diag(phases.to(torch.complex64))

    def verify_unitarity(self, dt: float = 0.1) -> bool:
        """Verify that e^{−iMdt/2} is unitary: U†U = I₄."""
        U = self.get_evolution_matrix(dt)
        UdagU = U.conj().T @ U
        I4 = torch.eye(4, dtype=U.dtype)
        is_unitary = torch.allclose(UdagU, I4, atol=1e-6)
        if not is_unitary:
            print(f"Unitarity violation: max error = {(UdagU - I4).abs().max():.2e}")
        return is_unitary
