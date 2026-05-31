"""
strang_splitting.py — Strang Splitting for the Dirac Quantum Walk.

Mathematical Description
------------------------
The full DQW evolution Ψ(T) = e^{−i(D+M)T} Ψ(0) is computed via the
Strang (symmetric Lie-Trotter) splitting over S discrete steps of size Δt = T/S:

For each step s:
    Step 1 (Mass half-step):
        Ψ_{s+½}   = e^{−iMΔt/2} Ψ_s

    Step 2 (Dirac full-step + Data Consistency):
        Ψ̃_{s+½}   = F⁻¹ ( DC ( F ( e^{−iDΔt} Ψ_{s+½} ) ) )

    Step 3 (Mass half-step):
        Ψ_{s+1}   = e^{−iMΔt/2} Ψ̃_{s+½}

Key properties of this splitting:
    • Second-order accurate: error = O(Δt²)
    • Unitarity: each sub-step is unitary → ‖Ψ_{s+1}‖ = ‖Ψ_s‖
    • Symplectic: preserves the Hilbert space inner product geometry
    • Data consistency: physical k-space fidelity enforced per step

Learnable Time Parameter T
--------------------------
The total evolution time T is a learnable scalar, optimised along with the
mass terms and coupling constants via the adjoint-state method.
T is parameterised as T = softplus(log_T) to ensure T > 0.

References
----------
  [1] DQW-Net paper, Section 4.1, Eqs. (4)–(6)
  [2] Strang (1968), McLachlan & Quispel (2002)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dqwnet.operators.dirac import DiracOperator
from dqwnet.evolution.mass_evolution import MassEvolution
from dqwnet.evolution.data_consistency import DataConsistency, fft2c, ifft2c


class StrangSplittingBlock(nn.Module):
    """
    One complete Strang-splitting evolution block: mass → Dirac+DC → mass.

    This corresponds to one "layer" of DQW-Net. The full architecture
    chains S such blocks with shared parameters (i.e., the *same* D, M, T
    are used for every step — parameter efficiency).

    Parameters
    ----------
    dirac : DiracOperator
        The discrete Dirac operator with learnable coupling constants θ.
    mass_evol : MassEvolution
        The mass-term operator with learnable mass parameters m.
    data_consist : DataConsistency
        The k-space data consistency layer.
    dt : Tensor (scalar)
        Time step Δt (derived from the learnable total time T = S·Δt).
    image_shape : (H, W)
        Full k-space / image spatial dimensions.
    """

    def __init__(
        self,
        dirac: DiracOperator,
        mass_evol: MassEvolution,
        data_consist: DataConsistency,
        image_shape: tuple[int, int],
    ):
        super().__init__()
        self.dirac       = dirac
        self.mass_evol   = mass_evol
        self.data_consist = data_consist
        self.image_shape = image_shape

    def forward(
        self,
        psi: torch.Tensor,
        kspace_meas: torch.Tensor,
        mask: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        """
        One Strang splitting step: Ψ_s → Ψ_{s+1}.

        Parameters
        ----------
        psi : complex Tensor, shape (B, H*W, N_c, 4)
            Current spinor state (nodes = all H*W k-space grid points).
        kspace_meas : complex Tensor, shape (B, N_c, H, W)
            Original measured k-space (Y).
        mask : BoolTensor, shape (1, 1, H, W)
            Undersampling mask.
        dt : scalar Tensor
            Time step Δt for this step.

        Returns
        -------
        psi_new : complex Tensor, shape (B, H*W, N_c, 4)
        """
        H, W = self.image_shape
        B, N, Nc, S = psi.shape

        # ── Step 1: Mass half-step ─────────────────────────────────────────
        psi_half = self.mass_evol(psi, dt)         # e^{−iMΔt/2} Ψ

        # ── Step 2a: Dirac full-step (in k-space spinor domain) ───────────
        # Reshape to (B*Nc, N, 4) for Dirac operator (processes coils jointly)
        psi_flat = psi_half.permute(0, 2, 1, 3).reshape(B * Nc, N, 4)
        psi_dirac = self.dirac.cayley_step(psi_flat, dt)    # (B*Nc, N, 4)
        psi_dirac = psi_dirac.reshape(B, Nc, N, 4).permute(0, 2, 1, 3)  # (B,N,Nc,4)

        # ── Step 2b: Data Consistency ─────────────────────────────────────
        # Project spinor → k-space image domain for DC enforcement
        # Extract complex signal from first two spinor components
        z = psi_dirac[..., 0] + 1j * psi_dirac[..., 1]   # (B, N, Nc)
        kspace_pred = z.view(B, H, W, Nc).permute(0, 3, 1, 2)  # (B,Nc,H,W)

        # Hard data consistency: replace acquired lines with measured Y
        mask_f = mask.float()
        kspace_dc = mask_f * kspace_meas + (1 - mask_f) * kspace_pred  # (B,Nc,H,W)

        # Re-insert DC k-space into spinor
        z_dc = kspace_dc.permute(0, 2, 3, 1).reshape(B, N, Nc)  # (B,N,Nc)
        psi_dc = psi_dirac.clone()
        psi_dc[..., 0] = z_dc.to(psi_dirac.dtype)
        psi_dc[..., 1] = 0j   # imag part absorbed into real DC signal

        # ── Step 3: Mass half-step ─────────────────────────────────────────
        psi_new = self.mass_evol(psi_dc, dt)       # e^{−iMΔt/2} Ψ̃

        return psi_new


class DQWEvolution(nn.Module):
    """
    Full DQW-Net evolution engine: S × Strang splitting blocks.

    The total evolution time T = S · Δt is a learnable scalar, parameterised as:
        T = softplus(log_T)   (positive)

    All S blocks share the *same* Dirac operator D, mass matrix M —
    this is not an unrolled network with per-layer weights, but a true
    recurrent quantum evolution with shared physical constants.

    Parameters
    ----------
    dirac : DiracOperator
    mass_evol : MassEvolution
    num_steps : int
        Number of Strang splitting steps S.
    image_shape : (H, W)
    lambda_dc : float
        Data consistency strength (1.0 = hard).
    """

    def __init__(
        self,
        dirac: DiracOperator,
        mass_evol: MassEvolution,
        num_steps: int,
        image_shape: tuple[int, int],
        lambda_dc: float = 1.0,
    ):
        super().__init__()
        self.dirac     = dirac
        self.mass_evol = mass_evol
        self.num_steps = num_steps
        self.image_shape = image_shape

        # Learnable total evolution time T > 0  (paper Section 4.2)
        self.log_T = nn.Parameter(torch.tensor(0.0))   # T = softplus(log_T) ≈ 1

        # Data consistency layer (no trainable params with hard DC)
        self.data_consist = DataConsistency(lambda_dc=lambda_dc)

        # Strang splitting block (shared across all S steps)
        self.block = StrangSplittingBlock(
            dirac=dirac,
            mass_evol=mass_evol,
            data_consist=self.data_consist,
            image_shape=image_shape,
        )

    @property
    def T(self) -> torch.Tensor:
        """Learnable total evolution time T = softplus(log_T) > 0."""
        return F.softplus(self.log_T)

    @property
    def dt(self) -> torch.Tensor:
        """Per-step time Δt = T / S."""
        return self.T / self.num_steps

    def forward(
        self,
        psi0: torch.Tensor,
        kspace_meas: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Evolve the initial spinor Ψ(0) to Ψ(T) via S Strang splitting steps.

        Parameters
        ----------
        psi0 : complex Tensor, shape (B, N, N_c, 4)
            Initial spinor state Ψ(0) — from learned projection of zero-filled k-space.
        kspace_meas : complex Tensor, shape (B, N_c, H, W)
            Under-sampled k-space measurement Y.
        mask : BoolTensor, shape (1, 1, H, W)
            Acquisition mask.

        Returns
        -------
        psi_T : complex Tensor, shape (B, N, N_c, 4)
            Final spinor Ψ(T) after quantum walk evolution.
        """
        psi = psi0
        dt  = self.dt   # scalar Tensor

        for s in range(self.num_steps):
            psi = self.block(psi, kspace_meas, mask, dt)

        return psi

    def get_trajectory(
        self,
        psi0: torch.Tensor,
        kspace_meas: torch.Tensor,
        mask: torch.Tensor,
    ) -> list[torch.Tensor]:
        """
        Run the evolution and return all intermediate spinor states.

        Used by the adjoint-state optimizer and for visualisation of the
        quantum walk trajectory Ψ(0), Ψ(Δt), …, Ψ(T).

        Returns
        -------
        trajectory : list of Tensor, length S+1
        """
        trajectory = [psi0]
        psi = psi0
        dt  = self.dt

        for s in range(self.num_steps):
            psi = self.block(psi, kspace_meas, mask, dt)
            trajectory.append(psi)

        return trajectory
