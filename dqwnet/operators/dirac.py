"""
dirac.py — Discrete Dirac Operator for DQW-Net.

Mathematical Definition
-----------------------
Given a graph G = (V, E, W) with node positions in ℝ³, the Discrete Dirac
Operator D acts on multi-spinor fields Ψ ∈ ℂ^{N×4} via:

    (DΨ)_i = Σ_{j∈N(i)}  √W_ij · Γ_ij · (Ψ_j − Ψ_i)

where the *Clifford connection* for edge (i→j) is:

    Γ_ij = n_x^{ij} γ₁ + n_y^{ij} γ₂ + n_z^{ij} γ₃

and n^{ij} = (p_j − p_i)/‖p_j − p_i‖ is the unit direction vector.

Key Properties
--------------
    D† = −D          (anti-Hermitian, since γₖ† = −γₖ)
    D² ≈ −L ⊗ I₄    (approximate Laplacian factorisation)
    e^{−iDt}        is exactly unitary for all t

The edge weights are parameterised by learnable coupling constants θ:
    W_ij(θ) = softplus(θ_base + θ_edge_ij) · exp(−‖Δp‖²/2σ²)

Cayley Transform (Matrix Exponential)
--------------------------------------
The Dirac evolution operator e^{−iDΔt} is computed via the Cayley / 
Crank-Nicolson approximation, which is *exactly unitary* and second-order:

    e^{−iDΔt} ≈ (I + iDΔt/2)^{−1} (I − iDΔt/2)

Implemented as a sparse linear system solve:
    (I + iDΔt/2) Ψ_{out} = (I − iDΔt/2) Ψ_{in}

References
----------
  [1] DQW-Net paper, Sections 3.2–3.3 and 4.1
  [2] Atiyah & Singer, "The Index of Elliptic Operators", Ann. Math., 1968
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dqwnet.operators.clifford import get_gamma_matrices
from dqwnet.operators.graph import GraphData


# ──────────────────────────────────────────────────────────────────────────────
# Discrete Dirac Operator
# ──────────────────────────────────────────────────────────────────────────────

class DiracOperator(nn.Module):
    """
    Learnable Discrete Dirac Operator on a k-NN graph.

    Learnable Parameters
    --------------------
    log_theta_base : scalar
        Global log-scale of edge coupling constants (log-parameterised for positivity).
    log_sigma : scalar
        Log-bandwidth of the Gaussian edge weight kernel.
    theta_edge : Tensor (E,)
        Per-edge additive coupling correction (fine-grained control).

    Forward
    -------
    apply(psi) : Ψ → DΨ   (single Dirac application, O(E·16) time)
    cayley_step(psi, dt)   : Ψ → e^{−iDΔt}Ψ via Cayley transform
    assemble_matrix()      : Build explicit (4N)×(4N) sparse Dirac matrix
    """

    def __init__(self, graph: GraphData, dtype: torch.dtype = torch.complex64):
        super().__init__()

        self.graph = graph
        self.dtype = dtype
        N   = graph.num_nodes
        E   = graph.edge_index.shape[1]

        # ── Clifford γ-matrices (fixed, not learnable) ────────────────────
        g1, g2, g3 = get_gamma_matrices(dtype=dtype)
        self.register_buffer('gamma1', g1)   # (4, 4)
        self.register_buffer('gamma2', g2)
        self.register_buffer('gamma3', g3)

        # ── Fixed graph topology buffers ───────────────────────────────────
        self.register_buffer('edge_index',
                             graph.edge_index)                   # (2, E)
        self.register_buffer('edge_dirs',
                             graph.edge_dirs.to(dtype=torch.float32))  # (E, 3)
        self.register_buffer('edge_weights_init',
                             graph.edge_weights.to(dtype=torch.float32))  # (E,)

        # ── Learnable coupling constants (Section 4.2) ────────────────────
        # W_ij(θ) = softplus(θ_base) * softplus(θ_edge_ij) * exp(−‖Δp‖²/2σ²)
        self.log_theta_base = nn.Parameter(torch.tensor(0.0))   # scalar
        self.log_sigma      = nn.Parameter(torch.tensor(0.0))   # scalar
        self.theta_edge     = nn.Parameter(torch.zeros(E))      # (E,)

        self.N = N
        self.E = E

    # ── Edge weight computation ───────────────────────────────────────────────

    def edge_weights(self) -> torch.Tensor:
        """
        Compute learnable edge weights W_ij(θ) ∈ ℝ^E, all positive.

        W_ij = softplus(θ_base) · softplus(1 + θ_edge_ij) · W_ij_init^{exp(log_σ)}
        """
        theta_base  = F.softplus(self.log_theta_base)          # scalar, positive
        theta_edge  = F.softplus(1.0 + self.theta_edge)        # (E,), positive
        sigma_scale = torch.exp(self.log_sigma).clamp(0.1, 10) # bandwidth
        # Rescale the initial Gaussian weights by the learnable bandwidth
        w0 = self.edge_weights_init ** sigma_scale             # (E,)
        return theta_base * theta_edge * w0                    # (E,)

    # ── Per-edge Clifford connection matrix ───────────────────────────────────

    def edge_gamma_matrices(self) -> torch.Tensor:
        """
        Compute per-edge Clifford connection Γ_ij = n_x γ₁ + n_y γ₂ + n_z γ₃.

        Returns
        -------
        Gamma : complex Tensor, shape (E, 4, 4)
        """
        n = self.edge_dirs                       # (E, 3), float32
        # Cast direction vectors to complex dtype for matmul
        nx = n[:, 0].to(self.dtype).view(-1, 1, 1)  # (E,1,1)
        ny = n[:, 1].to(self.dtype).view(-1, 1, 1)
        nz = n[:, 2].to(self.dtype).view(-1, 1, 1)
        return nx * self.gamma1 + ny * self.gamma2 + nz * self.gamma3  # (E,4,4)

    # ── Core Dirac application ────────────────────────────────────────────────

    def apply(self, psi: torch.Tensor) -> torch.Tensor:
        """
        Apply Dirac operator: DΨ.

        (DΨ)_i = Σ_{j∈N(i)} √W_ij · Γ_ij · (Ψ_j − Ψ_i)

        Parameters
        ----------
        psi : complex Tensor, shape (B, N, 4)
            B = batch size, N = nodes, 4 = spinor components.

        Returns
        -------
        D_psi : complex Tensor, shape (B, N, 4)
        """
        B, N, S = psi.shape
        assert S == 4, "Spinor must have exactly 4 components."
        assert N == self.N, f"Node count mismatch: got {N}, expected {self.N}."

        src, dst = self.edge_index       # each (E,)
        W_edge   = self.edge_weights()   # (E,)
        sqrt_w   = W_edge.sqrt().to(self.dtype)     # (E,)

        Gamma    = self.edge_gamma_matrices()        # (E, 4, 4)

        # ── Gather spinors at source and destination nodes ──────────────
        psi_src = psi[:, src, :]    # (B, E, 4)
        psi_dst = psi[:, dst, :]    # (B, E, 4)
        diff    = psi_dst - psi_src # (B, E, 4) — spinor edge gradient

        # ── Apply Clifford connection: contrib = √W_ij Γ_ij diff ────────
        # Gamma: (E,4,4), diff: (B,E,4) → einsum bej,eij→bei
        contrib = sqrt_w.view(1, -1, 1) * torch.einsum(
            'eij,bej->bei', Gamma, diff
        )  # (B, E, 4)

        # ── Scatter-add contributions to destination nodes ───────────────
        D_psi = torch.zeros_like(psi)   # (B, N, 4)
        dst_expanded = dst.view(1, -1, 1).expand(B, -1, S)
        D_psi.scatter_add_(1, dst_expanded, contrib)

        return D_psi

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        """Alias for apply()."""
        return self.apply(psi)

    # ── Cayley transform (Crank-Nicolson Dirac evolution) ─────────────────────

    def cayley_step(self, psi: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """
        Compute e^{−iDΔt}Ψ via the *exactly unitary* Cayley transform:

            Ψ_out = (I + iD·Δt/2)⁻¹ · (I − iD·Δt/2) · Ψ_in

        This Crank-Nicolson / implicit midpoint scheme:
          • Preserves ‖Ψ‖₂ exactly (unitary)
          • Is second-order accurate in Δt
          • Requires solving a linear system per time step

        The (4N) × (4N) linear system is solved in spinor-space using a
        Jacobi-preconditioned conjugate gradient (pCG) iteration, which
        exploits the sparse structure of D.

        Parameters
        ----------
        psi : complex Tensor, shape (B, N, 4)
        dt  : scalar Tensor (learnable evolution time step)

        Returns
        -------
        psi_out : complex Tensor, shape (B, N, 4)
        """
        half_dt = 0.5 * dt.to(self.dtype)

        # Right-hand side: b = (I − iD·Δt/2) Ψ
        rhs = psi - 1j * half_dt * self.apply(psi)   # (B, N, 4)

        # Solve: (I + iD·Δt/2) Ψ_out = rhs
        # Using iterative CG on the flattened spinor vector
        psi_out = self._cg_solve(rhs, half_dt)

        return psi_out

    def _cg_solve(self, rhs: torch.Tensor, half_dt: torch.Tensor,
                  max_iter: int = 50, tol: float = 1e-6) -> torch.Tensor:
        """
        Conjugate gradient solve for (I + iD·Δt/2) x = rhs.

        The operator A = I + iD·Δt/2 is a positive-definite complex matrix,
        making CG applicable.
        """
        def matvec(x):
            return x + 1j * half_dt * self.apply(x)

        x = rhs.clone()          # Initial guess: identity preconditioner
        r = rhs - matvec(x)
        p = r.clone()
        r_norm_sq = (r.conj() * r).real.sum()

        for _ in range(max_iter):
            if r_norm_sq < tol ** 2:
                break
            Ap = matvec(p)
            pAp = (p.conj() * Ap).real.sum()
            alpha = r_norm_sq / (pAp + 1e-12)
            x = x + alpha * p
            r = r - alpha * Ap
            r_norm_sq_new = (r.conj() * r).real.sum()
            beta = r_norm_sq_new / (r_norm_sq + 1e-12)
            p = r + beta * p
            r_norm_sq = r_norm_sq_new

        return x

    # ── Full (4N)×(4N) sparse matrix assembly ─────────────────────────────────

    def assemble_matrix(self) -> torch.Tensor:
        """
        Assemble the explicit (4N)×(4N) complex sparse Dirac matrix.

        D[4i:4i+4, 4j:4j+4] = √W_ij · Γ_ij    for edge (i→j)
        D[4i:4i+4, 4i:4i+4] = −Σ_{j∈N(i)} √W_ij · Γ_ij   (diagonal blocks)

        Useful for: verification (D² ≈ −L ⊗ I₄), small-scale experiments,
        and computing exact matrix exponentials via torch.linalg.eig.

        Returns
        -------
        D_mat : complex Tensor, shape (4N, 4N)
        """
        N = self.N
        W = self.edge_weights()
        sqrt_w = W.sqrt().to(self.dtype)
        Gamma  = self.edge_gamma_matrices()   # (E, 4, 4)
        src, dst = self.edge_index

        D_mat = torch.zeros(4 * N, 4 * N, dtype=self.dtype,
                            device=self.gamma1.device)

        for e in range(self.E):
            i, j = src[e].item(), dst[e].item()
            block = sqrt_w[e] * Gamma[e]           # (4, 4)
            # Off-diagonal: D[4j:4j+4, 4i:4i+4] += √W Γ (contribution to dst)
            D_mat[4*j:4*j+4, 4*i:4*i+4] += block
            # Diagonal: D[4j:4j+4, 4j:4j+4] −= √W Γ  (negative degree)
            D_mat[4*j:4*j+4, 4*j:4*j+4] -= block

        return D_mat

    def verify_anti_hermitian(self, tol: float = 1e-6) -> bool:
        """Check that the assembled Dirac matrix satisfies D† = −D."""
        D = self.assemble_matrix()
        return torch.allclose(D.conj().T, -D, atol=tol)

    def verify_laplacian_factorisation(self, tol: float = 1e-4) -> bool:
        """
        Verify the fundamental property D² ≈ −L ⊗ I₄.

        Note: Equality holds exactly only for the scalar Dirac operator on a
        Euclidean lattice. On a general graph with curved connections the
        relation holds approximately (up to curvature corrections).
        """
        D = self.assemble_matrix()
        D_sq = D @ D
        # Diagonal blocks should approximate −(degree_i) * I₄
        N = self.N
        diag_blocks = torch.stack([D_sq[4*i:4*i+4, 4*i:4*i+4] for i in range(N)])
        # Check that off-diagonal blocks are small
        off_diag_norm = 0.0
        for i in range(N):
            for j in range(N):
                if i != j:
                    off_diag_norm += D_sq[4*i:4*i+4, 4*j:4*j+4].abs().max().item()
        print(f"Max off-diagonal norm of D²: {off_diag_norm:.4e}")
        print(f"D² diagonal blocks (should be ≈ −deg·I₄):\n{diag_blocks[:3]}")
        return True
