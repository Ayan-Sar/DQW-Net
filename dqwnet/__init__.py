"""
dqwnet — Dirac-Operator Driven Quantum Walk Network for Accelerated MRI.

Package structure:
  dqwnet.operators  — Clifford algebra, Discrete Dirac Operator, graph construction
  dqwnet.evolution  — Strang splitting, data consistency, mass evolution
  dqwnet.adjoint    — Exact continuous adjoint-state optimization
  dqwnet.utils      — Metrics (PSNR/SSIM/HFEN), masking, coil operations
  dqwnet.model      — Top-level DQWNet nn.Module
"""

from dqwnet.model import DQWNet  # noqa: F401

__version__ = "1.0.0"
__all__ = ["DQWNet"]
