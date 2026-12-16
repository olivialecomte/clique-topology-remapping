"""Proposal check (Part 1): relabelling the cells, C' = P C Pᵀ, leaves the Betti curves unchanged.

This is why clique topology cannot tell which cell is which, and so cannot tell a shared map from a
relabelled one. Run:  uv run python src/relabel_check.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from betti import betti_curves, integrated_betti
from correlations import correlation_matrix
from simulate import load_simulation

sim = load_simulation("data/simulation_seed0.npz")
C = correlation_matrix(sim["wake"])
rng = np.random.default_rng(0)
b0 = betti_curves(C)
for k in range(5):
    p = rng.permutation(C.shape[0])
    Cp = C[np.ix_(p, p)]                                   # = P C Pᵀ
    bp = betti_curves(Cp)
    print(f"permutation {k}: identical Betti curves = {np.array_equal(b0, bp)}, "
          f"β̄ = {np.round(integrated_betti(bp), 3)}")
print(f"original:      β̄ = {np.round(integrated_betti(b0), 3)}")
