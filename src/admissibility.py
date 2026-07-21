"""
admissibility.py - Verify admissibility of benchmark-deviation instrument S.
"""
import numpy as np
from typing import Tuple
from src.spaces import MetricPanel


def check_metric_validity(panel: MetricPanel, tol: float = 1e-12) -> dict:
    """Verify the distance matrix is a valid metric.

    Checks symmetry, non-negativity, zero diagonal, and triangle inequality.

    Args:
        panel: metric panel to check
        tol: numerical tolerance
    Returns:
        dict with 'valid' bool and 'violations' list of strings
    """
    D = panel.D
    N = panel.N
    violations = []

    # Non-negativity
    if np.any(D < -tol):
        violations.append("Non-negativity violated")

    # Zero diagonal
    if np.any(np.abs(np.diag(D)) > tol):
        violations.append("Zero diagonal violated")

    # Symmetry
    if np.any(np.abs(D - D.T) > tol):
        violations.append("Symmetry violated")

    # Triangle inequality
    for i in range(N):
        for j in range(N):
            for k in range(N):
                if D[i, j] > D[i, k] + D[k, j] + tol:
                    violations.append(
                        f"Triangle inequality violated: d({i},{j})={D[i,j]:.4f} "
                        f"> d({i},{k})+d({k},{j})={D[i,k]+D[k,j]:.4f}"
                    )

    return {"valid": len(violations) == 0, "violations": violations}


def check_admissibility(panel: MetricPanel, tol: float = 1e-12) -> dict:
    """Verify admissibility of S: S(omega_0)=0, S_i>0 for i>=1, kappa=min S_i/d_i>0.

    Args:
        panel: metric panel
        tol: numerical tolerance
    Returns:
        dict with 'admissible' bool, 'kappa' float, 'violations' list
    """
    violations = []
    omega0 = panel.omega0_idx
    idx = panel.non_benchmark_indices

    # S(omega_0) = 0
    if abs(panel.S[omega0]) > tol:
        violations.append(f"S(omega_0)={panel.S[omega0]:.6f} != 0")

    # S_i > 0 for i != omega_0
    neg_idx = [i for i in idx if panel.S[i] <= tol]
    if neg_idx:
        violations.append(f"S not positive at states: {neg_idx}")

    # kappa = min_{i>=1} S_i / d(omega_i, omega_0)
    kappa = np.inf
    for i in idx:
        d_i = panel.D[i, omega0]
        if d_i < tol:
            violations.append(f"d(state_{i}, omega_0)=0 but i!=omega_0")
            continue
        kappa_i = panel.S[i] / d_i
        if kappa_i < kappa:
            kappa = kappa_i

    if kappa <= tol:
        violations.append(f"kappa={kappa:.6e} <= 0, admissibility fails")

    return {
        "admissible": len(violations) == 0 and kappa > tol,
        "kappa": kappa if np.isfinite(kappa) else 0.0,
        "violations": violations,
    }
