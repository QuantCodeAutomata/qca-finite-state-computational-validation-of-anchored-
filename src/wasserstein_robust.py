"""
wasserstein_robust.py - Wasserstein-robust benchmark-relative risk measure.

Implements rho_delta^S(X) = sup_{P in U_delta(P0)} E_P[-X/S]
via finite-dimensional LP over transport plans.
"""
import numpy as np
import cvxpy as cp
from typing import Optional, Tuple
from src.spaces import MetricPanel


def wasserstein_distance_1(p: np.ndarray, q: np.ndarray,
                           C: np.ndarray) -> float:
    """Compute W_1(p, q) via LP over transport plan.

    min_{Gamma>=0} sum_{ij} C_{ij} Gamma_{ij}
    s.t. Gamma 1 = p, Gamma^T 1 = q

    Args:
        p, q: probability vectors (same length)
        C: cost matrix (same shape)
    Returns:
        W_1 distance (float)
    """
    n = len(p)
    Gamma = cp.Variable((n, n), nonneg=True)
    constraints = [
        cp.sum(Gamma, axis=1) == p,
        cp.sum(Gamma, axis=0) == q,
    ]
    prob = cp.Problem(cp.Minimize(cp.sum(cp.multiply(C, Gamma))), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(f"W1 LP failed: {prob.status}")
    return float(prob.value)


def wasserstein_robust_risk(X: np.ndarray, panel: MetricPanel,
                            delta: float) -> Tuple[float, np.ndarray]:
    """Wasserstein-robust risk: sup_p {p@q : W_1(p,p0)<=delta}.

    Primal LP formulation: maximize sum_i (sum_j Gamma_{ij}) q_i
    subject to Gamma >= 0, col sums = p0, transport cost <= delta.

    Args:
        X: anchored payoff
        panel: metric panel (P0 must be defined)
        delta: ambiguity radius
    Returns:
        (robust_risk, optimal_p) tuple
    """
    assert panel.P0 is not None
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    q = -X[idx] / panel.S[idx]
    n = len(idx)
    # Cost matrix restricted to non-benchmark states
    C_nb = panel.D[np.ix_(idx, idx)]

    # Variables: transport plan Gamma of shape (n, n)
    # rows = adversarial measure p, cols = reference p0
    Gamma = cp.Variable((n, n), nonneg=True)

    # p = row sums of Gamma
    # Objective: maximize sum_i p_i q_i = sum_i (sum_j Gamma_ij) q_i = q @ (Gamma @ 1_n)
    objective = cp.Maximize(q @ cp.sum(Gamma, axis=1))
    constraints = [
        cp.sum(Gamma, axis=0) == p0,  # col sums fixed at p0
        cp.sum(cp.multiply(C_nb, Gamma)) <= delta,  # transport cost <= delta
    ]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(f"Wasserstein robust LP failed: {prob.status}")

    opt_p = np.array(cp.sum(Gamma, axis=1).value)
    return float(prob.value), opt_p


def wasserstein_distance_to_dirac(dirac_idx: int, p0: np.ndarray,
                                   C: np.ndarray) -> float:
    """Compute W_1(delta_i, p0) for a Dirac mass at state dirac_idx.

    Args:
        dirac_idx: index within the non-benchmark states (0-based)
        p0: reference probability on non-benchmark states
        C: cost matrix on non-benchmark states
    Returns:
        W_1 distance
    """
    n = len(p0)
    e_i = np.zeros(n)
    e_i[dirac_idx] = 1.0
    return wasserstein_distance_1(e_i, p0, C)


def compute_canonical_worst_case_threshold(X: np.ndarray, panel: MetricPanel) -> dict:
    """Compute delta* such that for delta>=delta* the robust risk reaches rho_0(X).

    delta* = W_1(delta_{i*}, p0) where i* is the argmax state of -X/S.

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        dict with threshold and argmax state
    """
    assert panel.P0 is not None
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    q = -X[idx] / panel.S[idx]
    C_nb = panel.D[np.ix_(idx, idx)]

    argmax_local = int(np.argmax(q))
    delta_star = wasserstein_distance_to_dirac(argmax_local, p0, C_nb)
    rho_0 = float(np.max(q))

    return {
        "delta_star": delta_star,
        "argmax_state_local": argmax_local,
        "argmax_state_global": idx[argmax_local],
        "rho_0": rho_0,
        "q_max": rho_0
    }


def robust_risk_delta_grid(X: np.ndarray, panel: MetricPanel,
                           deltas: np.ndarray) -> dict:
    """Compute robust risk for a grid of delta values.

    Args:
        X: anchored payoff
        panel: metric panel
        deltas: array of ambiguity radii
    Returns:
        dict with delta->risk mapping and optimal scenarios
    """
    results = {}
    for delta in deltas:
        try:
            risk, opt_p = wasserstein_robust_risk(X, panel, delta)
            results[float(delta)] = {"risk": risk, "opt_p": opt_p}
        except RuntimeError as e:
            results[float(delta)] = {"risk": np.nan, "opt_p": None, "error": str(e)}
    return results
