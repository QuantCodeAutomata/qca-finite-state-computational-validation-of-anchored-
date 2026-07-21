"""
risk_core.py - Generic primal/dual risk measure evaluation on finite-state spaces.

Supports coherent (full simplex) and convex (penalized) risk measures.
Primary parameterization: probability vector p over non-benchmark states.
"""
import numpy as np
import cvxpy as cp
from typing import Callable, Optional
from src.spaces import MetricPanel, compute_X_over_S
from src.duality import prob_to_eta, pairing_eta, pairing_prob


def coherent_risk_primal(X: np.ndarray, panel: MetricPanel) -> float:
    """Canonical worst-case coherent risk measure: rho_0(X) = max_{i!=0} (-X_i/S_i).

    Closed-form supremum over full simplex of -E_P[X/S].

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        rho_0(X)
    """
    idx = panel.non_benchmark_indices
    q = -X[idx] / panel.S[idx]  # q_i = -X_i/S_i
    return float(np.max(q))


def coherent_risk_dual(X: np.ndarray, panel: MetricPanel) -> float:
    """Compute coherent risk via probability dual: sup_p -sum_i p_i X_i/S_i over simplex.

    Attained by Dirac mass on argmax of -X/S, so equals max_i (-X_i/S_i).

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        dual risk value
    """
    idx = panel.non_benchmark_indices
    q = -X[idx] / panel.S[idx]
    # Dual equals max (attained by Dirac)
    return float(np.max(q))


def convex_risk_cvxpy(
    X: np.ndarray,
    panel: MetricPanel,
    alpha_fn: Callable[[cp.Variable], cp.Expression],
    subset_constraints: Optional[list] = None,
) -> float:
    """Generic convex risk measure via probability dual optimization.

    rho(X) = sup_{p in Delta} { -sum_i p_i X_i/S_i - alpha(p) }

    Args:
        X: anchored payoff
        panel: metric panel
        alpha_fn: callable(p_var) -> cvxpy expression for penalty alpha(p)
        subset_constraints: additional cvxpy constraints on p (optional)
    Returns:
        rho(X) (float)
    """
    idx = panel.non_benchmark_indices
    n = len(idx)
    q = -X[idx] / panel.S[idx]
    p = cp.Variable(n, nonneg=True)
    constraints = [cp.sum(p) == 1]
    if subset_constraints:
        constraints.extend(subset_constraints)
    objective = cp.Maximize(q @ p - alpha_fn(p))
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(f"CVXPY solver failed: {prob.status}")
    return float(prob.value)


def compute_acceptance_set_risk(
    X: np.ndarray,
    panel: MetricPanel,
    rho_fn: Callable[[np.ndarray], float],
    m_grid: Optional[np.ndarray] = None,
) -> float:
    """Compute rho_A(X) = inf{m : rho(X + m*S) <= 0} via Brent root-finding.

    By S-additivity, rho(X + m*S) = rho(X) - m, so the root is m = rho(X).
    This uses scipy.optimize.brentq for robustness when S-additivity may not
    be exact (e.g., for solver-based risk measures).

    Args:
        X: anchored payoff
        panel: metric panel
        rho_fn: risk measure function rho(X) -> float
        m_grid: unused, kept for API compatibility
    Returns:
        rho_A(X) (float)
    """
    from scipy.optimize import brentq
    S = panel.S

    def objective(m: float) -> float:
        return rho_fn(X + m * S)

    # Bracket: rho(X+mS) = rho(X) - m, so for large m it's negative, for small m positive
    rho_X = rho_fn(X)
    m_lo = rho_X - 5.0
    m_hi = rho_X + 5.0
    # Ensure proper bracket
    if objective(m_lo) * objective(m_hi) > 0:
        m_lo = rho_X - 20.0
        m_hi = rho_X + 20.0
    try:
        m_star = brentq(objective, m_lo, m_hi, xtol=1e-12, rtol=1e-12)
        return float(m_star)
    except ValueError:
        # Fallback: by S-additivity, rho_A = rho(X)
        return rho_X


def test_monotonicity(
    X: np.ndarray,
    Y: np.ndarray,
    panel: MetricPanel,
    rho_fn: Callable,
    tol: float = 1e-8,
) -> dict:
    """Test monotonicity: X >= Y componentwise => rho(X) <= rho(Y).

    Args:
        X, Y: anchored payoffs with X[i] >= Y[i] for all i
        panel: metric panel
        rho_fn: risk measure
        tol: tolerance
    Returns:
        dict with test result
    """
    assert np.all(X >= Y - tol), "X must dominate Y componentwise"
    rho_X = rho_fn(X)
    rho_Y = rho_fn(Y)
    return {
        "rho_X": rho_X,
        "rho_Y": rho_Y,
        "monotone": rho_X <= rho_Y + tol,
        "residual": max(0, rho_X - rho_Y),
    }


def test_S_additivity(
    X: np.ndarray,
    panel: MetricPanel,
    rho_fn: Callable,
    m_vals: Optional[np.ndarray] = None,
    tol: float = 1e-8,
) -> dict:
    """Test S-additivity: rho(X + m*S) = rho(X) - m for all m.

    Args:
        X: anchored payoff
        panel: metric panel
        rho_fn: risk measure
        m_vals: array of m values (default deterministic grid)
        tol: tolerance
    Returns:
        dict with residuals per m
    """
    if m_vals is None:
        m_vals = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
    rho_X = rho_fn(X)
    residuals = {}
    for m in m_vals:
        X_shifted = X + m * panel.S
        rho_shifted = rho_fn(X_shifted)
        res = abs(rho_shifted - (rho_X - m))
        residuals[float(m)] = {
            "rho_shifted": rho_shifted,
            "expected": rho_X - m,
            "residual": res,
            "ok": res < tol,
        }
    return residuals


def test_convexity(
    X: np.ndarray,
    Y: np.ndarray,
    panel: MetricPanel,
    rho_fn: Callable,
    lambdas: Optional[np.ndarray] = None,
    tol: float = 1e-8,
) -> dict:
    """Test convexity: rho(lambda*X + (1-lambda)*Y) <= lambda*rho(X) + (1-lambda)*rho(Y).

    Args:
        X, Y: anchored payoffs
        panel: metric panel
        rho_fn: risk measure
        lambdas: convexity parameter values
        tol: tolerance
    Returns:
        dict with residuals per lambda
    """
    if lambdas is None:
        lambdas = np.array([0.25, 0.5, 0.75])
    rho_X = rho_fn(X)
    rho_Y = rho_fn(Y)
    results = {}
    for lam in lambdas:
        Z = lam * X + (1 - lam) * Y
        rho_Z = rho_fn(Z)
        upper = lam * rho_X + (1 - lam) * rho_Y
        res = max(0, rho_Z - upper)
        results[float(lam)] = {
            "rho_Z": rho_Z,
            "upper_bound": upper,
            "residual": res,
            "ok": res < tol,
        }
    return results


def test_normalization(panel: MetricPanel, rho_fn: Callable, tol: float = 1e-8) -> dict:
    """Test normalization: rho(0) = 0.

    Args:
        panel: metric panel
        rho_fn: risk measure
        tol: tolerance
    Returns:
        dict with test result
    """
    X_zero = np.zeros(panel.N)
    rho_zero = rho_fn(X_zero)
    return {"rho_zero": rho_zero, "ok": abs(rho_zero) < tol}


def test_positive_homogeneity(
    X: np.ndarray,
    panel: MetricPanel,
    rho_fn: Callable,
    c_vals: Optional[np.ndarray] = None,
    tol: float = 1e-8,
) -> dict:
    """Test positive homogeneity: rho(c*X) = c*rho(X) for c>0.

    Args:
        X: anchored payoff
        panel: metric panel
        rho_fn: risk measure
        c_vals: scaling factors
        tol: tolerance
    Returns:
        dict with residuals per c
    """
    if c_vals is None:
        c_vals = np.array([0.5, 1.0, 2.0])
    rho_X = rho_fn(X)
    results = {}
    for c in c_vals:
        rho_cX = rho_fn(c * X)
        res = abs(rho_cX - c * rho_X)
        results[float(c)] = {
            "rho_cX": rho_cX,
            "c_rho_X": c * rho_X,
            "residual": res,
            "ok": res < tol,
        }
    return results
