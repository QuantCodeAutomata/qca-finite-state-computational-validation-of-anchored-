"""
examples_entropic.py - Benchmark-adapted OCE and entropic risk measures.

Implements:
  rho_g(X) = inf_y { -y + g(yS - X) }
  Entropic specialization: g(Z) = E_{P_0}[exp(Z/S) - 1]
  Closed form: rho_ent(X) = log E_{P_0}[exp(-X/S)]
  Dual penalty: relative entropy H(P|P_0)
"""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from typing import Optional
import cvxpy as cp
from src.spaces import MetricPanel


def entropic_risk_closed_form(X: np.ndarray, panel: MetricPanel) -> float:
    """Entropic risk via closed form: rho_ent(X) = log E_{P_0}[exp(-X/S)].

    Uses log-sum-exp for numerical stability.

    Args:
        X: anchored payoff
        panel: metric panel with P0 defined and P0[omega0_idx]=0
    Returns:
        entropic risk value
    """
    assert panel.P0 is not None, "P0 must be defined for entropic risk"
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    assert np.all(p0 > 0), "P0 must be positive on non-benchmark states for entropic risk"
    q = -X[idx] / panel.S[idx]  # -X/S on non-benchmark states
    # log E_{P_0}[exp(-X/S)] = logsumexp(q + log(p0))
    return float(logsumexp(q + np.log(p0)))


def g_entropic(Z: np.ndarray, panel: MetricPanel) -> float:
    """OCE functional g(Z) = E_{P_0}[exp(Z/S) - 1] on non-benchmark states.

    Args:
        Z: payoff vector (same shape as panel states)
        panel: metric panel
    Returns:
        scalar value of g(Z)
    """
    assert panel.P0 is not None
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    Z_over_S = Z[idx] / panel.S[idx]
    return float(np.dot(p0, np.exp(Z_over_S) - 1.0))


def entropic_risk_oce_optimization(X: np.ndarray, panel: MetricPanel) -> float:
    """Entropic risk via scalar OCE optimization: rho_g(X) = inf_y {-y + g(yS-X)}.

    The objective phi(y) = -y + sum_i p0_i * (exp(y - X_i/S_i) - 1).
    Analytical minimum at y* = log(sum_i p0_i exp(-X_i/S_i)) = rho_ent(X).
    We verify numerically via minimize_scalar.

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        OCE infimum (should match closed form)
    """
    assert panel.P0 is not None
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    q = -X[idx] / panel.S[idx]  # -X/S on non-benchmark

    def phi(y: float) -> float:
        # phi(y) = -y + sum_i p0_i*(exp(y + q_i) - 1)
        return -y + float(np.dot(p0, np.exp(y + q) - 1.0))

    # y* = log sum_i p0_i exp(q_i)
    y_star = float(logsumexp(q + np.log(p0)))
    result = minimize_scalar(phi, bracket=(y_star - 5, y_star, y_star + 5),
                             method='brent', options={'xtol': 1e-12})
    return float(result.fun + result.x)  # -y + g = result.fun, no: fun IS phi(y)
    # Actually fun = phi(y*) = -y* + g(y*S - X) and the risk is phi(y*)
    # But rho_g = inf phi, and phi(y*) = -y* + sum p0*(exp(y*+q)-1)
    # Note: rho_g = inf_y phi(y) and we return phi(y*)
    # Re-implement cleanly:


def entropic_risk_oce_clean(X: np.ndarray, panel: MetricPanel) -> float:
    """Entropic risk via scalar OCE. Returns inf_y {-y + g(yS-X)}."""
    assert panel.P0 is not None
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    q = -X[idx] / panel.S[idx]

    def phi(y: float) -> float:
        # phi(y) = -y + sum_i p0_i*(exp(y - X_i/S_i) - 1)
        #        = -y + sum_i p0_i*(exp(y + q_i) - 1)
        return float(-y + np.dot(p0, np.exp(y + q) - 1.0))

    result = minimize_scalar(phi, method='brent',
                             options={'xtol': 1e-12, 'maxiter': 1000})
    return float(result.fun)


def entropic_risk_prob_dual(X: np.ndarray, panel: MetricPanel) -> float:
    """Entropic risk via entropy-penalized probability dual.

    rho_ent(X) = sup_{p in Delta} { -sum_i p_i X_i/S_i - H(p|p0) }
    where H(p|p0) = sum_i p_i log(p_i/p0_i) is the KL divergence.

    Analytical optimizer: Gibbs measure p_i proportional to p0_i * exp(-X_i/S_i).

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        dual risk value (should match closed form)
    """
    assert panel.P0 is not None
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    q = -X[idx] / panel.S[idx]  # -X_i/S_i
    # Gibbs optimizer
    log_weights = np.log(p0) + q
    log_Z = logsumexp(log_weights)
    p_star = np.exp(log_weights - log_Z)
    # Dual objective at p_star: sum_i p_i * q_i - KL(p|p0)
    kl = float(np.sum(p_star * (np.log(p_star) - np.log(p0))))
    obj = float(np.dot(p_star, q)) - kl
    return obj


def compute_gibbs_optimizer(X: np.ndarray, panel: MetricPanel) -> np.ndarray:
    """Compute Gibbs optimal probability vector: p_i ~ p0_i * exp(-X_i/S_i).

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        optimal probability vector on non-benchmark states
    """
    assert panel.P0 is not None
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    q = -X[idx] / panel.S[idx]
    log_weights = np.log(p0) + q
    log_Z = logsumexp(log_weights)
    return np.exp(log_weights - log_Z)


def relative_entropy(p: np.ndarray, p0: np.ndarray, tol: float = 1e-15) -> float:
    """Compute KL divergence H(p|p0) = sum_i p_i log(p_i/p0_i).

    Convention: 0*log(0/p0) = 0.

    Args:
        p: probability vector
        p0: reference probability vector
        tol: small value to avoid log(0)
    Returns:
        KL divergence
    """
    result = 0.0
    for pi, p0i in zip(p, p0):
        if pi > tol and p0i > tol:
            result += pi * np.log(pi / p0i)
        elif pi > tol and p0i <= tol:
            return float('inf')  # infinite entropy
    return result


def validate_entropic_all_representations(X: np.ndarray, panel: MetricPanel,
                                          tol: float = 1e-8) -> dict:
    """Validate all three representations of entropic risk agree.

    Args:
        X: anchored payoff
        panel: metric panel
        tol: tolerance
    Returns:
        dict with values and residuals
    """
    r_closed = entropic_risk_closed_form(X, panel)
    r_oce = entropic_risk_oce_clean(X, panel)
    r_dual = entropic_risk_prob_dual(X, panel)
    return {
        "rho_closed_form": r_closed,
        "rho_oce": r_oce,
        "rho_prob_dual": r_dual,
        "closed_oce_residual": abs(r_closed - r_oce),
        "closed_dual_residual": abs(r_closed - r_dual),
        "all_agree": abs(r_closed - r_oce) < tol and abs(r_closed - r_dual) < tol
    }
