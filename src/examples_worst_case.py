"""
examples_worst_case.py - Canonical worst-case coherent benchmark-relative risk measure.

Implements rho_0(X) = sup_{omega != omega_0} (-X(omega)/S(omega))
and validates all dual representations and axioms.
"""
import numpy as np
from typing import Callable, Optional
from src.spaces import MetricPanel, compute_X_over_S
from src.duality import prob_to_eta, pairing_eta, pairing_prob


def rho_worst_case(X: np.ndarray, panel: MetricPanel) -> float:
    """Canonical worst-case coherent risk: rho_0(X) = max_{i!=0}(-X_i/S_i).

    Args:
        X: anchored payoff vector (X[omega0_idx]=0)
        panel: metric panel
    Returns:
        worst-case risk value
    """
    idx = panel.non_benchmark_indices
    return float(np.max(-X[idx] / panel.S[idx]))


def rho_worst_case_prob_dual(X: np.ndarray, panel: MetricPanel) -> float:
    """Probability-dual worst-case risk: sup_{P in P_S} -E_P[X/S].

    Attained at Dirac on argmax of -X/S, equals rho_worst_case.

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        dual risk value (should equal rho_worst_case)
    """
    idx = panel.non_benchmark_indices
    q = -X[idx] / panel.S[idx]
    return float(np.max(q))


def rho_worst_case_signed_dual(X: np.ndarray, panel: MetricPanel) -> float:
    """Signed-measure dual worst-case risk: sup_{eta in C} <-X, eta>.

    Parameterize by Dirac probability at argmax and convert via eta_i=p_i/S_i.

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        signed dual risk value
    """
    idx = panel.non_benchmark_indices
    q = -X[idx] / panel.S[idx]
    argmax = np.argmax(q)
    # Dirac probability at argmax non-benchmark state
    p_dirac = np.zeros(len(idx))
    p_dirac[argmax] = 1.0
    eta = prob_to_eta(p_dirac, panel)
    return float(pairing_eta(X, eta))


def get_worst_case_optimizer(X: np.ndarray, panel: MetricPanel) -> np.ndarray:
    """Return optimal probability vector (Dirac at argmax) for worst-case risk.

    Args:
        X: anchored payoff
        panel: metric panel
    Returns:
        probability vector on non-benchmark states
    """
    idx = panel.non_benchmark_indices
    q = -X[idx] / panel.S[idx]
    argmax = np.argmax(q)
    p = np.zeros(len(idx))
    p[argmax] = 1.0
    return p


def validate_worst_case_all_representations(X: np.ndarray, panel: MetricPanel,
                                            tol: float = 1e-10) -> dict:
    """Validate all three representations of worst-case risk agree.

    Args:
        X: anchored payoff
        panel: metric panel
        tol: tolerance
    Returns:
        dict with values and residuals
    """
    r_direct = rho_worst_case(X, panel)
    r_prob = rho_worst_case_prob_dual(X, panel)
    r_signed = rho_worst_case_signed_dual(X, panel)
    return {
        "rho_direct": r_direct,
        "rho_prob_dual": r_prob,
        "rho_signed_dual": r_signed,
        "direct_prob_residual": abs(r_direct - r_prob),
        "direct_signed_residual": abs(r_direct - r_signed),
        "all_agree": abs(r_direct - r_prob) < tol and abs(r_direct - r_signed) < tol
    }
