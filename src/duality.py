"""
duality.py - Signed measure / probability dual mappings for anchored Lipschitz spaces.

For finite-state spaces:
  eta_i = p_i / S_i   for i != omega_0
  eta_0 = -sum_{i!=0} eta_i  (ensures sum eta = 0)
  Constraint: sum_{i!=0} S_i eta_i = 1  <=> sum_i p_i = 1 (probability vector)
"""
import numpy as np
from typing import Tuple
from src.spaces import MetricPanel


def prob_to_eta(p: np.ndarray, panel: MetricPanel) -> np.ndarray:
    """Convert probability vector on non-benchmark states to signed measure eta.

    eta_i = p_i / S_i for i != omega_0
    eta_0 = -sum_i eta_i

    Args:
        p: probability vector on non-benchmark states (shape (N-1,))
        panel: metric panel
    Returns:
        eta: signed measure vector on all states (shape (N,))
    """
    idx = panel.non_benchmark_indices
    S_nb = panel.S[idx]
    assert np.all(S_nb > 0), "S must be positive on non-benchmark states"
    eta = np.zeros(panel.N)
    eta[idx] = p / S_nb
    eta[panel.omega0_idx] = -np.sum(eta[idx])
    return eta


def eta_to_prob(eta: np.ndarray, panel: MetricPanel) -> np.ndarray:
    """Convert signed measure eta back to probability vector on non-benchmark states.

    p_i = S_i * eta_i for i != omega_0

    Args:
        eta: signed measure vector (shape (N,))
        panel: metric panel
    Returns:
        p: probability vector on non-benchmark states (shape (N-1,))
    """
    idx = panel.non_benchmark_indices
    S_nb = panel.S[idx]
    return S_nb * eta[idx]


def validate_eta_slice(eta: np.ndarray, panel: MetricPanel, tol: float = 1e-8) -> dict:
    """Validate that eta lies in the dual slice C.

    Conditions:
    - sum(eta) = 0
    - <S, eta> = 1
    - eta_i >= 0 for i != omega_0 (positivity on Lip_0^+)

    Args:
        eta: signed measure vector
        panel: metric panel
        tol: numerical tolerance
    Returns:
        dict with validity flags and residuals
    """
    idx = panel.non_benchmark_indices
    sum_eta = np.sum(eta)
    S_eta_inner = np.dot(panel.S, eta)
    pos_violation = np.any(eta[idx] < -tol)
    return {
        "sum_eta_zero": abs(sum_eta) < tol,
        "S_eta_one": abs(S_eta_inner - 1.0) < tol,
        "eta_nonneg_nonbench": not pos_violation,
        "sum_eta_residual": abs(sum_eta),
        "S_eta_residual": abs(S_eta_inner - 1.0),
        "valid": abs(sum_eta) < tol and abs(S_eta_inner - 1.0) < tol and not pos_violation,
    }


def pairing_eta(X: np.ndarray, eta: np.ndarray) -> float:
    """Compute the pairing <-X, eta> = -sum_i X_i eta_i."""
    return float(-np.dot(X, eta))


def pairing_prob(X: np.ndarray, p: np.ndarray, panel: MetricPanel) -> float:
    """Compute -E_P[X/S] = -sum_{i!=0} p_i * X_i/S_i.

    Args:
        X: anchored payoff vector
        p: probability vector on non-benchmark states
        panel: metric panel
    Returns:
        -E_P[X/S] as float
    """
    idx = panel.non_benchmark_indices
    return float(-np.dot(p, X[idx] / panel.S[idx]))


def verify_signed_prob_equivalence(
    X: np.ndarray,
    p: np.ndarray,
    panel: MetricPanel,
    tol: float = 1e-8,
) -> dict:
    """Verify <-X,eta> = -E_P[X/S] for a probability vector p.

    Args:
        X: anchored payoff
        p: probability vector on non-benchmark states
        panel: metric panel
        tol: tolerance
    Returns:
        dict with both values and residual
    """
    eta = prob_to_eta(p, panel)
    val_eta = pairing_eta(X, eta)
    val_prob = pairing_prob(X, p, panel)
    return {
        "pairing_eta": val_eta,
        "pairing_prob": val_prob,
        "residual": abs(val_eta - val_prob),
        "match": abs(val_eta - val_prob) < tol,
    }
