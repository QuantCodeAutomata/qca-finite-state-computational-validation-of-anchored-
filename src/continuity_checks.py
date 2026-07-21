"""
continuity_checks.py - Fatou property and boundedness diagnostics.
"""
import numpy as np
from typing import Callable, Dict, List, Optional
from src.spaces import MetricPanel


def compute_fatou_residual(X_limit: np.ndarray, family: dict,
                           rho_fn: Callable, tail_ns: Optional[List[int]] = None) -> dict:
    """Compute sampled Fatou residual: max(0, rho(X) - liminf_n rho(X_n)).

    Args:
        X_limit: pointwise limit payoff
        family: dict mapping n -> dict with 'payoff' key
        rho_fn: risk measure
        tail_ns: subset of n values to use for liminf estimate
    Returns:
        dict with rho(X), rho(X_n) per n, estimated liminf, and Fatou residual
    """
    all_ns = sorted(family.keys())
    if tail_ns is None:
        # Use tail: last half
        tail_ns = all_ns[len(all_ns) // 2:]

    rho_X = rho_fn(X_limit)
    rho_Xn = {}
    for n in all_ns:
        try:
            rho_Xn[n] = float(rho_fn(family[n]["payoff"]))
        except Exception as e:
            rho_Xn[n] = float('nan')

    tail_vals = [rho_Xn[n] for n in tail_ns if not np.isnan(rho_Xn[n])]
    liminf_est = min(tail_vals) if tail_vals else float('nan')
    fatou_residual = max(0.0, rho_X - liminf_est) if not np.isnan(liminf_est) else float('nan')

    return {
        "rho_limit": rho_X,
        "rho_per_n": rho_Xn,
        "liminf_estimate": liminf_est,
        "fatou_residual": fatou_residual,
        "fatou_satisfied": fatou_residual <= 1e-8 if not np.isnan(fatou_residual) else None
    }


def compute_boundedness_statistic(panel: MetricPanel, rho_fn: Callable,
                                   ns: Optional[List[int]] = None) -> dict:
    """Compute sup_n rho(-min(1,nS)) over tested n values.

    Args:
        panel: metric panel
        rho_fn: risk measure
        ns: tested sequence indices
    Returns:
        dict with per-n values and supremum
    """
    if ns is None:
        ns = [1, 2, 5, 10, 20]
    vals = {}
    for n in ns:
        Yn = -np.minimum(1.0, n * panel.S)
        # Anchor
        Yn = Yn - Yn[panel.omega0_idx]
        try:
            vals[n] = float(rho_fn(Yn))
        except Exception as e:
            vals[n] = float('nan')
    finite_vals = [v for v in vals.values() if not np.isnan(v)]
    return {
        "per_n": vals,
        "sup_value": max(finite_vals) if finite_vals else float('nan'),
        "bounded": all(np.isfinite(v) for v in vals.values())
    }


def kappa_refinement_study(K_values: List[int]) -> dict:
    """Study how kappa collapses for S_bad(x)=x^2 under grid refinement.

    For Omega_D = {0} U {1/k: k=1..K}, S_bad(x)=x^2:
    kappa_K = min_{k>=1} S_bad(1/k) / d(1/k, 0) = min_k (1/k^2)/(1/k) = min_k 1/k = 1/K.

    Args:
        K_values: list of K values (grid sizes)
    Returns:
        dict with K -> kappa_bad mapping
    """
    result = {}
    for K in K_values:
        # kappa_bad = 1/K (minimum over k=1..K of (1/k^2)/(1/k) = 1/k)
        kappa_bad = 1.0 / K
        result[K] = kappa_bad
    return result
