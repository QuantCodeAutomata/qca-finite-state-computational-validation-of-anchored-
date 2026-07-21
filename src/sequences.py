"""
sequences.py - Deterministic sequence generation for Fatou and continuity tests.
"""
import numpy as np
from typing import List, Optional
from src.spaces import MetricPanel, anchor_payoff, compute_lipschitz_seminorm


def build_family_A(X: np.ndarray, Y: np.ndarray, panel: MetricPanel,
                   ns: Optional[List[int]] = None) -> dict:
    """Family A: X_n = X + (1/n)*Y, uniformly Lipschitz bounded.

    Lipschitz norm of X_n <= ||X||_Lip + ||Y||_Lip.
    As n->infty, X_n -> X pointwise.

    Args:
        X, Y: anchored Lipschitz payoffs
        panel: metric panel
        ns: sequence indices (default [1,2,5,10,20])
    Returns:
        dict mapping n -> (payoff_vector, Lipschitz_norm)
    """
    if ns is None:
        ns = [1, 2, 5, 10, 20]
    result = {}
    for n in ns:
        Xn = X + (1.0 / n) * Y
        lip = compute_lipschitz_seminorm(Xn, panel)
        result[n] = {"payoff": Xn, "lip_norm": lip}
    return result


def build_family_B(panel: MetricPanel, ns: Optional[List[int]] = None) -> dict:
    """Family B: capped losses Y_n = -min(1, n*S), anchored at omega_0.

    Args:
        panel: metric panel
        ns: sequence indices
    Returns:
        dict mapping n -> (payoff_vector, Lipschitz_norm)
    """
    if ns is None:
        ns = [1, 2, 5, 10, 20]
    result = {}
    for n in ns:
        Yn_raw = -np.minimum(1.0, n * panel.S)
        Yn = anchor_payoff(Yn_raw, panel)
        lip = compute_lipschitz_seminorm(Yn, panel)
        result[n] = {"payoff": Yn, "lip_norm": lip}
    return result


def verify_uniform_lipschitz_bound(family: dict) -> dict:
    """Verify that a family of payoffs has a uniform Lipschitz bound.

    Args:
        family: dict mapping n -> dict with 'lip_norm' key
    Returns:
        dict with supremum and whether it's finite
    """
    norms = [v["lip_norm"] for v in family.values()]
    sup_norm = max(norms)
    return {
        "sup_lip_norm": sup_norm,
        "bounded": np.isfinite(sup_norm),
        "per_n": {n: family[n]["lip_norm"] for n in family}
    }
