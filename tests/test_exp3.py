"""
test_exp3.py - Tests for Experiment 3: Wasserstein-Robust Risk Measure.
"""
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.spaces import build_panel_A, build_panel_B, build_payoff_library
from src.wasserstein_robust import (
    wasserstein_distance_1, wasserstein_robust_risk,
    wasserstein_distance_to_dirac, compute_canonical_worst_case_threshold
)
from src.examples_worst_case import rho_worst_case

TOL = 1e-6  # LP solver tolerance


class TestWassersteinDistance:
    """Tests for Wasserstein distance computation."""

    def test_same_distribution_zero_distance(self):
        """W_1(p, p) = 0."""
        panel = build_panel_A()
        idx = panel.non_benchmark_indices
        p0 = panel.P0[idx]
        C = panel.D[np.ix_(idx, idx)]
        w = wasserstein_distance_1(p0, p0, C)
        assert abs(w) < TOL, f"W_1(p0,p0)={w}"

    def test_nonnegative(self):
        """Wasserstein distance must be non-negative."""
        panel = build_panel_A()
        idx = panel.non_benchmark_indices
        p0 = panel.P0[idx]
        C = panel.D[np.ix_(idx, idx)]
        n = len(idx)
        p_alt = np.ones(n) / n
        w = wasserstein_distance_1(p_alt, p0, C)
        assert w >= -TOL


class TestWassersteinRobustRisk:
    """Tests for Wasserstein-robust risk measure."""

    def test_delta_zero_equals_baseline(self):
        """At delta=0, robust risk equals -E_P0[X/S]."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        idx = panel.non_benchmark_indices
        p0 = panel.P0[idx]
        X = library['X_basis_1']
        q = -X[idx] / panel.S[idx]
        expected = float(np.dot(p0, q))
        risk, _ = wasserstein_robust_risk(X, panel, delta=0.0)
        assert abs(risk - expected) < TOL, f"risk={risk}, expected={expected}"

    def test_monotone_in_delta(self):
        """Robust risk should be non-decreasing in delta."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        deltas = [0.0, 0.5, 1.0, 2.0]
        risks = []
        for delta in deltas:
            risk, _ = wasserstein_robust_risk(X, panel, delta)
            risks.append(risk)
        for i in range(len(risks) - 1):
            assert risks[i] <= risks[i+1] + TOL, f"Not monotone: delta={deltas[i]}->{deltas[i+1]}, risk={risks[i]}->{risks[i+1]}"

    def test_large_delta_reaches_worst_case(self):
        """For delta >= delta*, robust risk reaches rho_0."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        threshold = compute_canonical_worst_case_threshold(X, panel)
        delta_star = threshold['delta_star']
        rho_0 = threshold['rho_0']
        # Use delta = 1.5 * delta_star to be safe
        risk_large, _ = wasserstein_robust_risk(X, panel, 1.5 * delta_star)
        assert abs(risk_large - rho_0) < 0.01, f"risk={risk_large}, rho_0={rho_0}"

    def test_optimal_p_is_probability(self):
        """Optimal adversarial distribution must be a valid probability vector."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        risk, opt_p = wasserstein_robust_risk(X, panel, delta=1.0)
        assert np.all(opt_p >= -TOL), f"Negative probabilities: {opt_p}"
        assert abs(opt_p.sum() - 1.0) < TOL, f"sum={opt_p.sum()}"

    def test_panel_B(self):
        """Robust risk works on Panel B."""
        panel = build_panel_B()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        risk, opt_p = wasserstein_robust_risk(X, panel, delta=0.5)
        assert np.isfinite(risk)
