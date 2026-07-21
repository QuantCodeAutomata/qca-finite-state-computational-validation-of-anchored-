"""
test_exp2.py - Tests for Experiment 2: Worst-Case and Entropic/OCE Risk Measures.
"""
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.spaces import build_panel_A, build_panel_B, build_panel_C, build_payoff_library
from src.admissibility import check_admissibility
from src.examples_worst_case import (
    rho_worst_case, rho_worst_case_prob_dual, rho_worst_case_signed_dual,
    validate_worst_case_all_representations
)
from src.examples_entropic import (
    entropic_risk_closed_form, entropic_risk_oce_clean,
    entropic_risk_prob_dual, compute_gibbs_optimizer, relative_entropy
)
from src.risk_core import (
    test_S_additivity as check_S_additivity,
    test_convexity as check_convexity,
    test_normalization as check_normalization,
    test_positive_homogeneity as check_positive_homogeneity,
)

TOL = 1e-8


class TestWorstCaseRisk:
    """Tests for canonical worst-case coherent risk measure."""

    def test_worst_case_matches_max_q(self):
        """rho_0(X) must equal max_i(-X_i/S_i)."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        idx = panel.non_benchmark_indices
        for name, X in list(library.items())[:5]:
            rho = rho_worst_case(X, panel)
            expected = float(np.max(-X[idx] / panel.S[idx]))
            assert abs(rho - expected) < 1e-14, f"{name}: rho={rho}, expected={expected}"

    def test_all_representations_agree(self):
        """Direct, prob-dual, and signed-dual must all agree."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in list(library.items())[:6]:
            result = validate_worst_case_all_representations(X, panel, tol=1e-10)
            assert result['all_agree'], (
                f"{name}: direct={result['rho_direct']:.6f}, prob={result['rho_prob_dual']:.6f}, "
                f"signed={result['rho_signed_dual']:.6f}"
            )

    def test_normalization(self):
        """rho_0(0) = 0."""
        panel = build_panel_A()
        rho_fn = lambda Z: rho_worst_case(Z, panel)
        result = check_normalization(panel, rho_fn)
        assert result['ok']

    def test_S_additivity(self):
        """rho_0(X+mS) = rho_0(X) - m."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        rho_fn = lambda Z: rho_worst_case(Z, panel)
        result = check_S_additivity(X, panel, rho_fn)
        for m, v in result.items():
            assert v['ok'], f"m={m}, residual={v['residual']}"

    def test_positive_homogeneity(self):
        """rho_0(cX) = c*rho_0(X)."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        rho_fn = lambda Z: rho_worst_case(Z, panel)
        result = check_positive_homogeneity(X, panel, rho_fn)
        for c, v in result.items():
            assert v['ok'], f"c={c}, residual={v['residual']}"

    def test_panel_C_admissible(self):
        """Panel C (non-canonical S) must be admissible."""
        panel = build_panel_C()
        result = check_admissibility(panel)
        assert result['admissible'], f"violations: {result['violations']}"

    def test_worst_case_panel_C(self):
        """Worst-case risk must work on non-canonical Panel C."""
        panel = build_panel_C()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        rho = rho_worst_case(X, panel)
        assert np.isfinite(rho)
        assert isinstance(rho, float)


class TestEntropicRisk:
    """Tests for benchmark-adapted entropic/OCE risk measure."""

    def test_closed_form_oce_agree(self):
        """Closed form and OCE optimization must agree within tolerance."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in list(library.items())[:5]:
            r_closed = entropic_risk_closed_form(X, panel)
            r_oce = entropic_risk_oce_clean(X, panel)
            assert abs(r_closed - r_oce) < TOL, (
                f"{name}: closed={r_closed:.8f}, oce={r_oce:.8f}, diff={abs(r_closed-r_oce):.2e}"
            )

    def test_closed_form_prob_dual_agree(self):
        """Closed form and entropy-penalized dual must agree."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in list(library.items())[:5]:
            r_closed = entropic_risk_closed_form(X, panel)
            r_dual = entropic_risk_prob_dual(X, panel)
            assert abs(r_closed - r_dual) < TOL, (
                f"{name}: closed={r_closed:.8f}, dual={r_dual:.8f}, diff={abs(r_closed-r_dual):.2e}"
            )

    def test_gibbs_optimizer_normalization(self):
        """Gibbs optimizer must sum to 1."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in list(library.items())[:3]:
            p = compute_gibbs_optimizer(X, panel)
            assert abs(p.sum() - 1.0) < TOL, f"{name}: sum(p)={p.sum()}"

    def test_gibbs_optimizer_positive(self):
        """Gibbs optimizer must be strictly positive."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in list(library.items())[:3]:
            p = compute_gibbs_optimizer(X, panel)
            assert np.all(p > 0), f"{name}: some p_i <= 0: {p}"

    def test_normalization(self):
        """rho_ent(0) = 0 (log E[exp(0)] = log 1 = 0)."""
        panel = build_panel_A()
        X_zero = np.zeros(panel.N)
        rho = entropic_risk_closed_form(X_zero, panel)
        assert abs(rho) < TOL, f"rho(0)={rho}"

    def test_S_additivity_entropic(self):
        """rho_ent(X+mS) = rho_ent(X) - m."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        rho_fn = lambda Z: entropic_risk_closed_form(Z, panel)
        result = check_S_additivity(X, panel, rho_fn)
        for m, v in result.items():
            assert v['ok'], f"m={m}, residual={v['residual']}"

    def test_convexity_entropic(self):
        """rho_ent is convex."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        Y = library['X_basis_2']
        rho_fn = lambda Z: entropic_risk_closed_form(Z, panel)
        result = check_convexity(X, Y, panel, rho_fn)
        for lam, v in result.items():
            assert v['ok'], f"lambda={lam}, residual={v['residual']}"

    def test_relative_entropy_properties(self):
        """KL divergence must be non-negative and zero when p=p0."""
        panel = build_panel_A()
        idx = panel.non_benchmark_indices
        p0 = panel.P0[idx]
        # KL(p0|p0) = 0
        assert abs(relative_entropy(p0, p0)) < TOL
        # KL(p|p0) >= 0 for any p
        p_alt = np.array([0.3, 0.2, 0.2, 0.2, 0.1])  # for 5 non-bench states
        assert relative_entropy(p_alt, p0) >= -TOL
