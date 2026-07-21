"""
test_exp1.py - Tests for Experiment 1: Finite-State Computational Validation.
"""
import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.spaces import (
    build_panel_A, build_panel_B, build_panel_D, build_panel_D_bad_S,
    build_payoff_library, compute_lipschitz_seminorm, anchor_payoff, compute_X_over_S
)
from src.admissibility import check_metric_validity, check_admissibility
from src.duality import (
    prob_to_eta, eta_to_prob, validate_eta_slice,
    pairing_eta, pairing_prob, verify_signed_prob_equivalence
)
from src.risk_core import (
    coherent_risk_primal, coherent_risk_dual, compute_acceptance_set_risk,
    test_monotonicity as check_monotonicity,
    test_S_additivity as check_S_additivity,
    test_convexity as check_convexity,
    test_normalization as check_normalization,
    test_positive_homogeneity as check_positive_homogeneity,
)

TOL = 1e-8


class TestMetricPanelConstruction:
    """Tests for finite metric state space panel construction."""

    def test_panel_A_structure(self):
        """Test Panel A has correct structure."""
        panel = build_panel_A()
        assert panel.N == 6
        assert panel.omega0_idx == 0
        assert panel.S[0] == 0.0
        assert np.all(panel.S[1:] > 0)
        assert abs(panel.P0.sum() - 1.0) < TOL
        assert panel.P0[0] == 0.0

    def test_panel_B_structure(self):
        """Test Panel B star metric structure."""
        panel = build_panel_B()
        assert panel.N == 6
        assert panel.omega0_idx == 0
        # Star: d(0,i)=1 for i>0, d(i,j)=2 for i!=j, i,j>0
        assert abs(panel.D[0, 1] - 1.0) < TOL
        assert abs(panel.D[1, 2] - 2.0) < TOL
        assert np.all(np.diag(panel.D) == 0)

    def test_panel_D_structure(self):
        """Test Panel D near-accumulation panel."""
        panel = build_panel_D(K=20)
        assert panel.N == 21  # 0 + 20 states
        assert panel.states[0] == 0.0  # benchmark at 0
        assert panel.S[0] == 0.0
        assert np.all(panel.S[1:] > 0)
        assert abs(panel.P0[1:].sum() - 1.0) < TOL

    def test_panel_D_bad_S(self):
        """Test Panel D bad instrument S_bad(x)=x^2."""
        panel = build_panel_D_bad_S(K=20)
        # kappa should be very small (approaching 0 as K->infty)
        idx = panel.non_benchmark_indices
        kappa_vals = panel.S[idx] / panel.D[idx, panel.omega0_idx]
        assert kappa_vals.min() < 0.1  # Smallest state is 1/20, kappa=1/20=0.05


class TestMetricValidity:
    """Tests for metric validity checks."""

    def test_panel_A_metric_valid(self):
        """Panel A should have a valid metric."""
        panel = build_panel_A()
        result = check_metric_validity(panel)
        assert result['valid'], f"Metric violations: {result['violations']}"

    def test_panel_B_metric_valid(self):
        """Panel B should have a valid metric."""
        panel = build_panel_B()
        result = check_metric_validity(panel)
        assert result['valid'], f"Metric violations: {result['violations']}"

    def test_panel_D_metric_valid(self):
        """Panel D should have a valid metric."""
        panel = build_panel_D(K=10)
        result = check_metric_validity(panel)
        assert result['valid'], f"Metric violations: {result['violations']}"


class TestAdmissibility:
    """Tests for S admissibility checks."""

    def test_panel_A_admissible(self):
        """Panel A S=id should be admissible with kappa=1."""
        panel = build_panel_A()
        result = check_admissibility(panel)
        assert result['admissible']
        assert abs(result['kappa'] - 1.0) < TOL

    def test_panel_B_admissible(self):
        """Panel B S=d(.,omega_0) should be admissible with kappa=1."""
        panel = build_panel_B()
        result = check_admissibility(panel)
        assert result['admissible']
        assert result['kappa'] > 0

    def test_panel_D_admissible(self):
        """Panel D with S(x)=x is admissible."""
        panel = build_panel_D(K=10)
        result = check_admissibility(panel)
        assert result['admissible']
        assert abs(result['kappa'] - 1.0) < TOL

    def test_panel_D_bad_reduced_kappa(self):
        """Panel D with S_bad has small kappa indicating near-failure."""
        panel_bad = build_panel_D_bad_S(K=20)
        result = check_admissibility(panel_bad)
        # On finite grid kappa = min(x^2/x) = min(x) = 1/K = 0.05 > 0
        # But kappa should be small (=1/K=0.05 for K=20)
        assert result['kappa'] < 0.1
        # Verify kappa approaches 0 as K increases
        kappas = []
        for K in [10, 20, 50]:
            p = build_panel_D_bad_S(K=K)
            r = check_admissibility(p)
            kappas.append(r['kappa'])
        assert kappas[0] > kappas[1] > kappas[2]  # Decreasing


class TestAnchoredPayoffs:
    """Tests for anchored payoff construction."""

    def test_anchor_at_benchmark(self):
        """Anchored payoffs must have X[omega0]=0."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in library.items():
            assert abs(X[panel.omega0_idx]) < TOL, f"{name}: X[omega0]={X[panel.omega0_idx]}"

    def test_lipschitz_seminorm_nonneg(self):
        """Lipschitz seminorm must be non-negative."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in library.items():
            lip = compute_lipschitz_seminorm(X, panel)
            assert lip >= 0, f"{name}: lip={lip}"

    def test_X_over_S_benchmark_zero(self):
        """X/S must be 0 at benchmark state."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in library.items():
            XoS = compute_X_over_S(X, panel)
            assert abs(XoS[panel.omega0_idx]) < TOL, f"{name}: (X/S)[omega0]={XoS[panel.omega0_idx]}"


class TestDualSlice:
    """Tests for the dual signed measure slice."""

    def test_prob_to_eta_slice_conditions(self):
        """Converted eta must satisfy sum=0, <S,eta>=1, eta_i>=0 off benchmark."""
        panel = build_panel_A()
        idx = panel.non_benchmark_indices
        n = len(idx)
        p = np.ones(n) / n  # Uniform
        eta = prob_to_eta(p, panel)
        result = validate_eta_slice(eta, panel)
        assert result['sum_eta_zero'], f"sum(eta)={np.sum(eta)}"
        assert result['S_eta_one'], f"<S,eta>={np.dot(panel.S, eta)}"
        assert result['eta_nonneg_nonbench']

    def test_eta_to_prob_roundtrip(self):
        """Round-trip p -> eta -> p should be exact."""
        panel = build_panel_A()
        idx = panel.non_benchmark_indices
        n = len(idx)
        p_orig = panel.P0[idx]
        eta = prob_to_eta(p_orig, panel)
        p_recovered = eta_to_prob(eta, panel)
        assert np.allclose(p_orig, p_recovered, atol=TOL)

    def test_signed_prob_pairing_equivalence(self):
        """<-X,eta> must equal -E_P[X/S] for any p."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        idx = panel.non_benchmark_indices
        p = np.ones(len(idx)) / len(idx)
        for name, X in list(library.items())[:5]:
            result = verify_signed_prob_equivalence(X, p, panel)
            assert result['match'], f"{name}: residual={result['residual']}"


class TestCoherentRiskAxioms:
    """Tests for coherent risk measure axioms."""

    def test_normalization_panel_A(self):
        """rho(0) = 0."""
        panel = build_panel_A()
        rho_fn = lambda Z: coherent_risk_primal(Z, panel)
        result = check_normalization(panel, rho_fn)
        assert result['ok'], f"rho(0)={result['rho_zero']}"

    def test_S_additivity_panel_A(self):
        """rho(X + mS) = rho(X) - m."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        rho_fn = lambda Z: coherent_risk_primal(Z, panel)
        result = check_S_additivity(X, panel, rho_fn)
        for m, v in result.items():
            assert v['ok'], f"m={m}: residual={v['residual']}"

    def test_monotonicity_panel_A(self):
        """X >= Y => rho(X) <= rho(Y)."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['aS_2.0']  # larger
        Y = library['aS_0.5']  # smaller
        # Ensure X >= Y
        X_high = np.maximum(X, Y)
        X_low = np.minimum(X, Y)
        rho_fn = lambda Z: coherent_risk_primal(Z, panel)
        result = check_monotonicity(X_high, X_low, panel, rho_fn)
        assert result['monotone'], f"residual={result['residual']}"

    def test_convexity_panel_A(self):
        """Convexity inequality holds."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        Y = library['X_basis_2']
        rho_fn = lambda Z: coherent_risk_primal(Z, panel)
        result = check_convexity(X, Y, panel, rho_fn)
        for lam, v in result.items():
            assert v['ok'], f"lambda={lam}: residual={v['residual']}"

    def test_positive_homogeneity_panel_A(self):
        """rho(cX) = c*rho(X) for c>0."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        rho_fn = lambda Z: coherent_risk_primal(Z, panel)
        result = check_positive_homogeneity(X, panel, rho_fn)
        for c, v in result.items():
            assert v['ok'], f"c={c}: residual={v['residual']}"

    def test_primal_dual_equivalence(self):
        """Primal equals dual for coherent risk (worst-case)."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        for name, X in list(library.items())[:5]:
            r_primal = coherent_risk_primal(X, panel)
            r_dual = coherent_risk_dual(X, panel)
            assert abs(r_primal - r_dual) < TOL, f"{name}: primal={r_primal}, dual={r_dual}"

    def test_acceptance_set_reconstruction(self):
        """rho_A(X) must match rho(X) within tolerance."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        rho_fn = lambda Z: coherent_risk_primal(Z, panel)
        m_grid = np.linspace(-20, 20, 10000)
        for name, X in list(library.items())[:4]:
            rho_direct = rho_fn(X)
            rho_A = compute_acceptance_set_risk(X, panel, rho_fn, m_grid=m_grid)
            assert abs(rho_A - rho_direct) < 0.01, f"{name}: direct={rho_direct:.4f}, acceptance={rho_A:.4f}"

    def test_panel_B_axioms(self):
        """Basic axioms hold on Panel B."""
        panel = build_panel_B()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        rho_fn = lambda Z: coherent_risk_primal(Z, panel)
        norm = check_normalization(panel, rho_fn)
        assert norm['ok']
        s_add = check_S_additivity(X, panel, rho_fn)
        for m, v in s_add.items():
            assert v['ok'], f"S-add: m={m}, residual={v['residual']}"
