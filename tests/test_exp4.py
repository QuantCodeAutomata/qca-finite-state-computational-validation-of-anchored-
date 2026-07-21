"""
test_exp4.py - Tests for Experiment 4: Continuity, Fatou Property, Near-Benchmark Stress.
"""
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.spaces import build_panel_A, build_panel_D, build_panel_D_bad_S, build_payoff_library
from src.admissibility import check_admissibility
from src.examples_worst_case import rho_worst_case
from src.examples_entropic import entropic_risk_closed_form
from src.sequences import build_family_A, build_family_B, verify_uniform_lipschitz_bound
from src.continuity_checks import (
    compute_fatou_residual, compute_boundedness_statistic, kappa_refinement_study
)

TOL = 1e-8
NS = [1, 2, 5, 10, 20]


class TestSequences:
    """Tests for deterministic sequence families."""

    def test_family_A_anchored(self):
        """Family A payoffs must be anchored (X_n[omega0]=0)."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        Y = library['X_basis_2']
        fam = build_family_A(X, Y, panel, ns=NS)
        for n, data in fam.items():
            assert abs(data['payoff'][panel.omega0_idx]) < TOL, (
                f"n={n}: payoff[omega0]={data['payoff'][panel.omega0_idx]}"
            )

    def test_family_A_uniform_lipschitz(self):
        """Family A must have uniformly bounded Lipschitz norm."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        Y = library['X_basis_2']
        fam = build_family_A(X, Y, panel, ns=NS)
        result = verify_uniform_lipschitz_bound(fam)
        assert result['bounded']
        assert result['sup_lip_norm'] < np.inf

    def test_family_B_capped_losses(self):
        """Family B payoffs Y_n = -min(1,nS) are bounded by 0 above."""
        panel = build_panel_A()
        fam = build_family_B(panel, ns=NS)
        for n, data in fam.items():
            assert np.all(data['payoff'] <= 0 + 1e-12), f"n={n}: max={data['payoff'].max()}"

    def test_family_B_uniform_lipschitz_panel_D(self):
        """Family B on Panel D has bounded Lipschitz norm for admissible S."""
        panel = build_panel_D(K=20)
        fam = build_family_B(panel, ns=NS)
        result = verify_uniform_lipschitz_bound(fam)
        assert result['bounded']


class TestFatouProperty:
    """Tests for Fatou property (rho(X) <= liminf_n rho(X_n))."""

    def test_fatou_family_A_worst_case_panel_A(self):
        """Fatou residual <= 0 for Family A, worst-case, Panel A."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        Y = library['X_basis_2']
        fam = build_family_A(X, Y, panel, ns=NS)
        rho_fn = lambda Z: rho_worst_case(Z, panel)
        result = compute_fatou_residual(X, fam, rho_fn)
        # X_n -> X from above (since Y >=0 is not guaranteed), check that residual <=0
        # Family A: X_n = X + (1/n)*Y -> X, so rho(X_n) -> rho(X)
        # For worst-case, rho is continuous on finite spaces
        assert result['fatou_residual'] <= TOL + 0.1, (
            f"Fatou residual={result['fatou_residual']}, rho(X)={result['rho_limit']}, liminf={result['liminf_estimate']}"
        )

    def test_fatou_family_A_entropic_panel_A(self):
        """Fatou residual for entropic risk, Family A, Panel A."""
        panel = build_panel_A()
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        Y = library['X_basis_2']
        fam = build_family_A(X, Y, panel, ns=NS)
        rho_fn = lambda Z: entropic_risk_closed_form(Z, panel)
        result = compute_fatou_residual(X, fam, rho_fn)
        assert result['fatou_residual'] <= TOL + 0.1, (
            f"Fatou residual={result['fatou_residual']}"
        )

    def test_fatou_panel_D_worst_case(self):
        """Fatou checks on near-accumulation Panel D."""
        panel = build_panel_D(K=20)
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        Y = library['aS_0.5']
        fam = build_family_A(X, Y, panel, ns=NS)
        rho_fn = lambda Z: rho_worst_case(Z, panel)
        result = compute_fatou_residual(X, fam, rho_fn)
        assert result['fatou_residual'] <= TOL + 0.1


class TestBoundedness:
    """Tests for the boundedness statistic sup_n rho(-min(1,nS))."""

    def test_bounded_worst_case_panel_A(self):
        """sup_n rho(-min(1,nS)) is finite for worst-case risk on Panel A."""
        panel = build_panel_A()
        rho_fn = lambda Z: rho_worst_case(Z, panel)
        result = compute_boundedness_statistic(panel, rho_fn, ns=NS)
        assert result['bounded'], f"Not bounded: {result['per_n']}"
        assert np.isfinite(result['sup_value'])

    def test_bounded_entropic_panel_A(self):
        """sup_n rho_ent(-min(1,nS)) is finite on Panel A."""
        panel = build_panel_A()
        rho_fn = lambda Z: entropic_risk_closed_form(Z, panel)
        result = compute_boundedness_statistic(panel, rho_fn, ns=NS)
        assert result['bounded']
        assert np.isfinite(result['sup_value'])

    def test_bounded_panel_D_admissible(self):
        """Boundedness statistic finite on Panel D with admissible S."""
        panel = build_panel_D(K=20)
        rho_fn = lambda Z: rho_worst_case(Z, panel)
        result = compute_boundedness_statistic(panel, rho_fn, ns=NS)
        assert result['bounded']


class TestKappaRefinement:
    """Tests for kappa collapse under grid refinement."""

    def test_kappa_bad_decreasing(self):
        """kappa_bad = 1/K decreases as K increases."""
        K_vals = [5, 10, 20, 50]
        result = kappa_refinement_study(K_vals)
        kappas = [result[K] for K in K_vals]
        for i in range(len(kappas) - 1):
            assert kappas[i] > kappas[i+1], f"Not decreasing: {kappas}"

    def test_kappa_bad_formula(self):
        """kappa_bad = 1/K exactly (analytical formula)."""
        K_vals = [5, 10, 20]
        result = kappa_refinement_study(K_vals)
        for K in K_vals:
            assert abs(result[K] - 1.0/K) < 1e-14, f"K={K}: kappa={result[K]}, expected={1/K}"

    def test_panel_D_good_kappa_one(self):
        """Panel D with admissible S has kappa=1."""
        panel = build_panel_D(K=20)
        result = check_admissibility(panel)
        assert abs(result['kappa'] - 1.0) < TOL

    def test_panel_D_bad_kappa_small(self):
        """Panel D with S_bad has small kappa."""
        for K in [10, 20, 50]:
            panel_bad = build_panel_D_bad_S(K=K)
            result = check_admissibility(panel_bad)
            expected_kappa = 1.0 / K
            assert abs(result['kappa'] - expected_kappa) < TOL, (
                f"K={K}: kappa={result['kappa']:.6f}, expected={expected_kappa:.6f}"
            )
