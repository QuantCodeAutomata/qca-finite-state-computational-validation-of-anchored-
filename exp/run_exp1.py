"""
run_exp1.py - Experiment 1: Finite-State Computational Validation

Validates core theoretical framework: admissibility, anchored Lipschitz spaces,
acceptance sets, dual representation, and risk measure axioms.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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
    test_monotonicity, test_S_additivity, test_convexity,
    test_normalization, test_positive_homogeneity
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'plots'), exist_ok=True)

TOL = 1e-8


def run_admissibility_checks():
    """Run admissibility checks on all panels."""
    print("\n=== ADMISSIBILITY CHECKS ===")
    panels = [
        ('Panel_A', build_panel_A()),
        ('Panel_B', build_panel_B()),
        ('Panel_D', build_panel_D()),
        ('Panel_D_bad', build_panel_D_bad_S()),
    ]
    rows = []
    for name, panel in panels:
        metric_result = check_metric_validity(panel)
        adm_result = check_admissibility(panel)
        kappa = adm_result['kappa']
        admissible = adm_result['admissible']
        metric_valid = metric_result['valid']
        print(f"  {name}: metric_valid={metric_valid}, admissible={admissible}, kappa={kappa:.6f}")
        if adm_result['violations']:
            print(f"    Violations: {adm_result['violations']}")
        rows.append({
            'panel': name,
            'metric_valid': metric_valid,
            'admissible': admissible,
            'kappa': kappa,
            'violations': '; '.join(adm_result['violations'])
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp1_admissibility.csv'), index=False)
    print(f"  Saved: {RESULTS_DIR}/exp1_admissibility.csv")
    return panels


def run_payoff_and_dual_checks(panels):
    """Run payoff library construction and dual representation checks."""
    print("\n=== PAYOFF AND DUAL REPRESENTATION CHECKS ===")
    rows = []
    for name, panel in panels[:2]:  # Skip D panels for main validation
        library = build_payoff_library(panel)
        idx = panel.non_benchmark_indices
        p0 = panel.P0[idx] if panel.P0 is not None else None

        for payoff_name, X in list(library.items())[:10]:  # First 10 payoffs
            lip = compute_lipschitz_seminorm(X, panel)
            rho_primal = coherent_risk_primal(X, panel)
            rho_dual = coherent_risk_dual(X, panel)
            primal_dual_res = abs(rho_primal - rho_dual)

            # Signed/prob equivalence using uniform probability
            n_nb = len(idx)
            p_uniform = np.ones(n_nb) / n_nb
            eq_result = verify_signed_prob_equivalence(X, p_uniform, panel)

            # Acceptance-set risk
            rho_fn = lambda Z: coherent_risk_primal(Z, panel)
            rho_A = compute_acceptance_set_risk(X, panel, rho_fn)
            accept_res = abs(rho_A - rho_primal)

            rows.append({
                'panel': name, 'payoff': payoff_name,
                'lip_norm': lip, 'rho_primal': rho_primal, 'rho_dual': rho_dual,
                'primal_dual_residual': primal_dual_res,
                'signed_prob_residual': eq_result['residual'],
                'rho_acceptance_set': rho_A,
                'acceptance_set_residual': accept_res,
                'all_ok': primal_dual_res < TOL and eq_result['residual'] < TOL and accept_res < TOL
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp1_risk_values.csv'), index=False)
    print(f"  Processed {len(rows)} payoff/panel combos")
    print(f"  Max primal-dual residual: {df['primal_dual_residual'].max():.2e}")
    print(f"  Max signed-prob residual: {df['signed_prob_residual'].max():.2e}")
    print(f"  Max acceptance-set residual: {df['acceptance_set_residual'].max():.2e}")
    print(f"  Saved: {RESULTS_DIR}/exp1_risk_values.csv")
    return df


def run_axiom_checks(panels):
    """Run axiom verification on deterministic payoff pairs."""
    print("\n=== AXIOM CHECKS ===")
    rows = []
    for name, panel in panels[:2]:
        library = build_payoff_library(panel)
        payoff_names = list(library.keys())
        rho_fn = lambda Z: coherent_risk_primal(Z, panel)

        # Pick representative payoffs
        X = library['X_basis_1']
        Y = library['X_basis_2'] if 'X_basis_2' in library else library['aS_1.0']

        # Normalization
        norm_res = test_normalization(panel, rho_fn)
        rows.append({'panel': name, 'axiom': 'normalization', 'residual': abs(norm_res['rho_zero']), 'ok': norm_res['ok']})
        print(f"  {name} normalization: rho(0)={norm_res['rho_zero']:.2e}, ok={norm_res['ok']}")

        # S-additivity
        s_add = test_S_additivity(X, panel, rho_fn)
        max_res = max(v['residual'] for v in s_add.values())
        all_ok = all(v['ok'] for v in s_add.values())
        rows.append({'panel': name, 'axiom': 'S_additivity', 'residual': max_res, 'ok': all_ok})
        print(f"  {name} S-additivity max residual: {max_res:.2e}, ok={all_ok}")

        # Monotonicity: X_basis_1 >= 0 >= -X_basis_1
        X_pos = X.copy()
        X_neg = -np.abs(library['X_basis_2']) if 'X_basis_2' in library else -np.abs(X)
        # Make sure X_pos >= X_neg componentwise
        X_low = np.minimum(X_pos, X_neg)
        X_high = np.maximum(X_pos, X_neg)
        mono = test_monotonicity(X_high, X_low, panel, rho_fn)
        rows.append({'panel': name, 'axiom': 'monotonicity', 'residual': mono['residual'], 'ok': mono['monotone']})
        print(f"  {name} monotonicity: ok={mono['monotone']}, residual={mono['residual']:.2e}")

        # Convexity
        conv = test_convexity(X, Y, panel, rho_fn)
        max_conv_res = max(v['residual'] for v in conv.values())
        all_conv_ok = all(v['ok'] for v in conv.values())
        rows.append({'panel': name, 'axiom': 'convexity', 'residual': max_conv_res, 'ok': all_conv_ok})
        print(f"  {name} convexity max residual: {max_conv_res:.2e}, ok={all_conv_ok}")

        # Positive homogeneity (coherent case)
        homo = test_positive_homogeneity(X, panel, rho_fn)
        max_homo_res = max(v['residual'] for v in homo.values())
        all_homo_ok = all(v['ok'] for v in homo.values())
        rows.append({'panel': name, 'axiom': 'positive_homogeneity', 'residual': max_homo_res, 'ok': all_homo_ok})
        print(f"  {name} positive homogeneity max residual: {max_homo_res:.2e}, ok={all_homo_ok}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp1_axioms.csv'), index=False)
    print(f"  Saved: {RESULTS_DIR}/exp1_axioms.csv")
    return df


def plot_results(panels):
    """Generate plots for Experiment 1."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (name, panel) in zip(axes, panels[:2]):
        library = build_payoff_library(panel)
        payoffs_to_plot = ['X_basis_1', 'X_basis_2', 'aS_1.0', 'Y_capped_1']
        for pname in payoffs_to_plot:
            if pname in library:
                X = library[pname]
                q = -X[panel.non_benchmark_indices] / panel.S[panel.non_benchmark_indices]
                ax.plot(panel.states[panel.non_benchmark_indices], q, 'o-', label=f'-X/S ({pname})', alpha=0.7)
        ax.set_title(f'{name}: -X/S profiles')
        ax.set_xlabel('State')
        ax.set_ylabel('-X/S')
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'plots', 'exp1_XoverS_profiles.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {RESULTS_DIR}/plots/exp1_XoverS_profiles.png")


def main():
    print("=" * 60)
    print("EXPERIMENT 1: Finite-State Computational Validation")
    print("=" * 60)
    panels = run_admissibility_checks()
    df_risk = run_payoff_and_dual_checks(panels)
    df_axioms = run_axiom_checks(panels)
    plot_results(panels)

    print("\n=== SUMMARY ===")
    all_ok = df_risk['all_ok'].all() and df_axioms['ok'].all()
    print(f"  All checks passed: {all_ok}")
    print(f"  Total payoff checks: {len(df_risk)}")
    print(f"  Total axiom checks: {len(df_axioms)}")
    return df_risk, df_axioms


if __name__ == '__main__':
    main()
