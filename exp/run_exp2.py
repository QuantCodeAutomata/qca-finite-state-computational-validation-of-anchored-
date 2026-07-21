"""
run_exp2.py - Experiment 2: Canonical Worst-Case and Entropic/OCE Risk Measures.

Reproduces closed-form risk measures and validates all representations.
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
    build_panel_A, build_panel_B, build_panel_C,
    build_payoff_library, compute_lipschitz_seminorm
)
from src.admissibility import check_admissibility
from src.examples_worst_case import (
    rho_worst_case, rho_worst_case_prob_dual, rho_worst_case_signed_dual,
    validate_worst_case_all_representations
)
from src.examples_entropic import (
    entropic_risk_closed_form, entropic_risk_oce_clean,
    entropic_risk_prob_dual, validate_entropic_all_representations,
    compute_gibbs_optimizer, relative_entropy
)
from src.risk_core import (
    test_monotonicity, test_S_additivity, test_convexity,
    test_normalization, test_positive_homogeneity, compute_acceptance_set_risk
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'plots'), exist_ok=True)

TOL = 1e-8


def run_worst_case_experiment(panels):
    """Validate worst-case risk measure on all panels."""
    print("\n=== WORST-CASE RISK MEASURE ===")
    rows = []
    for name, panel in panels:
        library = build_payoff_library(panel)
        rho_fn = lambda Z: rho_worst_case(Z, panel)

        for payoff_name, X in list(library.items())[:8]:
            result = validate_worst_case_all_representations(X, panel, tol=1e-10)
            accept_res = abs(compute_acceptance_set_risk(X, panel, rho_fn) - result['rho_direct'])
            rows.append({
                'panel': name, 'payoff': payoff_name,
                'rho_direct': result['rho_direct'],
                'rho_prob_dual': result['rho_prob_dual'],
                'rho_signed_dual': result['rho_signed_dual'],
                'direct_prob_residual': result['direct_prob_residual'],
                'direct_signed_residual': result['direct_signed_residual'],
                'acceptance_set_residual': accept_res,
                'all_agree': result['all_agree']
            })

        # Axiom checks
        X = library['X_basis_1']
        Y = library.get('X_basis_2', library['aS_1.0'])
        s_add = test_S_additivity(X, panel, rho_fn)
        max_add_res = max(v['residual'] for v in s_add.values())
        norm_res = test_normalization(panel, rho_fn)
        print(f"  {name}: max_dual_residual={max(r['direct_prob_residual'] for r in rows if r['panel']==name):.2e}, S-add={max_add_res:.2e}, norm={norm_res['rho_zero']:.2e}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp2_worst_case.csv'), index=False)
    print(f"  Saved: {RESULTS_DIR}/exp2_worst_case.csv")
    return df


def run_entropic_experiment(panels):
    """Validate entropic/OCE risk measure on all panels."""
    print("\n=== ENTROPIC/OCE RISK MEASURE ===")
    rows = []
    for name, panel in panels:
        if panel.P0 is None:
            continue
        idx = panel.non_benchmark_indices
        if np.any(panel.P0[idx] <= 0):
            print(f"  Skipping {name}: P0 not strictly positive on non-benchmark states")
            continue

        library = build_payoff_library(panel)
        rho_fn = lambda Z: entropic_risk_closed_form(Z, panel)

        for payoff_name, X in list(library.items())[:8]:
            result = validate_entropic_all_representations(X, panel, tol=TOL)
            accept_res = abs(compute_acceptance_set_risk(X, panel, rho_fn) - result['rho_closed_form'])
            rows.append({
                'panel': name, 'payoff': payoff_name,
                'rho_closed_form': result['rho_closed_form'],
                'rho_oce': result['rho_oce'],
                'rho_prob_dual': result['rho_prob_dual'],
                'closed_oce_residual': result['closed_oce_residual'],
                'closed_dual_residual': result['closed_dual_residual'],
                'acceptance_set_residual': accept_res,
                'all_agree': result['all_agree']
            })

        print(f"  {name}: max_oce_res={max(r['closed_oce_residual'] for r in rows if r['panel']==name):.2e}, "
              f"max_dual_res={max(r['closed_dual_residual'] for r in rows if r['panel']==name):.2e}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp2_entropic.csv'), index=False)
    print(f"  Saved: {RESULTS_DIR}/exp2_entropic.csv")
    return df


def plot_exp2(panels):
    """Generate comparison plots for Exp 2."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Worst-case vs entropic on Panel A
    panel_A = panels[0][1]
    library = build_payoff_library(panel_A)
    payoff_names = list(library.keys())[:6]
    wc_vals = [rho_worst_case(library[p], panel_A) for p in payoff_names]
    ent_vals = []
    idx = panel_A.non_benchmark_indices
    for p in payoff_names:
        try:
            ent_vals.append(entropic_risk_closed_form(library[p], panel_A))
        except Exception:
            ent_vals.append(np.nan)
    x = np.arange(len(payoff_names))
    axes[0].bar(x - 0.2, wc_vals, 0.4, label='Worst-case', color='steelblue', alpha=0.8)
    axes[0].bar(x + 0.2, ent_vals, 0.4, label='Entropic', color='coral', alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(payoff_names, rotation=45, ha='right', fontsize=7)
    axes[0].set_title('Panel A: Worst-Case vs Entropic Risk')
    axes[0].set_ylabel('Risk Value')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: S-additivity verification
    X = library['X_basis_1']
    m_vals = np.linspace(-2, 2, 50)
    rho_shifted_wc = [rho_worst_case(X + m * panel_A.S, panel_A) for m in m_vals]
    expected = [rho_worst_case(X, panel_A) - m for m in m_vals]
    axes[1].plot(m_vals, rho_shifted_wc, 'b-', label='rho(X+mS)', linewidth=2)
    axes[1].plot(m_vals, expected, 'r--', label='rho(X) - m', linewidth=2, alpha=0.8)
    axes[1].set_title('S-Additivity Verification (Panel A, X_basis_1)')
    axes[1].set_xlabel('m')
    axes[1].set_ylabel('Risk')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'plots', 'exp2_risk_comparison.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {RESULTS_DIR}/plots/exp2_risk_comparison.png")


def main():
    print("=" * 60)
    print("EXPERIMENT 2: Worst-Case and Entropic/OCE Risk Measures")
    print("=" * 60)
    panels = [
        ('Panel_A', build_panel_A()),
        ('Panel_B', build_panel_B()),
        ('Panel_C', build_panel_C()),
    ]
    for name, panel in panels:
        adm = check_admissibility(panel)
        print(f"  {name}: admissible={adm['admissible']}, kappa={adm['kappa']:.4f}")

    df_wc = run_worst_case_experiment(panels)
    df_ent = run_entropic_experiment(panels)
    plot_exp2(panels)

    print("\n=== SUMMARY ===")
    print(f"  Worst-case all_agree: {df_wc['all_agree'].all()}")
    print(f"  Entropic all_agree: {df_ent['all_agree'].all() if len(df_ent) > 0 else 'N/A'}")
    return df_wc, df_ent


if __name__ == '__main__':
    main()
