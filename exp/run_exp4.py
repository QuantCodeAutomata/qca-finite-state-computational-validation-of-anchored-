"""
run_exp4.py - Experiment 4: Continuity, Fatou Property, Near-Benchmark Stress Tests.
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
    build_panel_A, build_panel_D, build_panel_D_bad_S,
    build_payoff_library, anchor_payoff, compute_lipschitz_seminorm
)
from src.admissibility import check_admissibility
from src.examples_worst_case import rho_worst_case
from src.examples_entropic import entropic_risk_closed_form
from src.sequences import build_family_A, build_family_B, verify_uniform_lipschitz_bound
from src.continuity_checks import (
    compute_fatou_residual, compute_boundedness_statistic, kappa_refinement_study
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'plots'), exist_ok=True)

NS = [1, 2, 5, 10, 20]


def run_fatou_checks(panels_with_rhos):
    """Run Fatou property checks on Family A sequences (X_n = X + (1/n)*Y -> X).

    Family A is used for Fatou verification since it has a clear pointwise limit X.
    Family B (capped losses Y_n=-min(1,nS)) is used for boundedness checks only.
    """
    print("\n=== FATOU PROPERTY CHECKS ===")
    rows = []
    for panel_name, panel, rho_fn, rho_name in panels_with_rhos:
        library = build_payoff_library(panel)
        X = library['X_basis_1']
        Y = library.get('X_basis_2', library['aS_0.5'])

        # Family A: X_n = X + (1/n)*Y, converges pointwise to X as n -> infty
        fam_A = build_family_A(X, Y, panel, ns=NS)
        lip_A = verify_uniform_lipschitz_bound(fam_A)
        fatou_A = compute_fatou_residual(X, fam_A, rho_fn)
        rows.append({
            'panel': panel_name, 'rho': rho_name, 'family': 'A',
            'sup_lip_norm': lip_A['sup_lip_norm'],
            'rho_limit': fatou_A['rho_limit'],
            'liminf_estimate': fatou_A['liminf_estimate'],
            'fatou_residual': fatou_A['fatou_residual'],
            'fatou_satisfied': fatou_A['fatou_satisfied']
        })
        print(f"  {panel_name}/{rho_name}: FamilyA fatou_res={fatou_A['fatou_residual']:.2e}, ok={fatou_A['fatou_satisfied']}")

    return pd.DataFrame(rows)


def run_boundedness_checks(panels_with_rhos):
    """Check sup_n rho(-min(1,nS)) < infinity."""
    print("\n=== BOUNDEDNESS CHECKS ===")
    rows = []
    for panel_name, panel, rho_fn, rho_name in panels_with_rhos:
        result = compute_boundedness_statistic(panel, rho_fn, ns=NS)
        rows.append({
            'panel': panel_name, 'rho': rho_name,
            'sup_value': result['sup_value'],
            'bounded': result['bounded'],
            **{f'n_{n}': result['per_n'][n] for n in NS}
        })
        print(f"  {panel_name}/{rho_name}: sup={result['sup_value']:.4f}, bounded={result['bounded']}")
    return pd.DataFrame(rows)


def run_kappa_refinement():
    """Study kappa collapse for S_bad under grid refinement."""
    print("\n=== KAPPA REFINEMENT STUDY ===")
    K_values = [5, 10, 20, 50, 100]
    result = kappa_refinement_study(K_values)
    rows = [{'K': K, 'kappa_bad': kappa} for K, kappa in result.items()]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(RESULTS_DIR, 'exp4_kappa_refinement.csv'), index=False)
    return df


def run_negative_control():
    """Compare admissible vs non-admissible S on Panel D."""
    print("\n=== NEGATIVE CONTROL (S_bad) ===")
    panel_good = build_panel_D(K=20)
    panel_bad = build_panel_D_bad_S(K=20)

    adm_good = check_admissibility(panel_good)
    adm_bad = check_admissibility(panel_bad)
    print(f"  Panel_D admissible: {adm_good['admissible']}, kappa={adm_good['kappa']:.6f}")
    print(f"  Panel_D_bad admissible: {adm_bad['admissible']}, kappa={adm_bad['kappa']:.6f}")

    # Show that normalization/admissibility fails conceptually for S_bad
    # The effective kappa on the grid
    idx = panel_bad.non_benchmark_indices
    S_vals = panel_bad.S[idx]
    d_vals = panel_bad.D[idx, panel_bad.omega0_idx]
    kappa_per_state = S_vals / d_vals
    print(f"  S_bad kappa per state range: [{kappa_per_state.min():.6f}, {kappa_per_state.max():.6f}]")
    print(f"  Min kappa_bad = {kappa_per_state.min():.6f} (approaches 0 as grid refines)")
    return adm_good, adm_bad


def plot_exp4(df_fatou, df_bound, df_kappa):
    """Generate plots for Experiment 4."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Plot 1: rho(X_n) sequence convergence
    ax = axes[0]
    panel = build_panel_D(K=20)
    library = build_payoff_library(panel)
    X = library['X_basis_1']
    Y = library.get('X_basis_2', library['aS_0.5'])
    fam_A = build_family_A(X, Y, panel, ns=NS)
    rho_fn = lambda Z: rho_worst_case(Z, panel)
    rho_vals = [rho_fn(fam_A[n]['payoff']) for n in NS]
    rho_limit = rho_fn(X)
    ax.plot(NS, rho_vals, 'b-o', label='rho(X_n)', linewidth=2)
    ax.axhline(rho_limit, color='r', linestyle='--', label='rho(X)', linewidth=2)
    ax.set_title('Panel D: rho(X_n) Sequence (Worst-Case)')
    ax.set_xlabel('n')
    ax.set_ylabel('Risk value')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Boundedness statistic vs n
    ax = axes[1]
    panel_D = build_panel_D(K=20)
    rho_fn_D = lambda Z: rho_worst_case(Z, panel_D)
    bound_vals = []
    for n in NS:
        Yn = -np.minimum(1.0, n * panel_D.S)
        Yn = Yn - Yn[panel_D.omega0_idx]
        bound_vals.append(rho_fn_D(Yn))
    ax.plot(NS, bound_vals, 'g-s', linewidth=2)
    ax.set_title('Panel D: rho(-min(1,nS)) vs n (admissible S)')
    ax.set_xlabel('n')
    ax.set_ylabel('rho(-min(1,nS))')
    ax.grid(True, alpha=0.3)

    # Plot 3: Kappa refinement for S_bad
    ax = axes[2]
    K_vals = list(df_kappa['K'])
    kappa_vals = list(df_kappa['kappa_bad'])
    ax.plot(K_vals, kappa_vals, 'r-^', linewidth=2)
    ax.set_title('Kappa Collapse for S_bad(x)=x^2 under Refinement')
    ax.set_xlabel('Grid size K')
    ax.set_ylabel('kappa_bad = 1/K')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'plots', 'exp4_continuity.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {RESULTS_DIR}/plots/exp4_continuity.png")


def main():
    print("=" * 60)
    print("EXPERIMENT 4: Continuity, Fatou Property, Near-Benchmark Stress Tests")
    print("=" * 60)

    panel_A = build_panel_A()
    panel_D = build_panel_D(K=20)

    # Define risk measures to test
    def rho_wc_A(Z): return rho_worst_case(Z, panel_A)
    def rho_wc_D(Z): return rho_worst_case(Z, panel_D)
    def rho_ent_A(Z): return entropic_risk_closed_form(Z, panel_A)

    panels_with_rhos = [
        ('Panel_A', panel_A, rho_wc_A, 'worst_case'),
        ('Panel_D', panel_D, rho_wc_D, 'worst_case'),
        ('Panel_A', panel_A, rho_ent_A, 'entropic'),
    ]

    df_fatou = run_fatou_checks(panels_with_rhos)
    df_fatou.to_csv(os.path.join(RESULTS_DIR, 'exp4_fatou.csv'), index=False)
    print(f"  Saved: {RESULTS_DIR}/exp4_fatou.csv")

    df_bound = run_boundedness_checks(panels_with_rhos)
    df_bound.to_csv(os.path.join(RESULTS_DIR, 'exp4_boundedness.csv'), index=False)
    print(f"  Saved: {RESULTS_DIR}/exp4_boundedness.csv")

    df_kappa = run_kappa_refinement()
    adm_good, adm_bad = run_negative_control()
    plot_exp4(df_fatou, df_bound, df_kappa)

    print("\n=== SUMMARY ===")
    fatou_ok = df_fatou['fatou_satisfied'].dropna().all()
    bound_ok = df_bound['bounded'].all()
    print(f"  All Fatou residuals satisfied: {fatou_ok}")
    print(f"  All boundedness checks finite: {bound_ok}")
    print(f"  Kappa collapse demonstrated: {df_kappa['kappa_bad'].min():.4f} at K={df_kappa['K'].max()}")
    return df_fatou, df_bound, df_kappa


if __name__ == '__main__':
    main()
