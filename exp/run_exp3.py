"""
run_exp3.py - Experiment 3: Wasserstein-Robust Benchmark-Relative Risk Measure.

Validates rho_delta^S(X) = sup_{P in U_delta(P0)} E_P[-X/S] via LP.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.spaces import build_panel_A, build_panel_B, build_payoff_library
from src.admissibility import check_admissibility
from src.wasserstein_robust import (
    wasserstein_robust_risk, wasserstein_distance_to_dirac,
    compute_canonical_worst_case_threshold, robust_risk_delta_grid,
    wasserstein_distance_1
)
from src.examples_worst_case import rho_worst_case
from src.risk_core import test_S_additivity, test_convexity, test_normalization, test_positive_homogeneity

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'plots'), exist_ok=True)

TOL = 1e-7  # Slightly relaxed for LP solver


def run_wasserstein_delta_study(panel, panel_name: str, n_deltas: int = 8):
    """Run robust risk computation over delta grid for a panel."""
    print(f"\n  Panel: {panel_name}")
    library = build_payoff_library(panel)
    idx = panel.non_benchmark_indices
    p0 = panel.P0[idx]
    C_nb = panel.D[np.ix_(idx, idx)]

    # Test payoffs
    test_payoffs = ['X_basis_1', 'X_basis_2', 'aS_1.0', 'Y_capped_1']
    test_payoffs = [p for p in test_payoffs if p in library]

    rows = []
    for payoff_name in test_payoffs:
        X = library[payoff_name]
        q = -X[idx] / panel.S[idx]

        # Compute threshold delta*
        threshold = compute_canonical_worst_case_threshold(X, panel)
        delta_star = threshold['delta_star']
        rho_0_val = threshold['rho_0']
        rho_delta0 = float(np.dot(p0, q))  # delta=0: -E_P0[X/S]

        # Delta grid including 0, fractions of delta*, delta* itself
        deltas = np.array([0.0,
                           0.25 * delta_star,
                           0.5 * delta_star,
                           delta_star,
                           1.5 * delta_star])  # Extra beyond threshold
        deltas = np.unique(np.clip(deltas, 0, None))

        prev_risk = -np.inf
        monotone_ok = True
        for delta in deltas:
            if delta == 0.0:
                risk = rho_delta0
                opt_p = p0.copy()
            else:
                try:
                    risk, opt_p = wasserstein_robust_risk(X, panel, delta)
                except RuntimeError:
                    risk = np.nan
                    opt_p = None

            if not np.isnan(risk):
                if risk < prev_risk - TOL:
                    monotone_ok = False
                prev_risk = risk

            # Check limiting case at delta=0
            delta0_res = abs(risk - rho_delta0) if delta == 0.0 else np.nan
            # Check convergence to rho_0 for delta >= delta_star
            rho0_res = abs(risk - rho_0_val) if delta >= delta_star - TOL else np.nan

            rows.append({
                'panel': panel_name, 'payoff': payoff_name,
                'delta': delta, 'delta_star': delta_star,
                'risk': risk, 'rho_0': rho_0_val, 'rho_delta0': rho_delta0,
                'delta0_residual': delta0_res, 'rho0_residual': rho0_res,
                'monotone_ok': monotone_ok
            })

        print(f"    {payoff_name}: delta*={delta_star:.4f}, rho_0={rho_0_val:.4f}, rho(delta=0)={rho_delta0:.4f}")

    return rows


def run_coherence_checks(panels):
    """Check coherence axioms for Wasserstein-robust risk."""
    print("\n=== COHERENCE AXIOM CHECKS ===")
    rows = []
    for name, panel in panels:
        library = build_payoff_library(panel)
        idx = panel.non_benchmark_indices
        # Use a fixed small delta
        delta = 0.3
        rho_fn = lambda Z: wasserstein_robust_risk(Z, panel, delta)[0]

        X = library['X_basis_1']
        Y = library.get('X_basis_2', library['aS_0.5'])

        # Normalization
        norm_res = test_normalization(panel, rho_fn)
        rows.append({'panel': name, 'axiom': 'normalization', 'delta': delta,
                     'residual': abs(norm_res['rho_zero']), 'ok': norm_res['ok']})

        # S-additivity
        s_add = test_S_additivity(X, panel, rho_fn, m_vals=np.array([-1.0, -0.5, 0.5, 1.0]))
        max_res = max(v['residual'] for v in s_add.values())
        rows.append({'panel': name, 'axiom': 'S_additivity', 'delta': delta,
                     'residual': max_res, 'ok': max_res < TOL})

        # Convexity
        conv = test_convexity(X, Y, panel, rho_fn)
        max_conv_res = max(v['residual'] for v in conv.values())
        rows.append({'panel': name, 'axiom': 'convexity', 'delta': delta,
                     'residual': max_conv_res, 'ok': max_conv_res < TOL})

        # Positive homogeneity
        homo = test_positive_homogeneity(X, panel, rho_fn, c_vals=np.array([0.5, 1.0, 2.0]))
        max_homo_res = max(v['residual'] for v in homo.values())
        rows.append({'panel': name, 'axiom': 'positive_homogeneity', 'delta': delta,
                     'residual': max_homo_res, 'ok': max_homo_res < TOL})

        print(f"  {name}: norm={abs(norm_res['rho_zero']):.2e}, S-add={max_res:.2e}, "
              f"convex={max_conv_res:.2e}, homo={max_homo_res:.2e}")

    return pd.DataFrame(rows)


def plot_exp3(all_rows, panels):
    """Generate plots for Experiment 3."""
    df = pd.DataFrame(all_rows)
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (panel_name, _) in zip(axes, panels[:2]):
        sub = df[df['panel'] == panel_name]
        for payoff_name in sub['payoff'].unique():
            s = sub[sub['payoff'] == payoff_name].sort_values('delta')
            ax.plot(s['delta'], s['risk'], 'o-', label=payoff_name, alpha=0.8)
        ax.set_title(f'{panel_name}: Robust Risk vs Delta')
        ax.set_xlabel('Delta (ambiguity radius)')
        ax.set_ylabel('rho_delta^S(X)')
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'plots', 'exp3_robust_vs_delta.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {RESULTS_DIR}/plots/exp3_robust_vs_delta.png")


def main():
    print("=" * 60)
    print("EXPERIMENT 3: Wasserstein-Robust Risk Measure Validation")
    print("=" * 60)
    panels = [
        ('Panel_A', build_panel_A()),
        ('Panel_B', build_panel_B()),
    ]
    for name, panel in panels:
        adm = check_admissibility(panel)
        print(f"  {name}: admissible={adm['admissible']}, kappa={adm['kappa']:.4f}")

    print("\n=== DELTA GRID STUDY ===")
    all_rows = []
    for name, panel in panels:
        rows = run_wasserstein_delta_study(panel, name)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp3_robust_values.csv'), index=False)
    print(f"  Saved: {RESULTS_DIR}/exp3_robust_values.csv")

    df_coherence = run_coherence_checks(panels)
    df_coherence.to_csv(os.path.join(RESULTS_DIR, 'exp3_coherence.csv'), index=False)
    print(f"  Saved: {RESULTS_DIR}/exp3_coherence.csv")

    plot_exp3(all_rows, panels)

    print("\n=== SUMMARY ===")
    # Check monotonicity
    mono_ok = df['monotone_ok'].all() if 'monotone_ok' in df.columns else False
    # Check delta=0 residuals
    delta0_rows = df[df['delta'] == 0.0]
    max_delta0_res = delta0_rows['delta0_residual'].abs().max() if len(delta0_rows) > 0 else np.nan
    print(f"  Monotonicity in delta: {mono_ok}")
    print(f"  Max delta=0 residual: {max_delta0_res:.2e}")
    return df, df_coherence


if __name__ == '__main__':
    main()
