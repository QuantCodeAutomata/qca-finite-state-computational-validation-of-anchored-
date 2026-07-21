# AGENTS.md - Repository Knowledge Base

## Project Overview
Finite-state benchmark-relative risk measure framework. All computation is
deterministic and self-contained (no network access required).

## Source Module API Summary

### `src/spaces.py`
- `MetricPanel` dataclass: `.N`, `.omega0_idx`, `.states`, `.D`, `.S`, `.P0`,
  `.non_benchmark_indices`, `.S_nonbench()`, `.P0_nonbench()`
- `build_panel_A()` — 6 states, |i-j| metric, S(i)=i, P0=[0,.10,.15,.20,.25,.30]
- `build_panel_B()` — star graph, S=d(·,ω₀)
- `build_panel_C()` — time×money panel, non-canonical S
- `build_panel_D(K)` — N=K+1 states ({0}∪{1/k}), S(x)=x, kappa=1
- `build_panel_D_bad_S(K)` — same grid, S_bad(x)=x², kappa=1/K→0
- `build_payoff_library(panel)` — dict of anchored payoffs
- `anchor_payoff`, `compute_lipschitz_seminorm`, `compute_X_over_S`

### `src/admissibility.py`
- `check_metric_validity(panel)` → `{valid, violations}`
- `check_admissibility(panel)` → `{admissible, kappa, violations}`
  - kappa = min_{i≠ω₀} S_i/d(i,ω₀); admissible iff kappa > 0

### `src/duality.py`
- `prob_to_eta(p, panel)` — probability on non-bench → signed measure (N,)
- `eta_to_prob(eta, panel)` — signed measure → probability on non-bench
- `validate_eta_slice(eta, panel)` → `{sum_eta_zero, S_eta_one, eta_nonneg_nonbench, valid}`
- `pairing_eta(X, eta)`, `pairing_prob(X, p, panel)`
- `verify_signed_prob_equivalence(X, p, panel)` → `{pairing_eta, pairing_prob, residual, match}`

### `src/risk_core.py`
- `coherent_risk_primal/dual(X, panel)` — max_{i≠0}(-X_i/S_i)
- `compute_acceptance_set_risk(X, panel, rho_fn, m_grid=None)` — grid search,
  default grid `np.linspace(-20,20,2000)` has step≈0.02; pass `m_grid=np.linspace(-20,20,10000)`
  for <0.01 accuracy
- `test_monotonicity`, `test_S_additivity`, `test_convexity`,
  `test_normalization`, `test_positive_homogeneity` — axiom-checking helpers
- Uses **CLARABEL** solver

### `src/examples_worst_case.py`
- `rho_worst_case`, `rho_worst_case_prob_dual`, `rho_worst_case_signed_dual`
- `validate_worst_case_all_representations(X, panel, tol)`

### `src/examples_entropic.py`
- `entropic_risk_closed_form(X, panel)` — log E_{P₀}[exp(-X/S)]
- `entropic_risk_oce_clean(X, panel)` — scipy scalar minimization
- `entropic_risk_prob_dual(X, panel)` — KL-penalized dual
- `compute_gibbs_optimizer(X, panel)` — optimal p* on non-bench states
- `relative_entropy(p, p0)` — KL divergence

### `src/wasserstein_robust.py`
- `wasserstein_distance_1(p, q, C)` — LP via **CLARABEL**
- `wasserstein_robust_risk(X, panel, delta)` → `(risk, opt_p)`
- `compute_canonical_worst_case_threshold(X, panel)` → `{delta_star, rho_0, ...}`

### `src/sequences.py`
- `build_family_A(X, Y, panel, ns)` — X_n = X + (1/n)*Y
- `build_family_B(panel, ns)` — Y_n = -min(1, nS) anchored
- `verify_uniform_lipschitz_bound(family)` → `{sup_lip_norm, bounded, per_n}`

### `src/continuity_checks.py`
- `compute_fatou_residual(X_limit, family, rho_fn)` → `{fatou_residual, ...}`
- `compute_boundedness_statistic(panel, rho_fn, ns)` → `{sup_value, bounded, per_n}`
- `kappa_refinement_study(K_values)` → `{K: 1/K}` (analytical)

## Testing Patterns & Pitfalls

### Solver: use CLARABEL (not ECOS)
Both `src/risk_core.py` and `src/wasserstein_robust.py` use `cp.CLARABEL`.

### Pytest collection conflict
`src/risk_core.py` defines helper functions named `test_*` (e.g. `test_normalization`,
`test_S_additivity`). **If you import these into a test file they get collected
by pytest as test cases and fail.**  
Fix: alias them at import time:
```python
from src.risk_core import (
    test_normalization as check_normalization,
    test_S_additivity as check_S_additivity,
    ...
)
```
The root `conftest.py` sets `collect_ignore_glob = ["src/*.py"]` to prevent
direct collection from the src directory.

### `compute_acceptance_set_risk` grid resolution
Default grid (`linspace(-20,20,2000)`, step≈0.02) cannot achieve <0.01 accuracy.
Pass `m_grid=np.linspace(-20,20,10000)` (step≈0.004) for tighter tolerance.

### Panel D kappa values
- `build_panel_D(K)` with S(x)=x: kappa = 1.0 exactly
- `build_panel_D_bad_S(K)` with S(x)=x²: kappa = 1/K → 0 as K→∞

### Wasserstein LP at delta=0
At delta=0, robust risk = -E_{P0}[X/S]. CLARABEL handles this correctly.
Tolerance for LP-based results: 1e-6 (not 1e-8).
