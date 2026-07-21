# Finite-State Computational Validation of Anchored Lipschitz Risk Measure Theory

Computational validation of benchmark-relative risk measures on anchored Lipschitz spaces using
exact finite-state metric spaces. All four experiments are fully deterministic, rely on no empirical
data, and can be reproduced by running the scripts in `exp/`.

---

## Repository Structure

```
repo/
├── data/                  # No empirical data required (placeholder)
├── src/
│   ├── spaces.py           # Metric panel construction (Panels A, B, C, D)
│   ├── admissibility.py    # Admissibility checks and kappa computation
│   ├── duality.py          # eta ↔ P mappings, signed/probability dual slice
│   ├── risk_core.py        # Generic primal/dual/acceptance-set risk evaluation
│   ├── examples_worst_case.py  # Canonical worst-case coherent risk measure
│   ├── examples_entropic.py    # OCE / entropic benchmark-relative risk measure
│   ├── wasserstein_robust.py   # Wasserstein-robust risk measure (LP via CVXPY)
│   ├── sequences.py        # Deterministic sequence families for Fatou tests
│   ├── continuity_checks.py    # Fatou residual and boundedness diagnostics
│   └── panel_accumulation.py  # Near-benchmark (Panel D) construction
├── exp/
│   ├── run_exp1.py         # Exp 1: Foundational theorem validation
│   ├── run_exp2.py         # Exp 2: Worst-case and entropic closed-form examples
│   ├── run_exp3.py         # Exp 3: Wasserstein-robust risk measure
│   └── run_exp4.py         # Exp 4: Continuity, Fatou, near-benchmark stress tests
├── tests/
│   ├── test_exp1.py        # 25 pytest tests for Exp 1
│   ├── test_exp2.py        # 14 pytest tests for Exp 2
│   ├── test_exp3.py        # 7 pytest tests for Exp 3
│   └── test_exp4.py        # 15 pytest tests for Exp 4
├── results/
│   ├── RESULTS.md          # Summary of all experimental findings
│   ├── exp1_admissibility.csv
│   ├── exp1_risk_values.csv
│   ├── exp1_axioms.csv
│   ├── exp2_worst_case.csv
│   ├── exp2_entropic.csv
│   ├── exp3_robust_values.csv
│   ├── exp3_coherence.csv
│   ├── exp4_fatou.csv
│   ├── exp4_boundedness.csv
│   ├── exp4_kappa_refinement.csv
│   └── plots/
│       ├── exp1_XoverS_profiles.png
│       ├── exp2_risk_comparison.png
│       ├── exp3_robust_vs_delta.png
│       └── exp4_continuity.png
├── README.md
├── AGENTS.md
└── .gitignore
```

---

## Experiments

### Experiment 1 — Foundational Theorem Validation
Verifies admissibility of benchmark instrument S, anchored Lipschitz payoff construction,
primal/dual/acceptance-set equivalence, and all five risk-measure axioms on Panels A and B.

### Experiment 2 — Worst-Case and Entropic/OCE Examples
Reproduces closed-form canonical worst-case (`ρ₀(X) = max_i(−Xᵢ/Sᵢ)`) and entropic
(`ρ(X) = log E_{P₀}[exp(−X/S)]`) risk measures across three panels including non-canonical Panel C.

### Experiment 3 — Wasserstein-Robust Risk Measure
Implements the robust coherent risk `ρ_δˢ(X) = sup_{P ∈ U_δ(P₀)} E_P[−X/S]` as an LP,
validates monotonicity in δ, limiting cases (δ=0 and large-δ convergence to worst-case),
and coherence axioms.

### Experiment 4 — Continuity, Fatou Property, Near-Benchmark Stress Tests
Tests sampled Fatou inequality residuals on uniformly Lipschitz-bounded sequences,
boundedness of `sup_n ρ(−min(1, nS))`, and demonstrates kappa collapse for non-admissible
S_bad(x) = x² under grid refinement.

---

## Installation

```bash
pip install numpy pandas scipy cvxpy matplotlib seaborn POT
```

All other dependencies (`arch`, `hmmlearn`, etc.) are pre-installed in the container.

---

## Running the Experiments

```bash
python exp/run_exp1.py
python exp/run_exp2.py
python exp/run_exp3.py
python exp/run_exp4.py
```

Results are saved to `results/`.

## Running the Tests

```bash
pytest tests/ -v
```

All **61 tests** should pass.

---

## Key Results Summary

| Experiment | Key Metric | Value |
|---|---|---|
| Exp 1 — Admissibility | kappa (Panel A, B) | 1.000 |
| Exp 1 — Primal-Dual Gap | max over all payoffs | 0.00e+00 |
| Exp 1 — Axioms | all pass | ✓ |
| Exp 2 — Worst-Case dual residual | max over panels | 0.00e+00 |
| Exp 2 — Entropic OCE residual | max over panels | < 1e-15 |
| Exp 3 — delta=0 residual | vs. E_{P₀}[−X/S] | 0.00e+00 |
| Exp 3 — Monotonicity in delta | all payoffs | ✓ |
| Exp 4 — Fatou residual | all sequences | 0.00e+00 |
| Exp 4 — kappa_bad at K=100 | approaches 0 | 0.010 |

See `results/RESULTS.md` for the full report.
