"""
spaces.py - Finite metric state space panels and anchored Lipschitz functions.

All panels are deterministic and exact. States are indexed 0..N with state 0
being the benchmark omega_0.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MetricPanel:
    """A finite metric state space panel.

    Attributes:
        states: array of state indices or values
        D: (N+1)x(N+1) distance matrix
        omega0_idx: index of benchmark state (default 0)
        S: instrument vector (N+1,) with S[omega0_idx]=0, S[i]>0 otherwise
        P0: optional reference probability vector (N+1,) with P0[omega0_idx]=0
        name: panel identifier
    """

    states: np.ndarray
    D: np.ndarray
    omega0_idx: int
    S: np.ndarray
    P0: Optional[np.ndarray]
    name: str = "panel"

    @property
    def N(self) -> int:
        """Number of states."""
        return len(self.states)

    @property
    def non_benchmark_indices(self) -> np.ndarray:
        """Indices of non-benchmark states."""
        return np.array([i for i in range(self.N) if i != self.omega0_idx])

    def S_nonbench(self) -> np.ndarray:
        """S values on non-benchmark states."""
        return self.S[self.non_benchmark_indices]

    def P0_nonbench(self) -> Optional[np.ndarray]:
        """P0 values on non-benchmark states (if P0 is set)."""
        if self.P0 is None:
            return None
        return self.P0[self.non_benchmark_indices]


def build_panel_A() -> MetricPanel:
    """Build Panel A: Omega={0,1,2,3,4,5}, d(i,j)=|i-j|, omega_0=0, S(i)=i.

    Reference probability P0=(0,0.10,0.15,0.20,0.25,0.30).
    """
    states = np.arange(6, dtype=float)
    D = np.abs(states[:, None] - states[None, :])
    S = states.copy()  # S(i)=i
    P0 = np.array([0.0, 0.10, 0.15, 0.20, 0.25, 0.30])
    return MetricPanel(states=states, D=D, omega0_idx=0, S=S, P0=P0, name="Panel_A")


def build_panel_B() -> MetricPanel:
    """Build Panel B: star-network nodes {0,1,2,3,4,5}, omega_0=0, S=d(.,omega_0).

    Edges (0,i) for i=1..5. Shortest-path metric: d(0,i)=1, d(i,j)=2 for i!=j, i,j>=1.
    P0 uniform on leaves 1..5.
    """
    N = 6
    states = np.arange(N, dtype=float)
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                D[i, j] = 0.0
            elif i == 0 or j == 0:
                D[i, j] = 1.0
            else:
                D[i, j] = 2.0
    S = D[0].copy()  # S = d(.,omega_0)
    P0 = np.zeros(N)
    P0[1:] = 1.0 / 5.0  # uniform on leaves
    return MetricPanel(states=states, D=D, omega0_idx=0, S=S, P0=P0, name="Panel_B")


def build_panel_C() -> MetricPanel:
    """Build Panel C: time-and-money panel.

    Omega_C = {0,0.5,1} x {0.8,1.0,1.2}, metric d((t,m),(s,q))=|t-s|+|m-q|,
    benchmark omega_0=(1,1), r=0.05, kappa=0.10, f(t,m)=m*exp(-r*(1-t)),
    S(t,m) = |f(t,m)-f(1,1)| + kappa*d((t,m),(1,1)).
    P0 uniform over non-benchmark states.
    """
    r = 0.05
    kappa = 0.10
    ts = [0.0, 0.5, 1.0]
    ms = [0.8, 1.0, 1.2]
    coords = [(t, m) for t in ts for m in ms]
    N = len(coords)
    # Benchmark state: (1,1)
    omega0_coords = (1.0, 1.0)
    omega0_idx = coords.index(omega0_coords)
    states = np.arange(N, dtype=float)
    # Distance matrix
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            D[i, j] = abs(coords[i][0] - coords[j][0]) + abs(coords[i][1] - coords[j][1])
    # f(t,m) = m * exp(-r*(1-t))
    def f(t: float, m: float) -> float:
        return m * np.exp(-r * (1 - t))

    f0 = f(1.0, 1.0)  # f at benchmark
    # S(t,m) = |f(t,m)-f0| + kappa*d((t,m),omega0)
    S = np.zeros(N)
    for i, (t, m) in enumerate(coords):
        S[i] = abs(f(t, m) - f0) + kappa * D[i, omega0_idx]
    S[omega0_idx] = 0.0  # enforce
    # P0 uniform over non-benchmark
    P0 = np.zeros(N)
    n_nonbench = N - 1
    for i in range(N):
        if i != omega0_idx:
            P0[i] = 1.0 / n_nonbench
    return MetricPanel(states=states, D=D, omega0_idx=omega0_idx, S=S, P0=P0, name="Panel_C")


def build_panel_D(K: int = 20) -> MetricPanel:
    """Build Panel D: near-accumulation benchmark panel.

    Omega_D = {0} U {1/k : k=1,...,K}, d(x,y)=|x-y|, omega_0=0,
    S(x)=x, P0(1/k) proportional to 2^{-k}.
    """
    vals = [1.0 / k for k in range(1, K + 1)]
    states = np.array([0.0] + vals)
    N = len(states)
    D = np.abs(states[:, None] - states[None, :])
    S = states.copy()
    # P0 proportional to 2^{-k} for state 1/k
    raw = np.array([2.0 ** (-k) for k in range(1, K + 1)])
    raw /= raw.sum()
    P0 = np.zeros(N)
    P0[1:] = raw  # index 0 is omega_0
    return MetricPanel(states=states, D=D, omega0_idx=0, S=S, P0=P0, name="Panel_D")


def build_panel_D_bad_S(K: int = 20) -> MetricPanel:
    """Build Panel D with S_bad(x)=x^2 (non-admissible control)."""
    panel = build_panel_D(K)
    S_bad = panel.states ** 2
    return MetricPanel(states=panel.states, D=panel.D, omega0_idx=0,
                       S=S_bad, P0=panel.P0, name="Panel_D_bad")


def anchor_payoff(X_raw: np.ndarray, panel: MetricPanel) -> np.ndarray:
    """Anchor a payoff by subtracting its value at the benchmark state.

    Args:
        X_raw: raw payoff vector
        panel: metric panel
    Returns:
        anchored payoff X with X[omega0_idx]=0
    """
    X = X_raw.copy()
    X -= X[panel.omega0_idx]
    return X


def compute_lipschitz_seminorm(X: np.ndarray, panel: MetricPanel) -> float:
    """Compute the Lipschitz seminorm ||X||_Lip = max_{i!=j} |X_i - X_j| / d(i,j).

    Args:
        X: payoff vector
        panel: metric panel with distance matrix D
    Returns:
        Lipschitz seminorm (float)
    """
    N = panel.N
    max_ratio = 0.0
    for i in range(N):
        for j in range(N):
            if i != j and panel.D[i, j] > 0:
                ratio = abs(X[i] - X[j]) / panel.D[i, j]
                if ratio > max_ratio:
                    max_ratio = ratio
    return max_ratio


def compute_X_over_S(X: np.ndarray, panel: MetricPanel) -> np.ndarray:
    """Compute normalized payoff X/S on non-benchmark states; convention (X/S)[omega0]=0.

    Args:
        X: anchored payoff (X[omega0_idx]=0)
        panel: metric panel
    Returns:
        X_over_S vector of same length, 0 at benchmark index
    """
    idx = panel.non_benchmark_indices
    X_over_S = np.zeros(panel.N)
    X_over_S[idx] = X[idx] / panel.S[idx]
    return X_over_S


def build_payoff_library(panel: MetricPanel) -> dict:
    """Build a deterministic payoff library for a given panel.

    Includes:
    - Distance basis functions X^(k)
    - Instrument multiples a*S
    - Basis spreads X^(k,l)
    - Capped losses Y_n = -min(1, n*S)
    - Convergence perturbations X_n = X + (1/n)*Y

    Args:
        panel: metric panel
    Returns:
        dict mapping payoff name to numpy array
    """
    library = {}
    N = panel.N
    omega0 = panel.omega0_idx
    # Distance basis X^(k)(omega) = d(omega, omega_k) - d(omega_0, omega_k)
    for k in range(N):
        Xk = panel.D[:, k] - panel.D[omega0, k]
        library[f"X_basis_{k}"] = anchor_payoff(Xk, panel)
    # Instrument multiples a*S
    for a in [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]:
        aS = a * panel.S
        library[f"aS_{a}"] = anchor_payoff(aS, panel)
    # Basis spreads X^(k,l) = X^(k) - X^(l)
    for k in range(1, min(N, 4)):
        for l in range(k + 1, min(N, 4)):
            spread = library[f"X_basis_{k}"] - library[f"X_basis_{l}"]
            library[f"X_spread_{k}_{l}"] = spread
    # Capped losses Y_n = -min(1, n*S)
    for n in [1, 2, 5, 10, 20]:
        Yn = -np.minimum(1.0, n * panel.S)
        library[f"Y_capped_{n}"] = anchor_payoff(Yn, panel)
    # Convergence perturbations X_n = X_basis_1 + (1/n)*Y_capped_1
    X_base = library["X_basis_1"].copy()
    Y_pert = library["Y_capped_1"].copy()
    for n in [1, 2, 5, 10, 20]:
        library[f"X_pert_{n}"] = X_base + (1.0 / n) * Y_pert
    return library
