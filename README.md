# Hardware-Aware Constrained QAOA for Real-Market Portfolio Optimization

**BasQ Qiskit Fall Fest 2026 — Combinatorial Optimization Challenge**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/15xzAtia1Kd71e_NSttv2yYjL7F34QeX3?usp=sharing)

An end-to-end empirical study of the **Quantum Approximate Optimization Algorithm (QAOA)** for budget-constrained Markowitz portfolio selection on real equity/ETF market data (`458` trading days, `2025-01-02` to `2026-10-30`). This project benchmarks soft-penalty QAOA against hard-constraint native `XXPlusYY` XY-mixer QAOA (using both standard Expectation and Conditional Value-at-Risk objectives), compares against exact Mixed-Integer Quadratic Programming (MIQP), Swap-based Simulated Annealing (`Swap-SA`), and Classical Greedy baselines, evaluates compilation overhead and noisy execution on IBM's 133-qubit heavy-hex `FakeTorino` backend, applies symmetry-verification post-selection and `X-X` dynamical decoupling, validates out-of-sample performance across a 16-window walk-forward financial backtest, and measures heavy-hex transpilation scaling up to $N = 20$ assets.

---

## Table of Contents

1. [Challenge Alignment](#1-challenge-alignment)
2. [Mathematical Formulation](#2-mathematical-formulation)
  - [2.1 Constrained Portfolio Objective & QUBO](#21-constrained-portfolio-objective--qubo)
  - [2.2 Exact QUBO-to-Ising Hamiltonian Mapping](#22-exact-qubo-to-ising-hamiltonian-mapping)
  - [2.3 Operator Normalization](#23-operator-normalization)
  - [2.4 QAOA Ansatz, Shallow Feasible Initial State & Native `XXPlusYY` Mixers](#24-qaoa-ansatz-shallow-feasible-initial-state--native-xxplusyy-mixers)
  - [2.5 Classical Objectives: Expectation (Mean) vs. Exact CVaR](#25-classical-objectives-expectation-mean-vs-exact-cvar)
  - [2.6 Evaluation Metrics & Classical Baselines](#26-evaluation-metrics--classical-baselines)
3. [Complete Parameter & Hyperparameter Reference](#3-complete-parameter--hyperparameter-reference)
4. [Notebook Architecture (Cell-by-Cell)](#4-notebook-architecture-cell-by-cell)
5. [Complete Experimental Results & Analysis](#5-complete-experimental-results--analysis)
  - [5.1 Market Universe & Ground-Truth Portfolio](#51-market-universe--ground-truth-portfolio)
  - [5.2 Ideal Simulation & Heavy-Hex Transpilation ($`N=8, K=3, p=2`$)](#52-ideal-simulation--heavy-hex-transpilation-n8-k3-p2)
  - [5.3 Penalty Weight Sweep ($`\lambda \in \{0.10, 0.35, 1.00, 2.00\}`$)](#53-penalty-weight-sweep-lambda-in-010-035-100-200)
  - [5.4 Depth Scaling ($`p = 1 \to 3`$) with `INTERP` Warm Starts](#54-depth-scaling-p--1-to-3-with-interp-warm-starts)
  - [5.5 Noisy `FakeTorino` Simulation & Symmetry Post-Selection](#55-noisy-faketorino-simulation--symmetry-post-selection)
  - [5.6 Dynamical Decoupling (`ALAP` + Balanced `X-X`)](#56-dynamical-decoupling-alap--balanced-x-x)
  - [5.7 Walk-Forward Out-of-Sample Financial Backtest](#57-walk-forward-out-of-sample-financial-backtest)
  - [5.8 Heavy-Hex Transpilation Scaling ($`N = 8 \to 20`$)](#58-heavy-hex-transpilation-scaling-n--8-to-20)
6. [Visualizations Guide](#6-visualizations-guide)
7. [Quickstart & Reproducibility](#7-quickstart--reproducibility)
8. [References, Credits & License](#8-references-credits--license)

---

## 1. Challenge Alignment

This repository addresses all three difficulty tiers of the **BasQ Qiskit Fall Fest 2026** portfolio optimization challenge:

| Challenge Tier | Requirements | Implemented in `QAOA.ipynb` |
| :--- | :--- | :--- |
| **Beginner** | Encode portfolio + budget penalty into an Ising Hamiltonian, sweep depth $p$ and penalty $\lambda$, verify against brute force. | Real 8-asset universe (`458` trading days), exact Ising derivation verified via sparse diagonalization to $10^{-10}$ across all $2^8 = 256$ states, $\lambda \in \{0.10, 0.35, 1.00, 2.00\}$ sweep, $p \in \{1, 2, 3\}$ sweep, exact brute-force ground truth over all $\binom{8}{3} = 56$ feasible portfolios. |
| **Intermediate** | Commit to a strategy, justify against classical baselines, use constraint-preserving mixers, better initialization, or improved objectives. | Exact MIQP, Swap-Simulated Annealing (`Swap-SA`), and Classical Greedy baselines; depth-3 $K$-CNOT feasible initial state; native `XXPlusYY` `Ring-XY` vs. `Complete-XY` mixers; Mean vs. exact $\text{CVaR}_{\alpha=0.2}$; operator-normalized $H_C$; adiabatic linear-ramp & `INTERP` warm starts; 16-window walk-forward out-of-sample backtest with warm-start parameter transfer. |
| **Advanced / Hardware** | Confront heavy-hex connectivity, SWAP overhead, noise mitigation (dynamical decoupling, post-selection), and scaling toward utility scale. | `FakeTorino` (133-qubit IBM Heron) `opt_level=3` transpilation Pareto frontier; noisy 8,192-shot simulation benchmarked against the Uniform-Feasible Noise Floor; exact $K=3$ Hamming-weight post-selection; `ALAP` `X-X` dynamical decoupling; heavy-hex 2Q-gate & depth scaling across $N \in \{8, 12, 16, 20\}$. |

---

## 2. Mathematical Formulation

### 2.1 Constrained Portfolio Objective & QUBO

Given $N$ assets with annualized expected return vector $\mu \in \mathbb{R}^N$, annualized return covariance matrix $\Sigma \in \mathbb{R}^{N \times N}$ ($\Sigma = \Sigma^\top \succ 0$), risk-aversion factor $q > 0$, and exact cardinality budget $K \in \{1, \dots, N\}$, binary portfolio selection solves:

$$
\min_{x \in \{0, 1\}^N} \; f(x) = q \, x^\top \Sigma x - \mu^\top x \qquad \text{subject to} \qquad \sum_{i=1}^N x_i = K
$$

To encode the cardinality constraint softly (for standard $X$-mixer QAOA), we form the Quadratic Unconstrained Binary Optimization (QUBO) objective with penalty strength $\lambda \ge 0$:

$$
f_{\text{QUBO}}(x; \lambda) = q \, x^\top \Sigma x - \mu^\top x + \lambda \left(\sum_{i=1}^N x_i - K\right)^2
$$

When using constraint-preserving XY mixers, we set $\lambda = 0$ because the quantum evolution remains strictly inside the feasible Hamming-weight-$K$ subspace.

---

### 2.2 Exact QUBO-to-Ising Hamiltonian Mapping

Substituting $`x_i = \frac{1 - Z_i}{2}`$ where $Z_i \in \{+1, -1\}$ is the Pauli-$Z$ operator on qubit $i$ (using $Z_i^2 = I$ and Qiskit's little-endian string convention where qubit $0$ is the rightmost character), the QUBO maps identically to:

$$
f_{\text{QUBO}}(x; \lambda) = \langle x | (H_C + E_0 I) | x \rangle, \qquad H_C = \sum_{i=0}^{N-1} h_i Z_i + \sum_{0 \le i < j < N} J_{ij} Z_i Z_j
$$

with exact closed-form coefficients:

$$
h_i = \frac{1}{2}\mu_i - \frac{1}{2}q \sum_{j=0}^{N-1} \Sigma_{ij} + \lambda\left(K - \frac{N}{2}\right)
$$

$$
J_{ij} = \frac{1}{2}\left(q \, \Sigma_{ij} + \lambda\right) \qquad (i < j)
$$

$$
E_0 = \frac{1}{4}q \sum_{i=0}^{N-1}\sum_{j=0}^{N-1} \Sigma_{ij} + \frac{1}{4}q \text{Tr}(\Sigma) - \frac{1}{2}\sum_{i=0}^{N-1} \mu_i + \lambda\left[\left(\frac{N}{2} - K\right)^2 + \frac{N}{4}\right]
$$

> **Exact Verification:** `verify_hamiltonian()` asserts $`|\text{diag}(H_C)_{x} + E_0 - f_{\text{QUBO}}(x; \lambda)| < 10^{-10}`$ via sparse diagonal evaluation across all $2^8 = 256$ computational basis states for both $\lambda = 0.35$ and $\lambda = 0.0$.

---

### 2.3 Operator Normalization

As $\lambda$ varies from $0.0$ to $2.0$, the spectral norm of $H_C$ changes by an order of magnitude, which destabilizes fixed optimizer step sizes. Inside `build_ansatz`, we pass a normalized cost operator to the circuit:

$$
H_C^{\text{scaled}} = \frac{H_C}{\max_k |c_k|}
$$

so that the variational angle $\gamma$ remains $\mathcal{O}(1)$ across all $\lambda$ values, while classical energy and CVaR evaluations always use the **unscaled** $H_C + E_0$.

---

### 2.4 QAOA Ansatz, Shallow Feasible Initial State & Native `XXPlusYY` Mixers

A depth-$p$ QAOA circuit prepares the trial state:

$$
|\psi(\boldsymbol{\beta}, \boldsymbol{\gamma})\rangle = \prod_{l=1}^{p} \left( e^{-i \beta_l H_M} e^{-i \gamma_l H_C^{\text{scaled}}} \right) |\psi_0\rangle
$$

#### Variant 1: Soft-Penalty X-QAOA
- **Initial state:** $`|\psi_0\rangle = |+\rangle^{\otimes N}`$ (uniform superposition over all $2^N$ states).
- **Mixer:** $`H_M = \sum_{i=0}^{N-1} X_i`$ (standard transverse-field mixer; does not conserve Hamming weight).

#### Variants 2 & 3: Hard-Constraint Native `XXPlusYY` XY-QAOA (`Ring-XY` and `Complete-XY`)
- **Shallow $K$-CNOT Feasible Initial State (Depth 3):** Instead of an $\mathcal{O}(NK)$-gate Dicke state, for $2K \le N$ we prepare a product of $K$ disjoint symmetric Bell pairs on qubit pairs $(2m, 2m+1)$ using `H(2m) -> CNOT(2m, 2m+1) -> X(2m+1)`:

$$
|\psi_0\rangle = \bigotimes_{m=0}^{K-1} \left(\frac{|01\rangle + |10\rangle}{\sqrt{2}}\right)_{2m, 2m+1} \otimes |0\rangle^{\otimes (N - 2K)}
$$

  Every basis state in $|\psi_0\rangle$ has exact Hamming weight $K$ (one excitation per pair), requiring only $K$ CNOTs and constant circuit depth $3$, while sitting in the $+1$ eigenstate of each pair's XY term.

- **Constraint-Preserving XY Mixer (`XXPlusYYGate`):**

$$
H_M^{\text{XY}}(E) = \sum_{(i,j) \in E} \frac{1}{2}\left(X_i X_j + Y_i Y_j\right)
$$

  Because $`\left[X_i X_j + Y_i Y_j, \; Z_i + Z_j\right] = 0`$, the XY mixer commutes with the total Hamming-weight operator $`\hat{N} = \sum_{i=0}^{N-1} \frac{I - Z_i}{2}`$. Implementing each edge directly via Qiskit's native `XXPlusYYGate` avoids Trotterized Pauli-evolution overhead, and under noiseless evolution yields $P(\text{feas}) = 1.000$ identically for all angles $(\boldsymbol{\beta}, \boldsymbol{\gamma})$.

- **Mixer Topologies Compared:**
  - **Ring-XY:** $`E_{\text{ring}} = \{(i, (i+1) \bmod N) : 0 \le i < N\}`$, $|E| = N$ edges ($\mathcal{O}(N)$ hardware cost).
  - **Complete-XY:** $`E_{\text{complete}} = \{(i, j) : 0 \le i < j < N\}`$, $`|E| = \frac{N(N-1)}{2}`$ edges ($\mathcal{O}(N^2)$ hardware cost).

---

### 2.5 Classical Objectives: Expectation (Mean) vs. Exact CVaR

- **Expectation (Mean):** Minimizes the full distribution average via `StatevectorEstimator`:

$$
\mathcal{L}_{\mathrm{Mean}}(\boldsymbol{\beta}, \boldsymbol{\gamma}) = \langle \psi(\boldsymbol{\beta}, \boldsymbol{\gamma}) \mid H_{C} \mid \psi(\boldsymbol{\beta}, \boldsymbol{\gamma}) \rangle
$$

- **Exact $\mathrm{CVaR}_{\alpha}$ ($\alpha = 0.2$):** Minimizes the expected energy of only the lowest-energy $\alpha$-fraction of probability mass. Let energies $`E_{(1)} \le E_{(2)} \le \dots \le E_{(2^{N})}`$ be sorted with corresponding exact statevector probabilities $`p_{(k)} = |\langle x_{(k)} \mid \psi \rangle|^{2}`$, and let $k^{*}$ be the smallest index such that $`\sum_{k=1}^{k^{*}} p_{(k)} \ge \alpha`$:

$$
\mathrm{CVaR}_{\alpha}(\boldsymbol{\beta}, \boldsymbol{\gamma}) = \frac{1}{\alpha}\left(\sum_{k=1}^{k^{\ast}-1} p_{(k)} E_{(k)} + \left(\alpha - \sum_{k=1}^{k^{\ast}-1} p_{(k)}\right) E_{(k^{\ast})}\right)
$$

---

### 2.6 Evaluation Metrics & Classical Baselines

Let $`f_{\text{best}} = \min_{x: \sum x = K} f(x)`$ and $`f_{\text{worst}} = \max_{x: \sum x = K} f(x)`$ be the exact brute-force best and worst feasible portfolio energies, with optimal portfolio $x^*$.

- **Normalized Approximation Ratio of a bitstring $x$:**

```math
r(x) = \begin{cases} \frac{f_{\text{worst}} - f(x)}{f_{\text{worst}} - f_{\text{best}}} \in [0, 1], & \text{if } \sum_{i=1}^N x_i = K \\ 0, & \text{otherwise} \end{cases}
```

- **Feasibility Probability:** $`P(\text{feas}) = \sum_{x: \sum x = K} \hat{p}(x)`$
- **Expected Approximation Ratio:** $`E[\text{ratio}] = \sum_{x} \hat{p}(x) \, r(x)`$
- **Conditional Approximation Ratio:** $`E[r \mid \text{feas}] = \dfrac{E[\text{ratio}]}{P(\text{feas})}`$
- **Ground-State Probability:** $`P(\text{opt}) = \hat{p}(x^*)`$
- **Uniform-Feasible Noise Floor:** Sampling uniformly at random over all $\binom{8}{3} = 56$ feasible portfolios yields $E[\text{ratio}] = 0.605$ and $P(\text{opt}) = 1/56 \approx 0.0179$. Any noisy hardware decoder must beat this baseline to demonstrate genuine quantum signal above depolarizing noise.
- **Classical Baselines:**
  - **Exact MIQP:** Exact integer quadratic solver (`f(x*) = -0.63969`, `ratio = 1.000`).
  - **Swap-SA (Classical):** Cardinality-preserving swap simulated annealing; matches the exact MIQP optimum (`f(x) = -0.63969`, `ratio = 1.000`).
  - **Classical Greedy:** Selects the $K=3$ assets with the highest individual annualized expected returns $\mu_i$ (`JNJ, XOM, NVDA`, ignoring covariance $\Sigma$). Achieves `f(x) = -0.52184`, $E[\text{ratio}] = 0.920$, and $P(\text{opt}) = 0.000$.

---

## 3. Complete Parameter & Hyperparameter Reference

| Category | Parameter | Value | Description |
| :--- | :--- | :--- | :--- |
| **Market Data** | `tickers` | `["NVDA", "MSFT", "META", "JNJ", "PG", "GLD", "TLT", "XOM"]` | 8-asset multi-sector equity, gold, bond, and energy universe |
| | `START_DATE` / `END_DATE` | `2025-01-02` to `2026-10-30` | `458` trading days (`yfinance`, `auto_adjust=True`) |
| | Data Manifest Hashes | `mu_hash=c6aa50e9c6513841` | `sigma_hash=880b0960c93ec2b4` (deterministic `.parquet` cache) |
| | `TRADING_DAYS` | `252` | Annualization factor for daily log returns ($\mu, \Sigma$) |
| **Problem** | `N` | `8` | Number of assets / qubits ($2^8 = 256$ states) |
| | `K` | `3` | Exact cardinality budget ($\binom{8}{3} = 56$ feasible states, $21.9\%$) |
| | `q` | `1.5` | Markowitz risk-aversion weight |
| | `LAM_PENALTY` | `2.0` | Baseline soft-penalty weight for Penalty X-QAOA |
| **QAOA & Optimizer** | `P_BENCH` | `2` | Benchmark QAOA depth ($2p = 4$ parameters) |
| | `alpha` | `0.2` | CVaR lower-tail quantile ($20\%$) |
| | Mixer Gate | Native `XXPlusYYGate` | Exact two-qubit XY evolution without Trotter decomposition |
| | Classical Optimizer | SciPy `COBYLA` | Gradient-free simplex optimizer |
| | `maxiter` / `rhobeg` | `300` / `0.2` | Max function evaluations & initial trust-region radius |
| | `n_restarts` / `seed` | `10` / `42` | Multi-start count and global RNG seed |
| | Warm Start 1 (All runs) | Adiabatic Linear Ramp | $t_l = \frac{l+0.5}{p}$, $\Delta t = 0.75$, $`\beta_l = \Delta t(1-t_l)`$, $`\gamma_l = \Delta t \cdot t_l`$ |
| | Warm Start 2 (Depth sweep) | `INTERP` Interpolation | Linearly interpolates optimal angles from $(p-1)$ to $p$ layers |
| | Random Restarts | $\mathcal{U}(0, \pi)^{2p}$ | Remaining restarts sampled uniformly in $[0, \pi]$ |
| **Ideal Sampling** | Primitive | `StatevectorSampler(seed=42)` | Deterministic noiseless shot sampler |
| | `shots` | `4096` | Ideal readout shots per experiment |
| **Hardware & Noise** | Target Backend | `FakeTorino` | 133-qubit IBM Heron heavy-hex mock backend |
| | Transpiler | `generate_preset_pass_manager` | `optimization_level=3`, `seed_transpiler=42` |
| | Noisy Simulator | `AerSimulator.from_backend(FakeTorino)` | GPU-accelerated if CUDA available, automatic CPU fallback |
| | `SHOTS_NOISY` | `8192` | Noisy hardware shots (`seed_simulator=42`) |
| | Post-Selection | Exact Hamming weight $K = 3$ | Retains only feasible bitstrings; discards weight-changing errors |
| | Dynamical Decoupling | `ALAPScheduleAnalysis` + `PadDynamicalDecoupling` | Balanced `[XGate(), XGate()]` sequence; gate depth excludes `delay` |
| **Sweeps** | `lam_grid` | `[0.1, 0.35, 1.0, 2.0]` | Penalty strength sweep (`Penalty X-QAOA`, $p=2$) |
| | `p_grid` | `[1, 2, 3]` | Depth scaling sweep (`Ring-XY` Mean & CVaR, $\lambda=0$) |
| | `scale_ns` / `k_assets` | $N \in [8, 12, 16, 20]$, $K = \lfloor N/3 \rfloor$ | Heavy-hex transpilation scaling ($p=2$, native `XXPlusYY`) |
| **Walk-Forward Backtest** | Windows / Lookback / Hold | `16` windows, `126d` lookback, `21d` hold | Rolling out-of-sample rebalance with `10 bps` transaction cost (`TC`) and `32`-shot decoding |

---

## 4. Notebook Architecture (Cell-by-Cell)

1. **Section 1 — Market Data, Manifest & Classical Baselines (`0.14s`):** Downloads/caches `458` trading days of OHLCV data, logs SHA-based `mu_hash` and `sigma_hash` manifest, computes annualized $\mu$ and $\Sigma$, enumerates all $56$ feasible portfolios (`f_best = -0.63969`, `f_worst = 0.83100`), computes the Uniform-Feasible Noise Floor (`0.605`), and evaluates Exact MIQP, Swap-SA, and Classical Greedy.
2. **Section 2 — Ising Hamiltonian & Sparse Verification (`0.04s`):** Builds `portfolio_cost_hamiltonian`, verifies all $2^8$ eigenvalues via sparse diagonalization against `qubo_objective` for $\lambda = 0.35$ and $\lambda = 0.0$, and constructs `shallow_feasible_superposition` and native `XXPlusYY` `xy_mixer` (`ring` / `complete`).
3. **Section 3 — Unified QAOA Solver:** Implements normalized ansatz construction, exact discrete CVaR evaluation, linear-ramp + `INTERP` warm-started multi-start COBYLA, and deterministic bitstring evaluation.
4. **Section 4 — Head-to-Head Ideal Benchmark ($p=2$, `56.91s`):** Runs `Penalty X-QAOA`, `Ring-XY (Mean)`, `Ring-XY (CVaR)`, and `Complete-XY (CVaR)` against Exact MIQP, Swap-SA, and Classical Greedy.
5. **Section 5 — Heavy-Hex Transpilation (`FakeTorino`, `0.35s`):** Transpiles circuits with native `XXPlusYY` gates at `opt_level=3` and records 2-qubit (`CZ`) gate counts and circuit depths.
6. **Section 6 — Noisy Simulation & Symmetry Post-Selection (`14.42s`):** Runs 8,192-shot noisy `FakeTorino` simulations, applies $K=3$ Hamming-weight post-selection to `Ring-XY (Mean)` and `Ring-XY (CVaR)`, and quantifies shot overhead and lift above the Uniform-Feasible Noise Floor.
7. **Section 7 — Sweeps & Dynamical Decoupling (`59.36s`):**
  - **7A:** Penalty $\lambda$ sweep (`0.10, 0.35, 1.00, 2.00`).
  - **7B:** `INTERP` warm-started depth sweep (`p = 1, 2, 3`).
  - **7C:** `ALAP` scheduling + balanced `X-X` dynamical decoupling on `FakeTorino`.
8. **Section 8 — Walk-Forward Out-of-Sample Financial Backtest (`95.66s`):** Evaluates 16 rolling out-of-sample windows (`126d` lookback, `21d` holding period, `10 bps` transaction costs) with warm-start parameter transfer across windows, comparing `Ring-XY (Mean)` and `Ring-XY (CVaR)` against Exact MIQP, Swap-SA, Classical Greedy, and Equal-Weight (`1/N`).
9. **Section 9 — 2×2 Summary Dashboard:** Plots the noisy heavy-hex Pareto frontier, side-by-side Mean vs. CVaR post-selection recovery vs. the Uniform-Feasible Noise Floor, penalty $\lambda$ sweep, and depth scaling.
10. **Section 10 — Utility-Scale Heavy-Hex Transpilation Scaling (`2.74s`):** Benchmarks 2-qubit gate count and depth scaling across $N \in \{8, 12, 16, 20\}$ for `Penalty X-QAOA`, `Ring-XY (XXPlusYY)`, and `Complete-XY (XXPlusYY)`.

---

## 5. Complete Experimental Results & Analysis

### 5.1 Market Universe & Ground-Truth Portfolio

Computed over `458` trading days (`2025-01-02` to `2026-10-30`, `mu_hash=c6aa50e9c6513841`, `sigma_hash=880b0960c93ec2b4`):

| Ticker | Sector / Asset Class | Annualized Return | Annualized Volatility | In Optimal MIQP (`K=3`) | In Greedy (`Top-3 μ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`JNJ`** | Healthcare | **`+37.76%`** | `20.46%` | **Yes** | **Yes** |
| **`XOM`** | Energy | **`+33.71%`** | `25.57%` | **Yes** | **Yes** |
| **`NVDA`** | Semiconductors / AI | `+21.70%` | `44.60%` | No | **Yes** |
| **`GLD`** | Gold ETF | **`+20.43%`** | `25.30%` | **Yes** | No |
| **`MSFT`** | Enterprise Software | `+12.89%` | `29.27%` | No | No |
| **`META`** | Consumer Internet | `+1.74%` | `40.51%` | No | No |
| **`PG`** | Consumer Staples | `+1.53%` | `20.07%` | No | No |
| **`TLT`** | 20+ Yr Treasury ETF | `+0.56%` | `11.07%` | No | No |

- **Why Covariance Matters:** Greedy selects `{JNJ, XOM, NVDA}` (`obj = -0.52184`, `ratio = 0.920`), incurring `NVDA`'s `44.60%` volatility. Exact MIQP and Swap-SA substitute lower-volatility diversifier `GLD` (`25.30%` vol) to find the true global optimum `{JNJ, GLD, XOM}` (`(0,0,0,1,0,1,0,1)`, `obj = -0.63969`, `ratio = 1.000`), while `{NVDA, MSFT, META}` is the worst feasible portfolio (`obj = +0.83100`, `ratio = 0.000`).

---

### 5.2 Ideal Simulation & Heavy-Hex Transpilation ($N=8, K=3, p=2$)

| Method | $P(\text{feas})$ | $E[\text{ratio}]$ | $E[r \mid \text{feas}]$ | $P(\text{opt})$ | `nfev` | `FakeTorino` 2Q Gates | Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact MIQP (Optimal) | `1.000` | `1.000` | `1.000` | `1.000` | — | — | — |
| Swap-SA (Classical) | `1.000` | `1.000` | `1.000` | `1.000` | — | — | — |
| Classical Greedy (Top - $K$ $\mu$) | `1.000` | `0.920` | `0.920` | `0.000` | — | — | — |
| Penalty X-QAOA ($\lambda=2.0$) | `0.522` | `0.396` | `0.759` | `0.047` | `884` | `226` | `450` |
| **Ring-XY (Mean)** | **`1.000`** | **`0.786`** | **`0.786`** | `0.002` | `912` | `287` | `573` |
| **Ring-XY (CVaR, $\alpha=0.2$)** | **`1.000`** | `0.678` | `0.678` | `0.110` | `609` | `287` | `573` |
| Complete-XY (CVaR, $\alpha=0.2$) | `1.000` | `0.782` | `0.782` | **`0.207`** | `490` | `508` | `933` |

- **Feasibility vs. Hardware Cost:** Switching from soft-penalty X-QAOA to native `XXPlusYY` `Ring-XY` raises $P(\text{feas})$ from `0.522` to `1.000` and nearly doubles $E[\text{ratio}]$ (`0.396` -> `0.786`) for only **+27.0%** more 2-qubit gates (`226` -> `287`).
- **Complete-XY Trade-off:** `Complete-XY (CVaR)` achieves the highest $p=2$ ground-state probability (`0.207`, **11.6x** the uniform-feasible noise floor $1/56 \approx 0.0179$), but requires **+77.0%** more 2-qubit gates (`508`) and **+62.8%** greater depth (`933`) than `Ring-XY`.

---

### 5.3 Penalty Weight Sweep ($\lambda \in \{0.10, 0.35, 1.00, 2.00\}$)

| $\lambda$ | $P(\text{feas})$ | $E[\text{ratio}]$ | $E[r \mid \text{feas}]$ | $P(\text{opt})$ | `nfev` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10` | `0.500` | `0.441` | `0.881` | `0.149` | `671` |
| `0.35` | `0.721` | `0.462` | `0.642` | `0.017` | `868` |
| `1.00` | `0.706` | `0.434` | `0.614` | `0.014` | `828` |
| `2.00` | `0.522` | `0.396` | `0.759` | `0.047` | `884` |

- **The Penalty Ceiling:** Low $\lambda$ (`0.10`) preserves strong conditional portfolio quality (`0.881`) but leaks half the probability mass into infeasible states (`0.500`). Higher $\lambda$ (`0.35–1.00`) raises feasibility to `~0.71` but overwhelms the financial objective terms, dropping $E[r \mid \text{feas}]$ to `~0.61–0.64`. Across the entire sweep, $E[\text{ratio}]$ stays trapped in `[0.396, 0.462]`, demonstrating that tuning $\lambda$ alone cannot match hard-constraint XY mixers.

---

### 5.4 Depth Scaling ($p = 1 \to 3$) with `INTERP` Warm Starts

| Depth ($p$) | `Ring-XY (Mean)` $E[\text{ratio}]$ | `Ring-XY (Mean)` $P(\text{opt})$ | `Ring-XY (Mean)` `nfev` | `Ring-XY (CVaR)` $E[\text{ratio}]$ | `Ring-XY (CVaR)` $P(\text{opt})$ | `Ring-XY (CVaR)` `nfev` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `0.744` | `0.018` | `463` | `0.689` | `0.006` | `462` |
| `2` | **`0.786`** | `0.002` | `912` | `0.678` | `0.110` | `609` |
| `3` | **`0.786`** | `0.006` | `900` | `0.763` | **`0.207`** | `389` |

- **Mean vs. CVaR Divergence:**
  - `Ring-XY (Mean)` improves average portfolio quality from $p=1$ to $p=2$ (`0.744` -> **`0.786`**) and holds steady at $p=3$, spreading amplitude across high-quality near-optimal portfolios.
  - `Ring-XY (CVaR)` with `INTERP` warm starts dramatically concentrates amplitude onto the exact optimum while converging faster (`389` function evaluations at $p=3$): $P(\text{opt})$ jumps from `0.006` ($p=1$) to `0.110` ($p=2$) to **`0.207`** ($p=3$, **11.6x** uniform feasible sampling), matching $p=2$ `Complete-XY (CVaR)` (`0.207`) using only a sparse ring mixer.

---

### 5.5 Noisy `FakeTorino` Simulation & Symmetry Post-Selection

Executed on `AerSimulator.from_backend(FakeTorino)` with `8,192` shots at $p=2$ and compared against the **Uniform-Feasible Noise Floor** ($E[\text{ratio}] = 0.605$, $P(\text{opt}) = 0.0179$):

| Variant | Regime | $P(\text{feas})$ | $E[\text{ratio}]$ | Lift vs. Floor | $P(\text{opt})$ | Retained Shots / Overhead |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ring-XY (Mean)** | Ideal (Noiseless) | `1.000` | `0.786` | `+0.181` | `0.002` | — |
| | Noisy (Raw `FakeTorino`) | `0.436` | `0.320` | — | `0.006` | — |
| | **Noisy + Post-Selected ($K=3$)** | **`1.000`** | **`0.733`** (**93.3%** of ideal) | **`+0.129`** | `0.014` | `3,571 / 8,192` (`43.6%`, `2.29x`) |
| **Ring-XY (CVaR)** | Ideal (Noiseless) | `1.000` | `0.678` | `+0.073` | `0.110` | — |
| | Noisy (Raw `FakeTorino`) | `0.440` | `0.283` | — | `0.027` | — |
| | **Noisy + Post-Selected ($K=3$)** | **`1.000`** | **`0.643`** (**94.8%** of ideal) | **`+0.038`** | **`0.062`** (**3.5x** floor) | `3,605 / 8,192` (`44.0%`, `2.27x`) |

- **Beating the Depolarizing Noise Floor:** Because the XY mixer strictly conserves Hamming weight $K=3$, any single-qubit bit-flip or $T_1$ amplitude-damping error pushes the state out of the feasible subspace and is detected at readout (`~2.28x` sampling overhead). Post-selection recovers **93.3%–94.8%** of ideal $E[\text{ratio}]$, lifting `Ring-XY (Mean)` **`+0.129`** above the uniform-feasible noise floor and lifting `Ring-XY (CVaR)` ground-state probability to **`0.062`** (**3.5x** the uniform floor of `0.0179`).
- **Physical Caveat:** Hamming-weight-$K$ filtering rejects weight-changing errors ($X, Y, T_1$) but passes weight-preserving errors (paired bit-flips or coherent $ZZ$ phase errors), which accounts for the remaining `~5–7%` gap to noiseless simulation.

---

### 5.6 Dynamical Decoupling (`ALAP` + Balanced `X-X`)

| Method | DD 2Q Gates | Gate Depth (excl. `delay`) | Raw $E[\text{ratio}]$ | Post-Selected $E[\text{ratio}]$ | Post-Selected $P(\text{opt})$ | Retained % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ring-XY (Mean) | `287` | `584` | `0.265` | `0.711` | `0.019` | `37.2%` |
| Ring-XY (CVaR) | `287` | `584` | `0.242` | `0.638` | `0.055` | `37.9%` |

> **Why DD slightly lowers `AerSimulator` scores (`0.733 -> 0.711`):** `AerSimulator.from_backend(FakeTorino)` models local incoherent $T_1/T_2$ thermal relaxation and depolarizing gate errors, but does **not** simulate coherent low-frequency dephasing or spectator $ZZ$ crosstalk. Consequently, inserting `X-X` pulses adds slight 1-qubit gate error and lowers retention (`43.6% -> 37.2%`) in Aer without coherent noise to cancel, whereas on live IBM heavy-hex QPUs (e.g., `ibm_basquecountry`), DD is essential for suppressing coherent idle decoherence during deep SWAP layers.

---

### 5.7 Walk-Forward Out-of-Sample Financial Backtest

Evaluated across **16 rolling out-of-sample windows** (`126`-day estimation lookback, `21`-day holding period, `10 bps` transaction costs, `32`-shot quantum portfolio decoding, with warm-start parameter transfer across consecutive windows):

| Strategy | Cumulative Return | Annualized Return | Annualized Vol | Sharpe Ratio | Max Drawdown | Turnover | In-Sample Ratio | MIQP Match % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact MIQP | `+34.89%` | `+25.50%` | `15.06%` | `1.58` | `-11.60%` | `15.6%` | `1.000` | `100%` |
| Swap-SA (Classical) | `+34.89%` | `+25.50%` | `15.06%` | `1.58` | `-11.60%` | `15.6%` | `1.000` | `100%` |
| Classical Greedy | `+15.54%` | `+11.59%` | `17.52%` | `0.71` | `-11.60%` | `17.8%` | `0.955` | `69%` |
| **Ring-XY (Mean)** | **`+37.80%`** | **`+27.56%`** | `14.69%` | **`1.73`** | `-11.00%` | `15.6%` | `0.978` | `69%` |
| **Ring-XY (CVaR)** | **`+42.59%`** | **`+30.90%`** | `15.43%` | **`1.82`** | **`-10.69%`** | `15.6%` | **`0.993`** | **`88%`** |
| Equal-Weight (`1/N`) | `+25.87%` | `+19.08%` | `10.33%` | `1.74` | `-8.09%` | `0.0%` | — | — |

- **Out-of-Sample Financial Performance:** Both constrained QAOA variants substantially outperform Classical Greedy (`Sharpe 0.71`, `+15.54%` cum. return) and Equal-Weight (`+25.87%`). `Ring-XY (CVaR)` achieves **`+42.59%`** cumulative return (**`+30.90%`** annualized), a **`1.82` Sharpe ratio**, the shallowest active drawdown (**`-10.69%`**), a `0.993` average in-sample approximation ratio, and matches the exact MIQP portfolio in **`88%`** (`14/16`) of rebalance windows—acting as a mild out-of-sample regularizer against estimation noise in rolling $\hat{\mu}, \hat{\Sigma}$.
- **Warm-Start Parameter Transfer Speedup:** Re-using optimal angles $(\boldsymbol{\beta}^*, \boldsymbol{\gamma}^*)$ from window $t-1$ to initialize window $t$ cuts classical optimizer evaluations by **3.5x** for `Ring-XY (Mean)` (`754` -> `215.2` avg `nfev`) and **2.9x** for `Ring-XY (CVaR)` (`395` -> `138.4` avg `nfev`).

---

### 5.8 Heavy-Hex Transpilation Scaling ($N = 8 \to 20$)

Benchmarked on `FakeTorino` (`opt_level=3`, $p=2$, native `XXPlusYYGate`, $K = \lfloor N/3 \rfloor$):

| Assets ($N$) | Budget ($K$) | Penalty X-QAOA (2Q / Depth) | Ring-XY `XXPlusYY` (2Q / Depth) | Complete-XY `XXPlusYY` (2Q / Depth) |
| :---: | :---: | :---: | :---: | :---: |
| `8` | `3` | `226` / `450` | `287` / `573` | `508` / `933` |
| `12` | `4` | `538` / `791` | **`525` / `695`** | `974` / `1,043` |
| `16` | `5` | `823` / `804` | `1,035` / `1,170` | `2,229` / `2,334` |
| `20` | `6` | `1,278` / `990` | **`1,466` / `1,346`** | `2,881` / `2,056` |

- **Utility-Scale Takeaway:** Because the dense Markowitz covariance matrix $\Sigma$ already requires $\mathcal{O}(N^2)$ `ZZ` interactions in the cost layer, adding an $\mathcal{O}(N)$ native `XXPlusYY` `Ring-XY` mixer becomes asymptotically negligible: at $N=12$, `Ring-XY` actually compiles to **fewer** 2-qubit gates and lower depth than `Penalty X-QAOA` (`525` vs. `538` 2Q gates; `695` vs. `791` depth), and at $N=20$ requires only **+14.7%** more 2-qubit gates (`1,466` vs. `1,278`). In contrast, `Complete-XY`'s $\mathcal{O}(N^2)$ mixer requires a second full SWAP network per layer, reaching **`2,881` 2Q gates** and **depth `2,056`** (**1.97x** `Ring-XY`).

---

## 6. Visualizations Guide

Running `QAOA.ipynb` generates publication-ready figures covering the full experimental pipeline:

1. **2x2 Benchmark Dashboard (Section 9):**
  - **Top-Left (`ax1`):** Noisy `FakeTorino` Pareto frontier (2Q gates vs. noisy $E[\text{ratio}]$, annotated with noisy $P(\text{opt})$ and Classical Greedy reference).
  - **Top-Right (`ax2`):** Side-by-side Ideal vs. Raw Noisy vs. Post-Selected recovery for both `Ring-XY (Mean)` and `Ring-XY (CVaR)` relative to the Uniform-Feasible Noise Floor (`0.605`).
  - **Bottom-Left (`ax3`):** Penalty weight $\lambda$ sweep showing the $P(\text{feas})$ vs. $E[r \mid \text{feas}]$ trade-off and $E[\text{ratio}]$ ceiling.
  - **Bottom-Right (`ax4`):** `INTERP` warm-started depth scaling ($p = 1 \to 3$) for `Ring-XY` Mean & CVaR against Classical Greedy and noisy DD + Post-Selection references.
2. **Walk-Forward Out-of-Sample Backtest Figure (Section 8):**
  - Cumulative equity curves, drawdowns, and rolling Sharpe / parameter-transfer `nfev` convergence across all 16 out-of-sample rebalance windows.
3. **1x2 Heavy-Hex Scaling Figure (Section 10):**
  - **Left:** Transpiled 2-qubit gate count (`CZ`) vs. asset count $N \in \{8, 12, 16, 20\}$.
  - **Right:** Transpiled circuit depth vs. asset count $N \in \{8, 12, 16, 20\}$.

---

## 7. Quickstart & Reproducibility

### Option A: Google Colab (Recommended)
1. Open the notebook directly in Google Colab: [Open in Colab](https://colab.research.google.com/drive/15xzAtia1Kd71e_NSttv2yYjL7F34QeX3?usp=sharing) (T4 GPU optional; `AerSimulator` automatically falls back to CPU if GPU acceleration is unavailable).
2. Run all cells sequentially (`~3.8` minutes total wall-time). Dependencies install automatically in Cell 1, and market data is cached to `.parquet` on the first run.

### Option B: Local Environment

```bash
pip install qiskit qiskit-aer qiskit-ibm-runtime scipy matplotlib yfinance pandas pyarrow
jupyter notebook QAOA.ipynb
```

---

## 8. References, Credits & License

- **Starter Workflow Attribution:** Adapted from B. Tirado, *Combinatorial Optimization with QAOA: Max-Cut*, tutorial notebook, BasQ Qiskit Fall Fest, 2026.
- **Key Literature:**
  - E. Farhi, J. Goldstone, and S. Gutmann, *A Quantum Approximate Optimization Algorithm*, arXiv:1411.4028 (2014).
  - S. Hadfield et al., *From the Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator Ansatz*, Algorithms 12(2), 34 (2019).
  - P. Kl. Barkoutsos et al., *Improving Variational Quantum Optimization using CVaR*, Quantum 4, 256 (2020).
  - L. Zhou et al., *Quantum Approximate Optimization Algorithm: Performance, Mechanism, and Implementation on Near-Term Devices* (`INTERP` initialization), Phys. Rev. X 10, 021067 (2020).
  - N. Sachdeva et al., *Quantum Optimization Using a 127-Qubit Gate-Model IBM Quantum Computer Can Outperform Quantum Annealers for Nontrivial Binary Optimization Problems*, arXiv:2406.01743 (2024).
- **Software Stack:** Built with [Qiskit](https://www.ibm.com/quantum/qiskit), [Qiskit Aer](https://qiskit.github.io/qiskit-aer/), [SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/), and [yfinance](https://github.com/ranaroussi/yfinance).
- **License:** Code released under the **Apache License 2.0**; documentation, analysis, and figures released under **CC BY 4.0**.
- **AI Assistance Note:** AI coding and writing assistants were used selectively for boilerplate refactoring, debugging Qiskit transpiler/simulator edge cases, and polishing documentation. All problem formulation, Hamiltonian verification, experimental execution, and result interpretation were performed and validated independently by the author.
