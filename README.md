# Hardware-Aware Constrained QAOA for Real-Market Portfolio Optimization

**BasQ Qiskit Fall Fest 2026 — Combinatorial Optimization Challenge**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1CuTfx7dUkG0ax5oLixXbMH4c5V2HKqgd?usp=sharing)

An end-to-end empirical study of the **Quantum Approximate Optimization Algorithm (QAOA)** for budget-constrained Markowitz portfolio selection on real equity/ETF market data. This project benchmarks soft-penalty QAOA against hard-constraint XY-mixer QAOA (using both standard Expectation and Conditional Value-at-Risk objectives), evaluates compilation overhead and noisy execution on IBM's 133-qubit heavy-hex `FakeTorino` backend, applies symmetry-verification post-selection and `X-X` dynamical decoupling, and measures heavy-hex transpilation scaling up to $N = 20$ assets.

---

## Table of Contents

1. [Challenge Alignment](#1-challenge-alignment)
2. [Mathematical Formulation](#2-mathematical-formulation)
   - [2.1 Constrained Portfolio Objective & QUBO](#21-constrained-portfolio-objective--qubo)
   - [2.2 Exact QUBO-to-Ising Hamiltonian Mapping](#22-exact-qubo-to-ising-hamiltonian-mapping)
   - [2.3 Operator Normalization](#23-operator-normalization)
   - [2.4 QAOA Ansatz, Shallow Feasible Initial State & XY Mixers](#24-qaoa-ansatz-shallow-feasible-initial-state--xy-mixers)
   - [2.5 Classical Objectives: Expectation (Mean) vs. Exact CVaR](#25-classical-objectives-expectation-mean-vs-exact-cvar)
   - [2.6 Evaluation Metrics & Classical Baseline](#26-evaluation-metrics--classical-baseline)
3. [Complete Parameter & Hyperparameter Reference](#3-complete-parameter--hyperparameter-reference)
4. [Notebook Architecture (Cell-by-Cell)](#4-notebook-architecture-cell-by-cell)
5. [Complete Experimental Results & Analysis](#5-complete-experimental-results--analysis)
   - [5.1 Ideal Simulation & Heavy-Hex Transpilation ($`N=8, K=3, p=2`$)](#51-ideal-simulation--heavy-hex-transpilation-n8-k3-p2)
   - [5.2 Penalty Weight Sweep ($`\lambda \in \{0.10, 0.35, 1.00, 2.00\}`$)](#52-penalty-weight-sweep-lambda-in-010-035-100-200)
   - [5.3 Depth Scaling ($`p = 1 \to 3`$) with Layer-Wise Warm Starts](#53-depth-scaling-p--1-to-3-with-layer-wise-warm-starts)
   - [5.4 Noisy `FakeTorino` Simulation & Symmetry Post-Selection](#54-noisy-faketorino-simulation--symmetry-post-selection)
   - [5.5 Dynamical Decoupling (`ALAP` + Balanced `X-X`)](#55-dynamical-decoupling-alap--balanced-x-x)
   - [5.6 Heavy-Hex Transpilation Scaling ($`N = 8 \to 20`$)](#56-heavy-hex-transpilation-scaling-n--8-to-20)
6. [Visualizations Guide](#6-visualizations-guide)
7. [Quickstart & Reproducibility](#7-quickstart--reproducibility)
8. [References, Credits & License](#8-references-credits--license)

---

## 1. Challenge Alignment

This repository addresses all three difficulty tiers of the **BasQ Qiskit Fall Fest 2026** portfolio optimization challenge:

| Challenge Tier | Requirements | Implemented in `QAOA.ipynb` |
| :--- | :--- | :--- |
| **Beginner** | Encode portfolio + budget penalty into an Ising Hamiltonian, sweep depth $p$ and penalty $\lambda$, verify against brute force. | Real 8-asset universe, exact Ising derivation verified to $10^{-10}$ across all $2^8 = 256$ states, $\lambda \in \{0.10, 0.35, 1.00, 2.00\}$ sweep, $p \in \{1, 2, 3\}$ sweep, exact brute-force ground truth over all $\binom{8}{3} = 56$ feasible portfolios. |
| **Intermediate** | Commit to a strategy, justify against a classical baseline, use constraint-preserving mixers, better initialization, or improved objectives. | Classical Greedy (Top-$K$ return) baseline; depth-3 $K$-CNOT feasible initial state; `Ring-XY` vs. `Complete-XY` constraint-preserving mixers; Mean vs. exact $\text{CVaR}_{\alpha=0.2}$; operator-normalized $H_C$; adiabatic linear-ramp & layer-wise warm starts. |
| **Advanced / Hardware** | Confront heavy-hex connectivity, SWAP overhead, noise mitigation (dynamical decoupling, post-selection), and scaling toward utility scale. | `FakeTorino` (133-qubit IBM Heron) `opt_level=3` transpilation Pareto frontier; noisy 8,192-shot simulation; exact $K=3$ Hamming-weight post-selection; `ALAP` `X-X` dynamical decoupling; heavy-hex 2Q-gate & depth scaling across $N \in \{8, 12, 16, 20\}$. |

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

> **Exact Verification:** `verify_hamiltonian()` asserts $`|\text{diag}(H_C)_{x} + E_0 - f_{\text{QUBO}}(x; \lambda)| < 10^{-10}`$ across all $2^8 = 256$ computational basis states for both $\lambda = 0.35$ and $\lambda = 0.0$.

---

### 2.3 Operator Normalization

As $\lambda$ varies from $0.0$ to $2.0$, the spectral norm of $H_C$ changes by an order of magnitude, which destabilizes fixed optimizer step sizes. Inside `build_ansatz`, we pass a normalized cost operator to the circuit:

$$
H_C^{\text{scaled}} = \frac{H_C}{\max_k |c_k|}
$$

so that the variational angle $\gamma$ remains $\mathcal{O}(1)$ across all $\lambda$ values, while classical energy and CVaR evaluations always use the **unscaled** $H_C + E_0$.

---

### 2.4 QAOA Ansatz, Shallow Feasible Initial State & XY Mixers

A depth-$p$ QAOA circuit prepares the trial state:

$$
|\psi(\boldsymbol{\beta}, \boldsymbol{\gamma})\rangle = \prod_{l=1}^{p} \left( e^{-i \beta_l H_M} e^{-i \gamma_l H_C^{\text{scaled}}} \right) |\psi_0\rangle
$$

#### Variant 1: Soft-Penalty X-QAOA
- **Initial state:** $`|\psi_0\rangle = |+\rangle^{\otimes N}`$ (uniform superposition over all $2^N$ states).
- **Mixer:** $`H_M = \sum_{i=0}^{N-1} X_i`$ (standard transverse-field mixer; does not conserve Hamming weight).

#### Variants 2 & 3: Hard-Constraint XY-QAOA (`Ring-XY` and `Complete-XY`)
- **Shallow $K$-CNOT Feasible Initial State (Depth 3):** Instead of an $\mathcal{O}(NK)$-gate Dicke state, for $2K \le N$ we prepare a product of $K$ disjoint symmetric Bell pairs on qubit pairs $(2m, 2m+1)$ using `H(2m) -> CNOT(2m, 2m+1) -> X(2m+1)`:

$$
|\psi_0\rangle = \bigotimes_{m=0}^{K-1} \left(\frac{|01\rangle + |10\rangle}{\sqrt{2}}\right)_{2m, 2m+1} \otimes |0\rangle^{\otimes (N - 2K)}
$$

  Every basis state in $|\psi_0\rangle$ has exact Hamming weight $K$ (one excitation per pair), requiring only $K$ CNOTs and constant circuit depth $3$, while sitting in the $+1$ eigenstate of each pair's XY term.

- **Constraint-Preserving XY Mixer:**

$$
H_M^{\text{XY}}(E) = \sum_{(i,j) \in E} \frac{1}{2}\left(X_i X_j + Y_i Y_j\right)
$$

  Because $`\left[X_i X_j + Y_i Y_j, \; Z_i + Z_j\right] = 0`$, the XY mixer commutes with the total Hamming-weight operator $`\hat{N} = \sum_{i=0}^{N-1} \frac{I - Z_i}{2}`$. Under noiseless evolution, $P(\text{feas}) = 1.000$ identically for all angles $(\boldsymbol{\beta}, \boldsymbol{\gamma})$.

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
  \mathrm{CVaR}_{\alpha}(\boldsymbol{\beta}, \boldsymbol{\gamma}) = \frac{1}{\alpha}\left(\sum_{k=1}^{k^{*}-1} p_{(k)} E_{(k)} + \left(\alpha - \sum_{k=1}^{k^{*}-1} p_{(k)}\right) E_{(k^{*})}\right)
  $$

---

### 2.6 Evaluation Metrics & Classical Baseline

Let $`f_{\text{best}} = \min_{x: \sum x = K} f(x)`$ and $`f_{\text{worst}} = \max_{x: \sum x = K} f(x)`$ be the exact brute-force best and worst feasible portfolio energies, with optimal portfolio $x^*$.

- **Normalized Approximation Ratio of a bitstring $x$:**

```math
r(x) = \begin{cases} \frac{f_{\text{worst}} - f(x)}{f_{\text{worst}} - f_{\text{best}}} \in [0, 1], & \text{if } \sum_{i=1}^N x_i = K \\ 0, & \text{otherwise} \end{cases}
```

- **Feasibility Probability:** $`P(\text{feas}) = \sum_{x: \sum x = K} \hat{p}(x)`$
- **Expected Approximation Ratio:** $`E[\text{ratio}] = \sum_{x} \hat{p}(x) \, r(x)`$
- **Conditional Approximation Ratio:** $`E[r \mid \text{feas}] = \dfrac{E[\text{ratio}]}{P(\text{feas})}`$
- **Ground-State Probability:** $`P(\text{opt}) = \hat{p}(x^*)`$
- **Classical Greedy Baseline:** Selects the $K=3$ assets with the highest individual annualized expected returns $\mu_i$ (ignoring covariance $\Sigma$). Achieves $E[\text{ratio}] = 0.920$ and $P(\text{opt}) = 0.000$.

---

## 3. Complete Parameter & Hyperparameter Reference

| Category | Parameter | Value | Description |
| :--- | :--- | :--- | :--- |
| **Market Data** | `tickers` | `["NVDA", "MSFT", "META", "JNJ", "PG", "GLD", "TLT", "XOM"]` | 8-asset multi-sector equity, gold, bond, and energy universe |
| | `START_DATE` / `END_DATE` | `2025-01-01` to `2026-11-01` | Fixed historical window (`yfinance`, `auto_adjust=True`) |
| | `TRADING_DAYS` | `252` | Annualization factor for daily log returns ($\mu, \Sigma$) |
| | Local Cache | `prices_NVDA_..._2026-11-01.parquet` | Deterministic local `.parquet` cache |
| **Problem** | `N` | `8` | Number of assets / qubits ($2^8 = 256$ states) |
| | `K` | `3` | Exact cardinality budget ($\binom{8}{3} = 56$ feasible states, $21.9\%$) |
| | `q` | `1.5` | Markowitz risk-aversion weight |
| | `LAM_PENALTY` | `2.0` | Baseline soft-penalty weight for Penalty X-QAOA |
| **QAOA & Optimizer** | `P_BENCH` | `2` | Benchmark QAOA depth ($2p = 4$ parameters) |
| | `alpha` | `0.2` | CVaR lower-tail quantile ($20\%$) |
| | `ansatz.decompose` | `reps=2` | Circuit decomposition depth before simulation |
| | Classical Optimizer | SciPy `COBYLA` | Gradient-free simplex optimizer |
| | `maxiter` / `rhobeg` | `300` / `0.2` | Max function evaluations & initial trust-region radius |
| | `n_restarts` / `seed` | `10` / `42` | Multi-start count and global RNG seed |
| | Warm Start 1 (All runs) | Adiabatic Linear Ramp | $t_l = \frac{l+0.5}{p}$, $\Delta t = 0.75$, $`\beta_l = \Delta t(1-t_l)`$, $`\gamma_l = \Delta t \cdot t_l`$ |
| | Warm Start 2 (Depth sweep) | Layer-Wise Padding | Pads $(p-1)$ optimum with $`(\beta_p = 0, \gamma_p = 0)`$ |
| | Random Restarts | $\mathcal{U}(0, \pi)^{2p}$ | Remaining restarts sampled uniformly in $[0, \pi]$ |
| **Ideal Sampling** | Primitive | `StatevectorSampler(seed=42)` | Deterministic noiseless shot sampler |
| | `shots` | `4096` | Ideal readout shots per experiment |
| **Hardware & Noise** | Target Backend | `FakeTorino` | 133-qubit IBM Heron heavy-hex mock backend |
| | Transpiler | `generate_preset_pass_manager` | `optimization_level=3`, `seed_transpiler=42` |
| | Noisy Simulator | `AerSimulator.from_backend(FakeTorino)` | GPU-accelerated if CUDA available, automatic CPU fallback |
| | `SHOTS_NOISY` | `8192` | Noisy hardware shots (`seed_simulator=42`) |
| | Post-Selection | Exact Hamming weight $K = 3$ | Retains only feasible bitstrings; discards bit-flip errors |
| | Dynamical Decoupling | `ALAPScheduleAnalysis` + `PadDynamicalDecoupling` | Balanced `[XGate(), XGate()]` sequence; gate depth excludes `delay` |
| **Sweeps** | `lam_grid` | `[0.1, 0.35, 1.0, 2.0]` | Penalty strength sweep (`Penalty X-QAOA`, $p=2$) |
| | `p_grid` | `[1, 2, 3]` | Depth scaling sweep (`Ring-XY` Mean & CVaR, $\lambda=0$) |
| | `scale_ns` / `k_assets` | $N \in [8, 12, 16, 20]$, $K = \lfloor N/3 \rfloor$ | Heavy-hex transpilation scaling ($p=2$, unbound circuits, synthetic PD $\Sigma_N = A A^\top + 0.05 I$) |

---

## 4. Notebook Architecture (Cell-by-Cell)

1. **Section 1 — Market Data & Ground Truth:** Downloads/caches OHLCV data, computes annualized $\mu$ and $\Sigma$, verifies symmetry and positive definiteness, enumerates all $56$ feasible portfolios by brute force, and computes the Classical Greedy baseline.
2. **Section 2 — Ising Hamiltonian & Constraint Operators:** Builds `portfolio_cost_hamiltonian`, verifies all $2^8$ eigenvalues against `qubo_objective`, and constructs `shallow_feasible_superposition` and `xy_mixer` (`ring` / `complete`).
3. **Section 3 — Unified QAOA Solver:** Implements normalized ansatz construction, exact discrete CVaR evaluation, linear-ramp + layer-wise warm-started multi-start COBYLA, and deterministic bitstring evaluation.
4. **Section 4 — Head-to-Head Ideal Benchmark ($p=2$):** Runs `Penalty X-QAOA`, `Ring-XY (Mean)`, `Ring-XY (CVaR)`, and `Complete-XY (CVaR)` against Classical Greedy.
5. **Section 5 — Heavy-Hex Transpilation (`FakeTorino`):** Transpiles bound circuits at `opt_level=3` and records 2-qubit (`CZ`/`ECR`/`CX`) gate counts and circuit depths.
6. **Section 6 — Noisy Simulation & Symmetry Post-Selection:** Runs 8,192-shot noisy `FakeTorino` simulations once per method, caches counts, and applies $K=3$ Hamming-weight post-selection to `Ring-XY (Mean)` and `Ring-XY (CVaR)`.
7. **Section 7 — Sweeps & Dynamical Decoupling:**
   - **7A:** Penalty $\lambda$ sweep (`0.10, 0.35, 1.00, 2.00`).
   - **7B:** Layer-wise warm-started depth sweep (`p = 1, 2, 3`).
   - **7C:** `ALAP` scheduling + balanced `X-X` dynamical decoupling on `FakeTorino`.
8. **Section 8 — 2×2 Summary Dashboard:** Plots the noisy heavy-hex Pareto frontier, side-by-side Mean vs. CVaR post-selection recovery, penalty $\lambda$ sweep, and depth scaling.
9. **Section 9 — Utility-Scale Heavy-Hex Transpilation Scaling:** Benchmarks 2-qubit gate count and depth scaling across $N \in \{8, 12, 16, 20\}$ for `Penalty X-QAOA`, `Ring-XY`, and `Complete-XY`.

---

## 5. Complete Experimental Results & Analysis

### 5.1 Ideal Simulation & Heavy-Hex Transpilation ($N=8, K=3, p=2$)

| Method | $P(\text{feas})$ | $E[\text{ratio}]$ | $E[r \mid \text{feas}]$ | $P(\text{opt})$ | `FakeTorino` 2Q Gates | Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical Greedy (Top-$K$ $\mu$) | `1.000` | `0.920` | `0.920` | `0.000` | — | — |
| Penalty X-QAOA ($\lambda=2.0$) | `0.533` | `0.406` | `0.761` | `0.048` | `218` | `377` |
| **Ring-XY (Mean)** | **`1.000`** | **`0.776`** | **`0.776`** | `0.008` | `273` | `493` |
| **Ring-XY (CVaR, $\alpha=0.2$)** | **`1.000`** | `0.727` | `0.727` | `0.051` | `273` | `494` |
| Complete-XY (CVaR, $\alpha=0.2$) | `1.000` | `0.734` | `0.734` | **`0.201`** | `439` | `804` |

- **Feasibility vs. Hardware Cost:** Switching from soft-penalty X-QAOA to `Ring-XY` raises $P(\text{feas})$ from `0.533` to `1.000` and nearly doubles $E[\text{ratio}]$ (`0.406` $\to$ `0.776`) for only **+25.2%** more 2-qubit gates (`218` $\to$ `273`).
- **Complete-XY Trade-off:** `Complete-XY (CVaR)` achieves the highest $p=2$ ground-state probability (`0.201`, **11.3×** uniform feasible sampling $1/56 \approx 0.0179$), but requires **+60.8%** more 2-qubit gates (`439`) and **+62.8%** greater depth (`804`) than `Ring-XY`.

---

### 5.2 Penalty Weight Sweep ($\lambda \in \{0.10, 0.35, 1.00, 2.00\}$)

| $\lambda$ | $P(\text{feas})$ | $E[\text{ratio}]$ | $E[r \mid \text{feas}]$ | $P(\text{opt})$ |
| :---: | :---: | :---: | :---: | :---: |
| `0.10` | `0.500` | `0.441` | `0.882` | `0.149` |
| `0.35` | `0.721` | `0.462` | `0.641` | `0.017` |
| `1.00` | `0.706` | `0.433` | `0.614` | `0.014` |
| `2.00` | `0.533` | `0.406` | `0.761` | `0.048` |

- **The Penalty Ceiling:** Low $\lambda$ (`0.10`) preserves good conditional portfolio quality (`0.882`) but leaks half the probability mass into infeasible states (`0.500`). Higher $\lambda$ (`0.35–1.00`) raises feasibility to `~0.71` but overwhelms the financial objective terms, dropping $E[r \mid \text{feas}]$ to `~0.61–0.64`. Across the entire sweep, $E[\text{ratio}]$ stays trapped in `[0.406, 0.462]`, demonstrating that tuning $\lambda$ alone cannot match hard-constraint XY mixers.

---

### 5.3 Depth Scaling ($p = 1 \to 3$) with Layer-Wise Warm Starts

| Depth ($p$) | `Ring-XY (Mean)` $E[\text{ratio}]$ | `Ring-XY (Mean)` $P(\text{opt})$ | `Ring-XY (CVaR)` $E[\text{ratio}]$ | `Ring-XY (CVaR)` $P(\text{opt})$ |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `0.738` | `0.052` | `0.673` | `0.021` |
| `2` | `0.776` | `0.008` | `0.727` | `0.051` |
| `3` | **`0.877`** | `0.008` | `0.700` | **`0.209`** |

- **Mean vs. CVaR Divergence:**
  - `Ring-XY (Mean)` improves monotonically in average portfolio quality (`0.738` $\to$ `0.776` $\to$ **`0.877`**), approaching the Classical Greedy baseline (`0.920`).
  - `Ring-XY (CVaR)` aggressively concentrates amplitude onto the exact optimum: $P(\text{opt})$ grows **10×** from $p=1$ to $p=3$ (`0.021` $\to$ `0.051` $\to$ **`0.209`**, **11.7×** uniform feasible sampling), matching $p=2$ `Complete-XY (CVaR)` (`0.201`) using only a sparse ring mixer. The slight drop in `CVaR` $E[\text{ratio}]$ at $p=3$ (`0.727` $\to$ `0.700`) is expected behavior: $\text{CVaR}_{0.2}$ ignores the upper $80\%$ energy tail in order to maximize lower-tail ground-state concentration.

---

### 5.4 Noisy `FakeTorino` Simulation & Symmetry Post-Selection

Executed on `AerSimulator.from_backend(FakeTorino)` with `8,192` shots at $p=2$:

| Variant | Regime | $P(\text{feas})$ | $E[\text{ratio}]$ | $P(\text{opt})$ | Retained Shots |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ring-XY (Mean)** | Ideal (Noiseless) | `1.000` | `0.776` | `0.008` | — |
| | Noisy (Raw `FakeTorino`) | `0.453` | `0.321` | `0.003` | — |
| | **Noisy + Post-Selected ($K=3$)** | **`1.000`** | **`0.707`** (**91.1%** of ideal) | **`0.007`** | `3,713 / 8,192` (`45.3%`) |
| **Ring-XY (CVaR)** | Ideal (Noiseless) | `1.000` | `0.727` | `0.051` | — |
| | Noisy (Raw `FakeTorino`) | `0.448` | `0.306` | `0.016` | — |
| | **Noisy + Post-Selected ($K=3$)** | **`1.000`** | **`0.682`** (**93.8%** of ideal) | **`0.035`** (**68.6%** of ideal) | `3,674 / 8,192` (`44.8%`) |

- **Zero-Circuit-Overhead Error Mitigation:** Because the XY mixer strictly conserves Hamming weight $K=3$, any single-qubit bit-flip or $T_1$ amplitude-damping error pushes the state out of the feasible subspace and is detected at readout. Filtering to $\sum x_i = 3$ retains `~45%` of shots and recovers **91–94%** of ideal $E[\text{ratio}]$ with zero extra gates.

---

### 5.5 Dynamical Decoupling (`ALAP` + Balanced `X-X`)

| Method | DD 2Q Gates | Gate Depth (excl. `delay`) | Raw $E[\text{ratio}]$ | Post-Selected $E[\text{ratio}]$ | Post-Selected $P(\text{opt})$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ring-XY (Mean) | `273` | `500` | `0.271` | `0.686` | `0.016` |
| Ring-XY (CVaR) | `273` | `499` | `0.261` | `0.666` | `0.027` |

> **Why DD slightly lowers `AerSimulator` scores (`0.707 -> 0.686`):** `AerSimulator.from_backend(FakeTorino)` models local incoherent $`T_1/T_2`$ thermal relaxation and depolarizing gate errors, but does **not** simulate coherent low-frequency dephasing or spectator $ZZ$ crosstalk. Consequently, inserting `X-X` pulses adds slight 1-qubit gate error in Aer without coherent noise to cancel, whereas on live IBM heavy-hex QPUs (e.g., `ibm_basquecountry`), DD is essential for suppressing coherent idle decoherence during deep SWAP layers.

---

### 5.6 Heavy-Hex Transpilation Scaling ($N = 8 \to 20$)

Benchmarked on `FakeTorino` (`opt_level=3`, $p=2$, **unbound parameterized circuits**, $K = \lfloor N/3 \rfloor$):

| Assets ($N$) | Budget ($K$) | Penalty X-QAOA (2Q / Depth) | Ring-XY QAOA (2Q / Depth) | Complete-XY QAOA (2Q / Depth) |
| :---: | :---: | :---: | :---: | :---: |
| `8` | `2` | `226` / `450` | `338` / `655` | `552` / `1,003` |
| `12` | `4` | `538` / `791` | `560` / `780` | `1,318` / `1,720` |
| `16` | `5` | `823` / `804` | `975` / `1,119` | `2,178` / `1,972` |
| `20` | `6` | `1,278` / `990` | **`1,455` / `1,356`** | `3,778` / `3,505` |

- **Utility-Scale Takeaway:** Because the dense Markowitz covariance matrix $\Sigma$ already requires $\mathcal{O}(N^2)$ `ZZ` interactions in the cost layer, adding an $\mathcal{O}(N)$ `Ring-XY` mixer becomes asymptotically negligible: at $N=20$, `Ring-XY` uses only **+13.8%** more 2-qubit gates than `Penalty X-QAOA` (`1,455` vs. `1,278`). In contrast, `Complete-XY`'s $\mathcal{O}(N^2)$ mixer requires a second full SWAP network per layer, exploding to **`3,778` 2Q gates** and **depth `3,505`** (**2.60×** `Ring-XY`).

*(Note: $N=8$ gate counts in Section 9 are slightly higher than Section 5 because Section 9 transpiles unbound symbolic circuits with $K=2$, whereas Section 5 transpiles bound concrete-angle circuits with $K=3$ where `opt_level=3` can fold small-angle rotations.)*

---

## 6. Visualizations Guide

Running `QAOA.ipynb` generates two publication-ready figures:

1. **2×2 Benchmark Dashboard (Section 8):**
   - **Top-Left (`ax1`):** Noisy `FakeTorino` Pareto frontier (2Q gates vs. noisy $E[\text{ratio}]$, annotated with noisy $P(\text{opt})$ and Classical Greedy reference).
   - **Top-Right (`ax2`):** Side-by-side Ideal vs. Raw Noisy vs. Post-Selected recovery for both `Ring-XY (Mean)` and `Ring-XY (CVaR)` across $E[\text{ratio}]$ and $P(\text{opt})$.
   - **Bottom-Left (`ax3`):** Penalty weight $\lambda$ sweep showing the $P(\text{feas})$ vs. $E[r \mid \text{feas}]$ trade-off and $E[\text{ratio}]$ ceiling.
   - **Bottom-Right (`ax4`):** Depth scaling ($p = 1 \to 3$) for `Ring-XY` Mean & CVaR against Classical Greedy and noisy DD + Post-Selection references.
2. **1×2 Heavy-Hex Scaling Figure (Section 9):**
   - **Left:** Transpiled 2-qubit gate count (`CZ`/`ECR`) vs. asset count $N \in \{8, 12, 16, 20\}$.
   - **Right:** Transpiled circuit depth vs. asset count $N \in \{8, 12, 16, 20\}$.

---

## 7. Quickstart & Reproducibility

### Option A: Google Colab (Recommended)
1. Open the notebook directly in Google Colab: [Open in Colab](https://colab.research.google.com/drive/1CuTfx7dUkG0ax5oLixXbMH4c5V2HKqgd?usp=sharing) (T4 GPU optional; `AerSimulator` automatically falls back to CPU if GPU acceleration is unavailable).
2. Run all cells sequentially. Dependencies install automatically in Cell 1, and market data is cached to `.parquet` on the first run.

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
  - N. Sachdeva et al., *Quantum Optimization Using a 127-Qubit Gate-Model IBM Quantum Computer Can Outperform Quantum Annealers for Nontrivial Binary Optimization Problems*, arXiv:2406.01743 (2024).
- **Software Stack:** Built with [Qiskit](https://www.ibm.com/quantum/qiskit), [Qiskit Aer](https://qiskit.github.io/qiskit-aer/), [SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/), and [yfinance](https://github.com/ranaroussi/yfinance).
- **License:** Code released under the **Apache License 2.0**; documentation, analysis, and figures released under **CC BY 4.0**.
- **AI Assistance Note:** AI coding and writing assistants were used selectively for boilerplate refactoring, debugging Qiskit transpiler/simulator edge cases, and polishing documentation. All problem formulation, Hamiltonian verification, experimental execution, and result interpretation were performed and validated independently by the author.
