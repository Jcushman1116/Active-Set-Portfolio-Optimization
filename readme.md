# Active-Set Quadratic Programming for Long-Only Mean–Variance Optimization Under Single-Factor Covariance Models

**Author:** Jonathan Cushman  
**Affiliation:** Department of Mathematics, Florida State University  

## Overview

This project implements and validates a primal active-set quadratic programming (QP) solver from scratch in Python for long-only mean–variance portfolio optimization in the high-dimensional, low-sample-size ($p > n$) regime. The solver is evaluated across three single-factor covariance models—**Simple Factor**, **PCA Factor**, and **James–Stein Estimator (JSE) shrinkage**—using weekly return data for the $p = 100$ largest S&P 500 constituents over a $n = 26$-week window (May 26 – November 28, 2025), benchmarked against `SPY`.

## Mathematical Formulation

Given a positive semi-definite covariance matrix $\Sigma \in \mathbb{R}^{p \times p}$, expected excess return vector $\mu \in \mathbb{R}^p$, and target excess return $f \in \mathbb{R}$, we solve:

$$
\begin{aligned}
\min_{w \in \mathbb{R}^p} \quad & \frac{1}{2} w^\top \Sigma w \\
\text{subject to} \quad & e^\top w = 1, \\
& \mu^\top w = f \quad (\text{omitted in GMV mode}), \\
& w_i \ge 0, \quad i = 1, \ldots, p,
\end{aligned}
$$

where $e = (1, \ldots, 1)^\top$ is the vector of ones and the covariance matrix follows a single-factor structure $V = \sigma_f^2 \beta \beta^\top + \Delta$.

## Methodology

* **Primal Active-Set QP Solver (`active_set_qp`)**: Implements Algorithm 16.3 of Nocedal & Wright (2006). At each iteration, the solver maintains a working set $A_k$ of active non-negativity constraints ($w_i = 0$), solves the equality-constrained KKT saddle-point system on the free variables $F_k$, moves along the feasible step $\alpha_k \in [0, 1]$ using the primal blocking ratio test, and drops at most one constraint per step via Dantzig's most-negative-multiplier rule when $p_k = 0$.
* **Analytical Feasible Initialization (`feasible_start`)**: Replaces a general Phase I linear program with a problem-specific closed-form initializer:
  * **GMV Mode (`target=None`)**: Equal-weight interior point $w_0 = e / p$ with empty active set $A_0 = \emptyset$.
  * **Target-Return Mode**: Exploits the Fundamental Theorem of Linear Programming (2 equality constraints imply a basic feasible solution exists with at most 2 non-zero weights) and selects the pair $(i, j)$ satisfying $\mu_j \le f \le \mu_i$ that maximizes $\min(w_i, w_j)$ for numerical conditioning.
* **Analytical GMV Validation (`analytical_long_only_gmv`)**: Verifies numerical GMV solutions against the closed-form $R_i$ cutoff algorithm of Gunther, Kercheval, & Sowunmi (2025).
* **Single-Factor Covariance Estimators**:
  * **Simple Factor**: Market-proxy single-factor model.
  * **PCA Factor**: Leading eigenvector single-factor decomposition.
  * **JSE Factor**: James–Stein shrinkage applied to the leading eigenvector ($c_{\text{JSE}} = 0.7598$; Goldberg & Kercheval, 2023).

## Key Results

### 1. Synthetic Validation
* **3-Asset Toy Test** ($V = I_3$, $\mu = [0.05, 0.10, 0.15]^\top$, $f = 0.10$): Converged in **3 iterations** to $w^* = [1/3, 1/3, 1/3]^\top$ with variance $1/3$.
* **Synthetic $100 \times 100$ Single-Factor GMV Test**: Converged in **88 iterations** with $k = 14/100$ active stocks, variance $0.0006453130$, exact active-set agreement, and $\|w_{\text{QP}} - w_{R_i}\|_\infty = 1.61 \times 10^{-15}$.

### 2. Empirical Long-Only GMV Comparison ($p = 100$, $n = 26$ Weeks)

| Model | Max Diff vs. $R_i$ | Active Weights | Ann. Var | Ann. Std | Exp. Excess Ret. | Sharpe | Avg. Beta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Simple Factor** | `2.08e-16` | 40 / 100 | 0.001345 | 0.0367 | 0.0665 | 1.8131 | 1.5687 |
| **PCA Factor** | `2.57e-16` | 65 / 100 | 0.001740 | 0.0417 | 0.1290 | 3.0917 | 1.2350 |
| **JSE Factor** | `4.16e-17` | 50 / 100 | 0.002814 | 0.0530 | 0.1223 | 2.3051 | 1.3855 |
| **SPY (Benchmark)** | — | 500 (Idx) | 0.013049 | 0.1142 | 0.2771 | 2.4254 | 1.0000 |

### 3. Long-Only Tangency (Max Sharpe) Portfolios

| Model | Max Sharpe | Ann. Return | Ann. Std | Active Stocks |
| :--- | :---: | :---: | :---: | :---: |
| **Simple Factor** | 9.1872 | 0.6589 | 0.0717 | 25 / 100 |
| **PCA Factor** | 10.7128 | 0.7977 | 0.0745 | 30 / 100 |
| **JSE Factor** | 9.2415 | 0.8893 | 0.0962 | 21 / 100 |

*Note: All tangency metrics reflect in-sample estimates over a 26-week window using sample mean excess returns.*

## Requirements

* Python 3.9+
* `numpy`
* `pandas`
* `matplotlib`
* `yfinance`
* `requests`

## Running the Project

1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib yfinance requests
   ```
2. Open and run the project notebook (requires an internet connection to fetch S&P 500 constituents from Wikipedia and weekly price data via `yfinance`).

## Future Work

* Rolling out-of-sample backtesting with transaction costs and turnover limits.
* Pairing covariance shrinkage with expected-return shrinkage estimators.
* Benchmarking runtime and active-set sparsity against interior-point and sparse-factor solvers at larger $p$.

## References

1. Gunther, N., Kercheval, A., & Sowunmi, O. (2025). *Understanding the Long-Only Minimum Variance Portfolio*.
2. Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer Series in Operations Research and Financial Engineering.
3. Goldberg, L. R., & Kercheval, A. N. (2023). James–Stein for the leading eigenvector. *Proceedings of the National Academy of Sciences*, 120(2).
4. Markowitz, H. (1956). The optimization of a quadratic function subject to linear constraints. *Naval Research Logistics Quarterly*, 3(1–2), 111–133.
5. Grinold, R. C., & Kahn, R. N. *Active Portfolio Management: A Quantitative Approach for Providing Superior Returns and Controlling Risk* (2nd ed.).
