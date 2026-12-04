# CS 2220 Final Project (PRJ-04): Multi-Node Electrical Resistor-Diode Circuit Solver

**Student:** Trần Duy Hoàng  
**Student ID:** 30210263775  
**Course:** CS 2220 (Troy University)  
**Repository:** [https://github.com/tdh30032k6-stack/cs2220-project-30210263775](https://github.com/tdh30032k6-stack/cs2220-project-30210263775)

---

## Project Overview

This project builds a numerical simulation suite from scratch in Python using NumPy, Pandas, Matplotlib, and Bokeh to analyze a multi-node electrical resistor-diode circuit. The work is organized into four core numerical workstreams plus interactive visualization and documentation:

- **Workstream A (Linear Systems and Conditioning):** Assembles a 12-node resistive network using nodal conductance matrices and current vectors. Solves the linear system with custom Gaussian elimination with partial pivoting, LU decomposition, Jacobi iteration, Gauss-Seidel iteration, and Successive Over-Relaxation (SOR). Compares well-conditioned and ill-conditioned regimes and verifies power conservation.
- **Workstream B (Nonlinear Root Finding):** Solves the Shockley diode DC load-line equation for the operating point (Q-point) across supply voltages and temperatures using Bisection, Secant, and Newton-Raphson methods. Includes a log-domain Newton-Raphson reformulation to prevent floating-point overflow when initial voltage guesses exceed $30\text{ V}$.
- **Workstream C (Polynomial Interpolation and Runge Phenomenon):** Constructs Lagrange and Newton divided-difference interpolating polynomials over $[0.1, 0.85]\text{ V}$ using uniform and Chebyshev nodes across degrees $4$, $8$, and $12$. Compares direct interpolation on $I(V)$ against log-current interpolation on $\log(I(V))$.
- **Workstream D (Numerical Differentiation and Small-Signal Taylor Analysis):** Implements forward $O(h)$ and central $O(h^2)$ finite differences to estimate diode dynamic conductance around the Q-point. Sweeps step size $h \in [10^{-13}, 10^{-1}]\text{ V}$ to observe the truncation versus round-off error U-curve and compares first-order and second-order Taylor expansions against exact nonlinear small-signal responses for $\Delta V \in [1\text{ mV}, 100\text{ mV}]$.

---

## Repository Structure

```text
cs2220-project-30210263775/
├── src/
│   ├── __init__.py
│   ├── model.py              # CircuitSystem physical model, KCL assembly, power & thermal helpers
│   ├── linear_solvers.py     # LinearSolverSuite (Gaussian elimination, LU, Jacobi, GS, SOR)
│   ├── root_finders.py       # RootFinderSuite (Bisection, Secant, raw & safe-log Newton-Raphson)
│   ├── interpolation.py      # InterpolatorSuite (Uniform/Chebyshev nodes, Lagrange, Newton DD)
│   └── differentiation.py    # DifferentiationAnalyzer (Forward/Central diff, h-sweep, Taylor 1st/2nd)
├── notebooks/
│   └── main_analysis.ipynb   # End-to-end execution notebook generating CSVs, figures, and dashboard
├── data/                     # Generated benchmark and sweep CSV tables
├── figures/                  # 300-DPI Matplotlib figures and Bokeh interactive HTML dashboard
├── report/                   # Final Word report (.docx)
├── requirements.txt
└── README.md
```

---

## Environment Setup and Execution

### 1. Install Dependencies

Install the required packages from the repository root:

```bash
pip install -r requirements.txt
```

### 2. Run the End-to-End Notebook

Open `notebooks/main_analysis.ipynb` in Jupyter or Google Colab and execute all cells from top to bottom (**Restart & Run All**). Executing the notebook reproduces all numerical benchmarks, saves CSV result tables under `data/`, exports 300-DPI figures under `figures/`, and generates the interactive Bokeh dashboard at `figures/interactive_qpoint_dashboard.html`.

---

## Key Figures and Interactive Dashboard

Once the analysis notebook runs, the following visual outputs are saved in `figures/`:

- `fig1_node_voltages_kcl.png`: 12-node voltage profile and nodal KCL current-balance residual.
- `fig2_iterative_convergence.png`: Residual norm convergence of iterative solvers in well-conditioned and ill-conditioned regimes.
- `fig3_diode_loadlines_qpoints.png`: Shockley diode $I$-$V$ characteristic curve, DC load lines, and Q-points at $300\text{ K}$.
- `fig4_root_convergence.png`: Error convergence curves for Bisection, Secant, and Newton-Raphson solvers.
- `fig5_interpolation_runge.png`: Pointwise interpolation errors for uniform versus Chebyshev nodes in raw current and log-current domains.
- `fig6_hsweep_taylor_error.png`: Finite-difference step-size $h$ error U-curve and first-order versus second-order Taylor distortion error.
- `interactive_qpoint_dashboard.html`: Interactive Bokeh explorer with sliders for $V_{\text{cc}}$, $R_s$, and temperature $T$.

---

## Final Report

The complete project report is maintained in `report/04_30210263775_Tran_Duy_Hoang_Final_Report.docx` and submitted on Canvas alongside the GitHub repository link.