import numpy as np
import pandas as pd


class InterpolatorSuite:
    """
    Polynomial interpolation and Runge phenomenon analysis for diode I-V curves
    over V in [0.1, 0.85] V using Lagrange and Newton divided differences.
    """

    @staticmethod
    def uniform_nodes(a: float, b: float, n_points: int) -> np.ndarray:
        """Generate n_points equally spaced nodes on [a, b]."""
        return np.linspace(a, b, n_points)

    @staticmethod
    def chebyshev_nodes(a: float, b: float, n_points: int) -> np.ndarray:
        """
        Generate n_points Chebyshev-Gauss-Lobatto / Gauss nodes mapped to [a, b]:
            x_k = 0.5*(a+b) + 0.5*(b-a)*cos((2k+1)*pi / (2*n_points)), k=0..n_points-1
        """
        k = np.arange(n_points)
        nodes_unit = np.cos((2.0 * k + 1.0) * np.pi / (2.0 * n_points))
        return np.sort(0.5 * (a + b) + 0.5 * (b - a) * nodes_unit)

    @staticmethod
    def lagrange_eval(x_nodes: np.ndarray, y_nodes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
        """Evaluate Lagrange interpolating polynomial at x_eval from scratch."""
        x_eval = np.asarray(x_eval, dtype=float)
        x_nodes = np.asarray(x_nodes, dtype=float)
        y_nodes = np.asarray(y_nodes, dtype=float)
        m = len(x_nodes)
        result = np.zeros_like(x_eval, dtype=float)

        for i in range(m):
            basis = np.ones_like(x_eval, dtype=float)
            for j in range(m):
                if i != j:
                    basis *= (x_eval - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
            result += y_nodes[i] * basis

        return result

    @staticmethod
    def newton_divided_diff_table(x_nodes: np.ndarray, y_nodes: np.ndarray) -> np.ndarray:
        """Compute Newton divided-difference table; first row gives coefficients."""
        n = len(x_nodes)
        table = np.zeros((n, n), dtype=float)
        table[:, 0] = y_nodes.astype(float)

        for j in range(1, n):
            for i in range(n - j):
                table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / (x_nodes[i + j] - x_nodes[i])

        return table

    def newton_eval(self, x_nodes: np.ndarray, y_nodes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
        """Evaluate Newton interpolating polynomial using nested Horner-like form."""
        x_eval = np.asarray(x_eval, dtype=float)
        x_nodes = np.asarray(x_nodes, dtype=float)
        table = self.newton_divided_diff_table(x_nodes, y_nodes)
        coef = table[0, :]

        n = len(coef)
        poly = np.full_like(x_eval, coef[-1], dtype=float)
        for k in range(n - 2, -1, -1):
            poly = poly * (x_eval - x_nodes[k]) + coef[k]

        return poly

    def compare_schemes(self, circuit_sys, degrees=(4, 8, 12), T: float = 300.0,
                        v_min: float = 0.1, v_max: float = 0.85) -> pd.DataFrame:
        """
        Compare Uniform vs Chebyshev nodes and linear I(V) vs log(I(V)) interpolation
        across polynomial degrees (where degree d uses d+1 nodes).
        """
        v_dense = np.linspace(v_min, v_max, 1000)
        i_true = circuit_sys.diode_current(v_dense, T=T)
        log_i_true = np.log(i_true)

        rows = []
        for deg in degrees:
            n_pts = deg + 1
            for node_type in ["Uniform", "Chebyshev"]:
                if node_type == "Uniform":
                    v_nodes = self.uniform_nodes(v_min, v_max, n_pts)
                else:
                    v_nodes = self.chebyshev_nodes(v_min, v_max, n_pts)

                i_nodes = circuit_sys.diode_current(v_nodes, T=T)
                log_i_nodes = np.log(i_nodes)

                i_pred_lin = self.lagrange_eval(v_nodes, i_nodes, v_dense)
                max_err_lin = float(np.max(np.abs(i_true - i_pred_lin)))
                rms_err_lin = float(np.sqrt(np.mean((i_true - i_pred_lin) ** 2)))

                log_pred_newton = self.newton_eval(v_nodes, log_i_nodes, v_dense)
                i_pred_log = np.exp(log_pred_newton)
                max_err_log = float(np.max(np.abs(i_true - i_pred_log)))
                rms_err_log = float(np.sqrt(np.mean((i_true - i_pred_log) ** 2)))
                log_max_err = float(np.max(np.abs(log_i_true - log_pred_newton)))

                rows.append({
                    "degree": deg,
                    "nodes": n_pts,
                    "sampling": node_type,
                    "max_err_raw_I_A": max_err_lin,
                    "rms_err_raw_I_A": rms_err_lin,
                    "max_err_log_I_A": max_err_log,
                    "rms_err_log_I_A": rms_err_log,
                    "max_err_log_domain": log_max_err,
                })

        return pd.DataFrame(rows)