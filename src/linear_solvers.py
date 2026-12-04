import time
import numpy as np


class LinearSolverSuite:
    """
    Custom linear system solvers for A * x = b implemented from scratch
    using NumPy arrays (no scipy.linalg or numpy.linalg.solve used internally).
    """

    def __init__(self, tol: float = 1e-10, max_iter: int = 10000):
        self.tol = tol
        self.max_iter = max_iter

    def gaussian_elimination_pivoting(self, A: np.ndarray, b: np.ndarray) -> dict:
        """Direct solver: Gaussian elimination with partial row pivoting."""
        t0 = time.perf_counter()
        n = len(b)
        M = np.hstack([A.astype(float).copy(), b.astype(float).reshape(-1, 1)])

        for k in range(n - 1):
            pivot_row = k + np.argmax(np.abs(M[k:, k]))
            if abs(M[pivot_row, k]) < 1e-15:
                raise ValueError("Matrix is singular or nearly singular.")
            if pivot_row != k:
                M[[k, pivot_row]] = M[[pivot_row, k]]

            for i in range(k + 1, n):
                factor = M[i, k] / M[k, k]
                M[i, k:] -= factor * M[k, k:]

        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (M[i, -1] - np.dot(M[i, i + 1:n], x[i + 1:n])) / M[i, i]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        residual = np.linalg.norm(A @ x - b, ord=2)
        return {
            "method": "Gaussian Elim. (Pivoting)",
            "x": x,
            "iterations": 0,
            "residual_norm": residual,
            "runtime_ms": elapsed_ms,
            "converged": True,
            "history": [],
        }

    def lu_factorization(self, A: np.ndarray, b: np.ndarray) -> dict:
        """Direct solver: Doolittle LU factorization with partial pivoting (PA = LU)."""
        t0 = time.perf_counter()
        n = len(b)
        U = A.astype(float).copy()
        L = np.eye(n, dtype=float)
        P = np.eye(n, dtype=float)

        for k in range(n - 1):
            pivot_row = k + np.argmax(np.abs(U[k:, k]))
            if abs(U[pivot_row, k]) < 1e-15:
                raise ValueError("Matrix is singular.")
            if pivot_row != k:
                U[[k, pivot_row]] = U[[pivot_row, k]]
                P[[k, pivot_row]] = P[[pivot_row, k]]
                if k > 0:
                    L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

            for i in range(k + 1, n):
                L[i, k] = U[i, k] / U[k, k]
                U[i, k:] -= L[i, k] * U[k, k:]

        # Forward substitution: L * y = P * b
        Pb = P @ b.astype(float)
        y = np.zeros(n, dtype=float)
        for i in range(n):
            y[i] = Pb[i] - np.dot(L[i, :i], y[:i])

        # Back substitution: U * x = y
        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        residual = np.linalg.norm(A @ x - b, ord=2)
        return {
            "method": "LU Factorization (PA=LU)",
            "x": x,
            "iterations": 0,
            "residual_norm": residual,
            "runtime_ms": elapsed_ms,
            "converged": True,
            "history": [],
        }

    def jacobi(self, A: np.ndarray, b: np.ndarray) -> dict:
        """Iterative solver: Jacobi method."""
        t0 = time.perf_counter()
        n = len(b)
        A = A.astype(float)
        b = b.astype(float)
        x = np.zeros(n, dtype=float)
        D = np.diag(A)
        R = A - np.diagflat(D)
        history = []
        converged = False

        for it in range(1, self.max_iter + 1):
            x_new = (b - R @ x) / D
            step_err = np.max(np.abs(x_new - x))
            res_norm = np.linalg.norm(A @ x_new - b, ord=2)
            history.append(res_norm)
            x = x_new
            if step_err < self.tol and res_norm < self.tol:
                converged = True
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "method": "Jacobi Iteration",
            "x": x,
            "iterations": len(history),
            "residual_norm": history[-1],
            "runtime_ms": elapsed_ms,
            "converged": converged,
            "history": history,
        }

    def gauss_seidel(self, A: np.ndarray, b: np.ndarray) -> dict:
        """Iterative solver: Gauss-Seidel method."""
        return self.sor(A, b, omega=1.0, label="Gauss-Seidel")

    def sor(self, A: np.ndarray, b: np.ndarray, omega: float = 1.25, label: str = None) -> dict:
        """Iterative solver: Successive Over-Relaxation (SOR)."""
        t0 = time.perf_counter()
        n = len(b)
        A = A.astype(float)
        b = b.astype(float)
        x = np.zeros(n, dtype=float)
        history = []
        converged = False
        method_name = label if label else f"SOR (omega={omega})"

        for it in range(1, self.max_iter + 1):
            x_old = x.copy()
            for i in range(n):
                sigma1 = np.dot(A[i, :i], x[:i])
                sigma2 = np.dot(A[i, i + 1:], x_old[i + 1:])
                x_gs = (b[i] - sigma1 - sigma2) / A[i, i]
                x[i] = (1.0 - omega) * x_old[i] + omega * x_gs

            step_err = np.max(np.abs(x - x_old))
            res_norm = np.linalg.norm(A @ x - b, ord=2)
            history.append(res_norm)
            if step_err < self.tol and res_norm < self.tol:
                converged = True
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "method": method_name,
            "x": x,
            "iterations": len(history),
            "residual_norm": history[-1],
            "runtime_ms": elapsed_ms,
            "converged": converged,
            "history": history,
        }

    def benchmark_all(self, A: np.ndarray, b: np.ndarray, omega: float = 1.25) -> list:
        """Run all 5 linear solvers and cross-check against numpy.linalg.solve."""
        x_ref = np.linalg.solve(A, b)
        cond_2 = np.linalg.cond(A, p=2)
        solvers = [
            self.gaussian_elimination_pivoting(A, b),
            self.lu_factorization(A, b),
            self.jacobi(A, b),
            self.gauss_seidel(A, b),
            self.sor(A, b, omega=omega),
        ]
        for res in solvers:
            res["max_diff_vs_numpy"] = float(np.max(np.abs(res["x"] - x_ref)))
            res["cond_2"] = float(cond_2)
        return solvers