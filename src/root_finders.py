import time
import numpy as np


class RootFinderSuite:
    """
    Nonlinear root-finding solvers for Shockley diode DC load-line equation:
        f(V_D) = I_S * (exp(V_D / (n * V_T)) - 1) + (V_D - V_cc) / R_s = 0
    Implemented from scratch using NumPy.
    """

    def __init__(self, tol: float = 1e-12, max_iter: int = 500):
        self.tol = tol
        self.max_iter = max_iter

    def f(self, V_D: float, V_cc: float, R_s: float, I_S: float, n: float, V_T: float) -> float:
        """Evaluate load-line residual f(V_D)."""
        arg = V_D / (n * V_T)
        if arg > 700.0:
            raise OverflowError(f"Exponential overflow risk: V_D/(n*V_T) = {arg:.2f}")
        return I_S * (np.exp(arg) - 1.0) + (V_D - V_cc) / R_s

    def df(self, V_D: float, R_s: float, I_S: float, n: float, V_T: float) -> float:
        """Analytical derivative f'(V_D) = (I_S / (n * V_T)) * exp(V_D / (n * V_T)) + 1 / R_s."""
        arg = V_D / (n * V_T)
        if arg > 700.0:
            raise OverflowError(f"Derivative overflow risk: V_D/(n*V_T) = {arg:.2f}")
        return (I_S / (n * V_T)) * np.exp(arg) + 1.0 / R_s

    def bisection(self, V_cc: float, R_s: float, I_S: float, n: float, V_T: float,
                  a: float = 0.0, b: float = 1.5) -> dict:
        """Bracketing solver: Bisection method on [a, b]."""
        t0 = time.perf_counter()
        fa = self.f(a, V_cc, R_s, I_S, n, V_T)
        fb = self.f(b, V_cc, R_s, I_S, n, V_T)
        if fa * fb > 0:
            raise ValueError(f"Root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}")

        history = []
        mid = 0.5 * (a + b)
        for _ in range(1, self.max_iter + 1):
            mid = 0.5 * (a + b)
            fm = self.f(mid, V_cc, R_s, I_S, n, V_T)
            err = 0.5 * abs(b - a)
            history.append((mid, abs(fm), err))

            if abs(fm) < self.tol and err < self.tol:
                break
            if fa * fm < 0:
                b = mid
                fb = fm
            else:
                a = mid
                fa = fm

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "method": "Bisection",
            "root": mid,
            "f_res": abs(self.f(mid, V_cc, R_s, I_S, n, V_T)),
            "iterations": len(history),
            "runtime_ms": elapsed_ms,
            "history": history,
        }

    def secant(self, V_cc: float, R_s: float, I_S: float, n: float, V_T: float,
               x0: float = 0.4, x1: float = 0.7) -> dict:
        """Open solver: Secant method."""
        t0 = time.perf_counter()
        f0 = self.f(x0, V_cc, R_s, I_S, n, V_T)
        f1 = self.f(x1, V_cc, R_s, I_S, n, V_T)
        history = [(x1, abs(f1), abs(x1 - x0))]

        for _ in range(1, self.max_iter + 1):
            denom = f1 - f0
            if abs(denom) < 1e-30:
                break
            x2 = x1 - f1 * (x1 - x0) / denom
            f2 = self.f(x2, V_cc, R_s, I_S, n, V_T)
            step_err = abs(x2 - x1)
            history.append((x2, abs(f2), step_err))

            if abs(f2) < self.tol and step_err < self.tol:
                x1 = x2
                break
            x0, f0 = x1, f1
            x1, f1 = x2, f2

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "method": "Secant",
            "root": x1,
            "f_res": abs(self.f(x1, V_cc, R_s, I_S, n, V_T)),
            "iterations": len(history),
            "runtime_ms": elapsed_ms,
            "history": history,
        }

    def newton_raphson(self, V_cc: float, R_s: float, I_S: float, n: float, V_T: float,
                       x0: float = 0.65, safe_log: bool = False) -> dict:
        """
        Newton-Raphson solver.
        If safe_log=True, solves in log-transformed form to prevent overflow when V_D > 30 V:
            g(V_D) = log(I_S * (exp(V_D/(n*V_T)) - 1) + 1e-300) - log((V_cc - V_D)/R_s + 1e-300)
        using log-sum-exp / clipped exponentiation so large V_D never overflows float64.
        """
        t0 = time.perf_counter()
        x = float(x0)
        history = []
        overflow_occurred = False

        for _ in range(1, self.max_iter + 1):
            try:
                if not safe_log:
                    fx = self.f(x, V_cc, R_s, I_S, n, V_T)
                    dfx = self.df(x, R_s, I_S, n, V_T)
                else:
                    u = x / (n * V_T)
                    u_safe = np.clip(u, -50.0, 50.0)
                    log_Id = np.log(I_S) + (u_safe if u <= 50.0 else u)
                    i_load = max((V_cc - x) / R_s, 1e-30)
                    log_Iload = np.log(i_load)

                    fx = log_Id - log_Iload
                    d_log_Id = 1.0 / (n * V_T)
                    d_log_Iload = -1.0 / max(V_cc - x, 1e-12)
                    dfx = d_log_Id - d_log_Iload

                if abs(dfx) < 1e-30:
                    break

                dx = fx / dfx
                if safe_log and abs(dx) > 0.5:
                    dx = np.sign(dx) * 0.5

                x_new = x - dx
                step_err = abs(x_new - x)

                if not safe_log:
                    res_val = abs(self.f(x_new, V_cc, R_s, I_S, n, V_T))
                else:
                    if x_new / (n * V_T) < 50.0:
                        res_val = abs(self.f(x_new, V_cc, R_s, I_S, n, V_T))
                    else:
                        res_val = abs(fx)

                history.append((x_new, res_val, step_err))
                x = x_new

                if step_err < self.tol and res_val < self.tol:
                    break

            except OverflowError:
                overflow_occurred = True
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        label = "Newton-Raphson (Safe-Log)" if safe_log else "Newton-Raphson (Raw)"
        return {
            "method": label,
            "root": x,
            "f_res": history[-1][1] if history else np.nan,
            "iterations": len(history),
            "runtime_ms": elapsed_ms,
            "overflow": overflow_occurred,
            "history": history,
        }

    @staticmethod
    def empirical_convergence_order(history: list) -> float:
        """Estimate convergence order p from |e_{k+1}| / |e_k|^p using last few steps."""
        errs = [h[2] for h in history if h[2] > 0]
        if len(errs) < 3:
            return np.nan
        e_nm2, e_nm1, e_n = errs[-3], errs[-2], errs[-1]
        num = np.log(e_n / e_nm1)
        den = np.log(e_nm1 / e_nm2)
        if abs(den) < 1e-15:
            return np.nan
        return float(num / den)