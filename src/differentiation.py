import numpy as np
import pandas as pd


class DifferentiationAnalyzer:
    """
    Numerical differentiation, floating-point step-size h-sweep,
    and 1st/2nd-order Taylor small-signal analysis around the diode Q-point.
    """

    @staticmethod
    def forward_diff(func, x: float, h: float) -> float:
        """Forward finite difference approximation: (f(x + h) - f(x)) / h."""
        return (func(x + h) - func(x)) / h

    @staticmethod
    def central_diff(func, x: float, h: float) -> float:
        """Central finite difference approximation: (f(x + h) - f(x - h)) / (2h)."""
        return (func(x + h) - func(x - h)) / (2.0 * h)

    def h_sweep_conductance(self, circuit_sys, V_Q: float, T: float = 300.0) -> pd.DataFrame:
        """
        Sweep step size h from 1e-13 to 1e-1 on I_D(V) at V_Q and compare against
        exact analytical conductance g_d = (I_D + I_S) / (n * V_T).
        """
        h_vals = np.logspace(-13, -1, 121)
        g_exact = circuit_sys.analytical_conductance(V_Q, T=T)
        func = lambda v: circuit_sys.diode_current(v, T=T)

        records = []
        for h in h_vals:
            g_fwd = self.forward_diff(func, V_Q, h)
            g_cen = self.central_diff(func, V_Q, h)
            records.append({
                "h": h,
                "g_exact": g_exact,
                "g_forward": g_fwd,
                "g_central": g_cen,
                "err_forward": abs(g_fwd - g_exact),
                "err_central": abs(g_cen - g_exact),
                "rel_err_central": abs(g_cen - g_exact) / abs(g_exact),
            })

        return pd.DataFrame(records)

    def taylor_small_signal_comparison(self, circuit_sys, V_Q: float, T: float = 300.0) -> pd.DataFrame:
        """
        Compare 1st- and 2nd-order Taylor expansions of Delta_I = I_D(V_Q + dV) - I_D(V_Q)
        against exact nonlinear response for dV in [1 mV, 100 mV].
        """
        V_T = circuit_sys.thermal_voltage(T)
        n = circuit_sys.n
        I_S = circuit_sys.I_S

        I_Q = circuit_sys.diode_current(V_Q, T=T)
        g1 = circuit_sys.analytical_conductance(V_Q, T=T)           # f'(V_Q)
        g2 = g1 / (n * V_T)                                          # f''(V_Q)

        dV_vals = np.linspace(1e-3, 0.100, 100)  # 1 mV to 100 mV
        rows = []
        for dV in dV_vals:
            dI_exact = circuit_sys.diode_current(V_Q + dV, T=T) - I_Q
            dI_t1 = g1 * dV
            dI_t2 = g1 * dV + 0.5 * g2 * (dV ** 2)

            rows.append({
                "dV_V": dV,
                "dV_mV": dV * 1e3,
                "dI_exact_A": dI_exact,
                "dI_taylor1_A": dI_t1,
                "dI_taylor2_A": dI_t2,
                "err_taylor1_A": abs(dI_exact - dI_t1),
                "err_taylor2_A": abs(dI_exact - dI_t2),
                "rel_err_taylor1": abs(dI_exact - dI_t1) / max(abs(dI_exact), 1e-30),
                "rel_err_taylor2": abs(dI_exact - dI_t2) / max(abs(dI_exact), 1e-30),
            })

        return pd.DataFrame(rows)