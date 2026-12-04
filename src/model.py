import numpy as np


class CircuitSystem:
    """
    Physical and mathematical model for PRJ-04:
    12-node R-2R / Wheatstone hybrid resistive network & Shockley diode circuit.
    """

    def __init__(self):
        self.I_S = 2.5e-12          
        self.n = 1.65               
        self.V_T_300 = 0.02585      
        self.R_s = 470.0            
        self.V_cc_list = [1.5, 3.3, 5.0, 9.0, 12.0]  
        self.temps = [260.0, 300.0, 360.0]           

        self.k_B = 1.380649e-23     
        self.q = 1.602176634e-19    

        self.tol_root = 1e-12
        self.tol_linear = 1e-10

    def thermal_voltage(self, T: float = 300.0) -> float:
        """Compute thermal voltage V_T = k_B * T / q (exact 0.02585 V at 300 K)."""
        if np.isclose(T, 300.0):
            return self.V_T_300
        return (self.k_B * T) / self.q

    # WORKSTREAM A: 12-Node Resistive Ladder & Wheatstone Bridge Network
    def build_resistive_network(self, ill_conditioned: bool = False):
        """
        Assemble 12x12 Symmetric Positive-Definite (SPD) conductance matrix G
        and current injection vector I via Kirchhoff's Current Law (KCL).

        Topology:
        - Nodes 0..11 (representing V_1..V_12)
        - R-2R ladder spine with shunt resistors to ground (Nodes 0, 5, 11)
        - Cross-bridge Wheatstone sensor branches between (2,7), (3,8), (4,9)
        - Voltage sources V_in1 = 5.0 V (via R_in1 to Node 0) and
          V_in2 = 3.3 V (via R_in2 to Node 11) converted to Norton equivalents.
        """
        n_nodes = 12
        G = np.zeros((n_nodes, n_nodes), dtype=float)
        I = np.zeros(n_nodes, dtype=float)
        branches = []  

        def add_resistor(u, v, R_val):
            g = 1.0 / R_val
            if u is not None:
                G[u, u] += g
            if v is not None:
                G[v, v] += g
            if u is not None and v is not None:
                G[u, v] -= g
                G[v, u] -= g
            branches.append((u, v, R_val, 0.0))

        def add_voltage_source(node, V_src, R_series):
            g = 1.0 / R_series
            G[node, node] += g
            I[node] += V_src * g
            branches.append((node, None, R_series, V_src))

        if not ill_conditioned:
            R_series = 1000.0
            R_shunt = 2000.0
            R_bridge = 470.0
            R_ground = 4700.0
            R_src1, R_src2 = 100.0, 220.0
        else:
            R_series = 1000.0
            R_shunt = 1.0e6
            R_bridge = 1.0
            R_ground = 1.0e6
            R_src1, R_src2 = 1.0, 1.0e5

        add_voltage_source(0, 5.0, R_src1)
        add_voltage_source(11, 3.3, R_src2)

        for k in range(n_nodes - 1):
            add_resistor(k, k + 1, R_series * (1.0 + 0.05 * k))

        for k in [1, 3, 5, 6, 8, 10]:
            add_resistor(k, None, R_shunt)
        add_resistor(4, None, R_ground)
        add_resistor(7, None, R_ground)

        add_resistor(2, 7, R_bridge)
        add_resistor(3, 8, R_bridge * 1.2)
        add_resistor(4, 9, R_bridge * 1.5)
        add_resistor(1, 6, R_bridge * 2.0)

        return G, I, branches

    def verify_power_conservation(self, V: np.ndarray, branches: list) -> dict:
        """
        Mandatory Benchmark 1:
        Verify total power delivered by voltage sources equals sum(I_k^2 * R_k)
        across all resistors within 1e-9 W.
        """
        P_delivered = 0.0
        P_dissipated = 0.0

        for u, v, R_val, V_src in branches:
            V_u = V[u] if u is not None else 0.0
            V_v = V[v] if v is not None else 0.0

            if V_src != 0.0:
                I_branch = (V_src - V_u) / R_val
                P_delivered += V_src * I_branch
                P_dissipated += (I_branch ** 2) * R_val
            else:
                I_branch = (V_u - V_v) / R_val
                P_dissipated += (I_branch ** 2) * R_val

        diff = abs(P_delivered - P_dissipated)
        return {
            "P_delivered_W": P_delivered,
            "P_dissipated_W": P_dissipated,
            "abs_error_W": diff,
            "passed": diff < 1e-9,
        }

    # WORKSTREAM B & D: Shockley Diode Physics
    def diode_current(self, V_D, T: float = 300.0):
        """Shockley diode equation I_D(V_D) = I_S * (exp(V_D / (n * V_T)) - 1)."""
        V_T = self.thermal_voltage(T)
        return self.I_S * (np.exp(V_D / (self.n * V_T)) - 1.0)

    def analytical_conductance(self, V_D: float, T: float = 300.0) -> float:
        """Exact analytical small-signal conductance g_d = (I_D + I_S) / (n * V_T)."""
        V_T = self.thermal_voltage(T)
        I_D = self.diode_current(V_D, T)
        return (I_D + self.I_S) / (self.n * V_T)