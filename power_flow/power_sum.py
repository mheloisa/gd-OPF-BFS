from models.radial_network import radialNetwork
import numpy as np

class BFSPowerSummation:
    """
    This class implements the Backward/Forward Sweep (BFS) power flow algorithm for radial distribution networks.

    Attributes:
    - network: An instance of radialNetwork representing the electrical network.
    - tol: Tolerance for convergence.
    - max_iter: Maximum number of iterations allowed.
    - V_mag: Voltage magnitudes at each bus [p.u.].
    - P_inj: Active power injections at each bus [MW].
    - P_branch: Active power flows in each branch [MW].
    - delta_P_branch: Active power losses in each branch [MW].
    - Q_inj: Reactive power injections at each bus [MVar].
    - Q_branch: Reactive power flows in each branch [MVar].
    - delta_Q_branch: Reactive power losses in each branch [MVar].
    - convergence: Convergence flag.
    
    Methods:
    - solve_power_flow(radialNetwork, verbose): Solves the power flow using the BFS method.
    """
    def __init__(self, radialNetwork, tol=1e-3, max_iter=10):
        self.network = radialNetwork
        self.tol = tol
        self.max_iter = max_iter

        self.V_mag = []                          # Voltage magnitudes at each bus [p.u.]
        self.P_inj = []                          # Active power injections at each bus [MW]
        self.P_branch = []                       # Active power flows in each branch [MW]
        self.delta_P_branch = []                 # Active power losses in each branch [MW]
        self.Q_inj = []                          # Reactive power injections at each bus [MVar]
        self.Q_branch = []                       # Reactive power flows in each branch [MVar]
        self.delta_Q_branch = []                 # Reactive power losses in each branch [MVar]

        self.convergence = False                   # Convergence flag

    def solve_power_flow(self, radialNetwork, verbose = False):
        """
        Solves the power flow using the Backward/Forward Sweep method.
        """
        if len (radialNetwork.forward) == 0 or len(radialNetwork.backward) == 0:
            radialNetwork.tree_construction()
            radialNetwork.validate_radial()
            radialNetwork.ordenate()
            radialNetwork.calc_levels()

        n_bus = radialNetwork.n_bus
        self.V_mag = np.zeros(n_bus)
        self.V_mag[radialNetwork.slack_bus] = radialNetwork.V_base[0]
        self.P_inj, self.Q_inj = radialNetwork.net_power_injections()
        self.P_branch = np.zeros(n_bus)
        self.Q_branch =  np.zeros(n_bus)
        self.delta_P_branch = np.zeros(n_bus)
        self.delta_Q_branch = np.zeros(n_bus)

        dPt0 = 0.0
        dQt0 = 0.0
        dPt = 1.0
        dQt = 1.0

        self.convergence = False

        k = 0
        while k <= self.max_iter:
            k += 1

            # Backward sweep
            for j in radialNetwork.backward:
                sum_P = 0.0
                sum_Q = 0.0

                for child in radialNetwork.children[j]:
                    sum_P += self.P_branch[child] + self.delta_P_branch[child]
                    sum_Q += self.Q_branch[child] + self.delta_Q_branch[child]

                self.P_branch[j] = self.P_inj[j] + sum_P
                self.Q_branch[j] = self.Q_inj[j] + sum_Q
        
            #Forward sweep
            for j in radialNetwork.forward:
                k_fat = radialNetwork.fathers[j]
                Vk = self.V_mag[k_fat]
                R = radialNetwork.R[j]
                X = radialNetwork.X[j]
                Pk = self.P_branch[j]
                Qk = self.Q_branch[j]

                B = 0.5 * Vk * Vk - R * Pk - X * Qk
                C = (R**2 + X**2) * (Pk**2 + Qk**2)
                self.V_mag[j] = (B + (B*B - C)**0.5)**0.5
                self.delta_P_branch[j] = R * (Pk**2 + Qk**2) / (self.V_mag[j]**2)
                self.delta_Q_branch[j] = X * (Pk**2 + Qk**2) / (self.V_mag[j]**2)
        
            dPt0 = dPt
            dQt0 = dQt
            dPt = np.sum(self.delta_P_branch)
            dQt = np.sum(self.delta_Q_branch)

            if abs(dPt - dPt0) < self.tol and abs(dQt - dQt0) < self.tol:
                if verbose:
                    print(f"MSP convergiu em {k} iterações")
                break

        if k > self.max_iter and verbose:
            print(f"AVISO: MSP não convergiu em {self.max_iter} iterações")

        if verbose:
            print(f"\nPerdas Totais:")
            print(f"  Ativas: {dPt:.6f} MW")
            print(f"  Reativas: {dQt:.6f} MVAr")

            V_pu = np.divide(
            self.V_mag, radialNetwork.V_base,
            out=np.full_like(self.V_mag, np.nan),
            where=radialNetwork.V_base > 0
        )

            idx = np.arange(radialNetwork.n_bus) != radialNetwork.slack_bus
            V_pu_valid = V_pu[idx]
            V_pu_valid = V_pu_valid[np.isfinite(V_pu_valid) & (V_pu_valid > 0)]

            if V_pu_valid.size:
                print(f"\nEstatísticas de Tensão (p.u.):")
                print(f"  Vmin = {V_pu_valid.min():.4f} pu")
                print(f"  Vmax = {V_pu_valid.max():.4f} pu")


        return dPt



