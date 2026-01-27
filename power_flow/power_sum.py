from models.radial_network import radialNetwork
import numpy as np

class PowerFlowBFS:
    """
    This class implements the Backward/Forward Sweep (BFS) power flow algorithm for radial distribution networks.
    """
    def __init__(self, radial_network, tol=1e-3, max_iter=10):
        self.network = radial_network
        self.tol = tol
        self.max_iter = max_iter

        self.V_mag = []                          # Voltage magnitudes at each bus [p.u.]
        self.P_inj = []                          # Active power injections at each bus [MW]
        self.P_branch = []                       # Active power flows in each branch [MW]
        self.delta_P_branch = []                 # Active power losses in each branch [MW]
        self.Q_inj = []                          # Reactive power injections at each bus [MVar]
        self.Q_branch = []                       # Reactive power flows in each branch [MVar]
        self.delta_Q_branch = []                 # Reactive power losses in each branch [MVar]

        self.convergiu = False                   # Convergence flag

    def solve_power_flow(self, radial_network, verbose = False):
        """
        Solves the power flow using the Backward/Forward Sweep method.
        """
        if len (radial_network.forward) == 0 or len(radial_network.backward) == 0:
            radial_network.tree_construction()
            radial_network.validate_radial()
            radial_network.ordenate()
            radial_network.calc_levels()
        
        n_bus = radial_network.n_bus
        self.V_mag = np.zeros(n_bus)
        self.V_mag[radial_network.slack_bus] = radial_network.V_base[0]
        self.P_inj, self.Q_inj = radial_network.net_power_injections()
        self.P_branch = np.zeros(n_bus)
        self.Q_branch =  np.zeros(n_bus)
        self.delta_P_branch = np.zeros(n_bus)
        self.delta_Q_branch = np.zeros(n_bus)

        dPt0 = 0.0
        dQt0 = 0.0
        dPt = 1.0
        dQt = 1.0

        self.convergiu = False

        k = 0
        while k <= self.max_iter:
            k += 1

            # Backward sweep
            for j in radial_network.backward:
                sum_P = 0.0
                sum_Q = 0.0

                for child in radial_network.children[j]:
                    sum_P += self.P_branch[child] + self.delta_P_branch[child]
                    sum_Q += self.Q_branch[child] + self.delta_Q_branch[child]

                self.P_branch[j] = self.P_inj[j] + sum_P
                self.Q_branch[j] = self.Q_inj[j] + sum_Q
        
            #Forward sweep
            for j in radial_network.forward:
                k_fat = radial_network.fathers[j]
                Vk = self.V_mag[k_fat]
                R = radial_network.R[j]
                X = radial_network.X[j]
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
                print(f"AVISO: MSP não convergiu em {self.kmax} iterações")

            if verbose:
                tensions = [self.V_mag[i] for i in radial_network.forward if self.V_mag[i] > 0]
                if tensions:
                    print(f"\nEstatísticas de Tensão:")
                    print(f"  Vmin = {min(tensions):.4f} kV")
                    print(f"  Vmax = {max(tensions):.4f} kV")
                
                print(f"\nPerdas Totais:")
                print(f"  Ativas: {dPt:.6f} MW")
                print(f"  Reativas: {dQt:.6f} Mvar")

        return dPt



