""" Objective function: minimize active power losses in the network. """


import numpy as np

class LossMinimizationObjective:
    def __init__(self, network, power_flow_solver,
                 penetration_limit=None, V_min=0.95, V_max=1.05):

        """
        Parameters:
            network: radialNetwork instance
            power_flow_solver: PowerFlowBFS instance
            penetration_limit: max total DG power (MW), None = no limit
            V_min: minimum voltage (pu)
            V_max: maximum voltage (pu)
        """    

        self.network = network
        self.pf_solver = power_flow_solver
        self.penetration_limit = penetration_limit
        self.V_min = V_min
        self.V_max = V_max

    def __call__(self, solution_dict):
        """
        Evaluate the objective function for a given solution.
        
        Returns: losses (MW) + penalties
        """

        #Apply DG to network

        buses, P, Q = self.network.apply_dg_from_optimizer(solution_dict, optimize_Q=False,
                                                           clear=True)
        
        penalty = 0.0

        # Check for duplicate buses
        if len(buses) != len(set(buses)):
            return 1e9  
        
        # Check penetration limit
        if self.penetration_limit is not None:
            total_gen = float(np.sum(P))
            if total_gen > self.penetration_limit:
                penalty += 1e9 * (total_gen - self.penetration_limit) ** 2

        # Run power flow
        try:
            losses = self.pf_solver.solve_power_flow(self.network, verbose=False)
        except:
            return 1e12
        
        # Check voltage constraints
        V_pu = self.pf_solver.V_mag / self.network.V_base
        
        for k in range(self.network.n_bus):
            if k == self.network.slack_bus:
                continue
            
            v = V_pu[k]
            
            if v < self.V_min:
                penalty += 1e6 * (self.V_min - v) ** 2
            elif v > self.V_max:
                penalty += 1e6 * (v - self.V_max) ** 2
        
        return float(losses) + penalty
                              

        

    