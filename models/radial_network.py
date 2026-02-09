'''
This module defines the radialNetwork class for modeling radial electrical distribution networks.
'''

import numpy as np
from collections import deque

class radialBranch:
    """ This class represents a branch in a radial electrical distribution network.
    
    Attributes:
    - from_bus: Starting bus of the branch.
    - to_bus: Ending bus of the branch.
    - R: Resistance of the branch [Ohm].
    - X: Reactance of the branch [Ohm].

    """
    def __init__(self, from_bus, to_bus, R, X):
        self.from_bus = int(from_bus)  # Starting bus of the branch
        self.to_bus = int(to_bus)      # Ending bus of the branch
        self.R = float(R)      # Resistance of the branch [Ohm]
        self.X = float(X)      # Reactance of the branch [Ohm]


class radialNetwork:
    """
    This class represents a radial electrical distribution network.
    
    Attributes:
    - n_bus: Number of buses in the network.
    - slack_bus: Index of the slack bus.    
    - P_load: Active power load at each bus [MW].
    - Q_load: Reactive power load at each bus [Mvar].
    - V_base: Base voltage [kV].
    - P_dg: Active power from distributed generation [MW].
    - Q_dg: Reactive power from distributed generation [MVar].

    Methods:
    - tree_construction(): Constructs the radial tree structure of the network.
    - ordenate(): Orders the buses in the radial network for the sweep algorithm.
    - calc_levels(): Calculates the levels of each bus in the radial network.
    - validate_radial(): Validates if the network is radial and absence of mesh networks.

    """
    def __init__(self, feeder_file=None, v_kv=10.0):

        self.n_bus = 0        # Number of buses
        self.slack_bus = 0      # Slack bus index 
        self.P_load = None        # Active power load at each bus [MW]
        self.Q_load = None        # Reactive power load at each bus [Mvar]
        self.v_kv = float(v_kv)
        self.V_base = None      # Base voltage [kV]
        self.P_dg = None          # Active power from distributed generation [MW]
        self.Q_dg = None          # Reactive power from distributed generation [MVar]
        
        self.branches = []      # List of radialBranch objects
        self.fathers = []
        self.children = []           
        self.forward = []          
        self.backward = []  
        self.levels = []   

        if feeder_file is not None:
            self._load_from_file(feeder_file)

    def _load_from_file(self, feeder_file):
        try:
            with open(feeder_file, 'r', encoding='utf-8-sig') as f:
                lines = [line.strip() for line in f if line.strip()]
            
          
            params_line = lines[1].split()
            v_kv = float(params_line[0])
            self.v_kv = v_kv

            set_bus = set()
            branchs_temp = []
            loads_p_temp = {}
            loads_q_temp = {}
            
            # Processar dados dos trechos (a partir da linha 2)
            for line in lines[2:]:
                parts = line.split()
                if len(parts) != 6:
                    continue
                
                from_bus = int(parts[0])
                to_bus = int(parts[1])
                r_ohm = float(parts[2])
                x_ohm = float(parts[3])
                p_load = float(parts[4])  # MW
                q_load = float(parts[5])  # Mvar
                
                set_bus.add(from_bus)
                set_bus.add(to_bus)
                branchs_temp.append(radialBranch(from_bus, to_bus, r_ohm, x_ohm))
                loads_p_temp[to_bus] = p_load   
                loads_q_temp[to_bus] = q_load
            
            self.n_bus = max(set_bus) + 1    
            self.P_load = np.zeros(self.n_bus, dtype=float)
            self.Q_load = np.zeros(self.n_bus, dtype=float)
            self.P_dg   = np.zeros(self.n_bus, dtype=float)
            self.Q_dg   = np.zeros(self.n_bus, dtype=float)
            self.V_base = np.full(self.n_bus, self.v_kv, dtype=float)

            for bus, p in loads_p_temp.items():
                self.P_load[bus] = p
            for bus, q in loads_q_temp.items():
                self.Q_load[bus] = q

            self.branches = branchs_temp
            self.tree_construction()

            print(f"Rede carregada: {self.n_bus} barras, {len(self.branches)} ramos")
            print(f"Tensão base: {v_kv} kV")

        except Exception as e:
            raise ValueError(f"Erro ao carregar arquivo: {e}")
        

    def tree_construction(self):
        '''This method constructs the radial tree structure of the network.'''
        self.fathers = [-1] * self.n_bus
        self.children = [[] for _ in range(self.n_bus)]
        self.R = np.zeros(self.n_bus)
        self.X = np.zeros(self.n_bus)

        for branch in self.branches:
            if branch.from_bus == 0 and branch.to_bus == 0:
                continue
        
            self.fathers[branch.to_bus] = branch.from_bus
            self.children[branch.from_bus].append(branch.to_bus)
            self.R[branch.to_bus] = branch.R
            self.X[branch.to_bus] = branch.X

    def ordenate(self):
        '''This method orders the buses in the radial network for the sweep algorithm.'''
        self.forward = []
        fila = deque(self.children[self.slack_bus])

        while fila:
            i = fila.popleft()
            self.forward.append(i)
            fila.extend(self.children[i])
        
        self.backward = self.forward[::-1]

        # Verificar consistência
        if len(self.forward) != self.n_bus - 1:
            print(f"AVISO: Rede pode não estar totalmente conectada. "
                  f"Forward: {len(self.forward)}, Barras: {self.n_bus-1}")

        return self.forward, self.backward

    def calc_levels(self):
        '''This method calculates the levels of each bus in the radial network.'''
        self.levels = np.zeros(self.n_bus, dtype=int)
        fila = deque([self.slack_bus])

        while fila:
            i = fila.popleft()
            for child in self.children[i]:
                self.levels[child] = self.levels[i] + 1
                fila.append(child)
        
        return self.levels

    def validate_radial(self):
        '''This method validates if the network is radial and absence of mesh networks.'''
       
        for i in range(1, self.n_bus):
            if self.fathers[i] == -1 and i not in self.children[0]:
                raise ValueError(f"Barra {i} sem conexão")
                
        visited = set()
        fila = deque([self.slack_bus])

        while fila:
            i = fila.popleft()
            if i in visited:
                raise ValueError(f"Erro: Barra {i} visitada mais de uma vez. A rede não é radial.")
            visited.add(i)
            fila.extend(self.children[i])

        if len(visited) != self.n_bus:
            raise ValueError(f"Rede desconectada: {len(visited)} de {self.n_bus} barras")
                
    def net_power_injections(self):
        """This method calculates the net power injections at each bus."""
        P_inj = self.P_load - self.P_dg
        Q_inj = self.Q_load - self.Q_dg
        return P_inj, Q_inj
    
    def define_search_space(self, candidate_buses=None, P_min=0.0, P_max=1.0, n_dg=1,
                        decision="pos_P", position_mode="free",
                        q_mode="zero", pf=0.95, Q_min=0.0, Q_max=0.0,
                        verbose=True):
        """
Defines the search space for distributed generation (DG) placement and sizing.

Parameters:
- candidate_buses: List of bus indices to consider for DG placement (required for certain modes).
- P_min, P_max: Minimum and maximum active power for each DG [MW].
- n_dg: Number of DG units to place.
- decision: "P" for fixed position, "pos_P" for variable position and power.
- position_mode: "free" for any bus (except slack), "fixed" for specific candidate buses (only for decision="pos_P").
- q_mode: "zero" for Q=0, "pf" for power factor, "limits" for Q within [Q_min, Q_max].
- pf: Power factor to use if q_mode="pf" (between 0.01 and 1.0).
- Q_min, Q_max: Minimum and maximum reactive power for each DG [MVar] (only for q_mode="limits").
- verbose: If True, prints the defined search space configuration.

    Decision modes:
        decision = "P"       -> optimize only power (fixed buses)
        decision = "pos_P"   -> optimize position and power
            position_mode = "fixed" -> choose within candidate_buses
            position_mode = "free"  -> can use any bus (except slack)
    
    Reactive modes:
        q_mode = "zero"   -> Q = 0
        q_mode = "pf"     -> Q calculated by power factor
        q_mode = "limits" -> Q variable with limits
        """
   
    # Basic validations
        if self.P_dg is None or self.Q_dg is None:
            raise ValueError("Load the network before defining the search space.")
        
        if n_dg < 1:
            raise ValueError("n_dg must be >= 1")
        
        if P_min > P_max:
            raise ValueError("P_min cannot be greater than P_max")
        
        # Define candidate buses according to mode
        if decision == "P":
            # P mode: fixed buses
            if not candidate_buses or len(candidate_buses) != n_dg:
                raise ValueError("For decision='P', provide exactly n_dg candidate buses.")
            candidates = list(candidate_buses)
            
        else:  # decision == "pos_P"
            if position_mode == "free":
                # All buses except slack
                candidates = [i for i in range(self.n_bus) if i != self.slack_bus]
            else:  # position_mode == "fixed"
                if not candidate_buses:
                    raise ValueError("For position_mode='fixed', provide candidate_buses.")
                candidates = list(candidate_buses)
        
        # Check if buses exist
        for b in candidates:
            if b < 0 or b >= self.n_bus:
                raise ValueError(f"Bus {b} does not exist in the network")
        
        # Store configuration
        self.search_space_dg = {
            "decision": decision,
            "position_mode": position_mode,
            "candidates": candidates,
            "n_dg": n_dg,
            "P_min": P_min,
            "P_max": P_max,
            "q_mode": q_mode,
            "pf": pf,
            "Q_min": Q_min,
            "Q_max": Q_max,
        }
        
        # Verbose
        if verbose:
            print("\n=== Search Space for DG ===")
            print(f"Decision mode: {decision}")
            if decision == "P":
                print(f"Fixed buses: {candidates}")
            else:
                print(f"Position: {position_mode} | {len(candidates)} candidates")
            print(f"Number of DGs: {n_dg}")
            print(f"Active power: [{P_min}, {P_max}] MW")
            
            if q_mode == "zero":
                print("Reactive: Q = 0")
            elif q_mode == "pf":
                print(f"Reactive: via power factor = {pf}")
            else:  # q_mode == "limits"
                print(f"Reactive: [{Q_min}, {Q_max}] MVAr")
    
        return self


    def search_space_bounds(self, optimize_Q=False):
        """Returns bounds (lb, ub) of the decision vector."""
        if not hasattr(self, 'search_space_dg'):
            raise ValueError("Call define_search_space() first.")
        
        cfg = self.search_space_dg
        n_dg = cfg["n_dg"]
        lb, ub = [], []
        
        # If optimizing position, add bounds for indices
        if cfg["decision"] == "pos_P":
            n_candidates = len(cfg["candidates"])
            lb += [0] * n_dg
            ub += [n_candidates - 1] * n_dg
        
        # Bounds for active power
        lb += [cfg["P_min"]] * n_dg
        ub += [cfg["P_max"]] * n_dg
        
        # Bounds for reactive power (if optimizing Q)
        if optimize_Q and cfg["q_mode"] == "limits":
            lb += [cfg["Q_min"]] * n_dg
            ub += [cfg["Q_max"]] * n_dg
        
        return np.array(lb), np.array(ub)


    def apply_dg(self, x, optimize_Q=False, clear=True):
        """Apply solution x to the network (updates P_dg and Q_dg).
        
        Structure of x:
            decision="P":      x = [P1, ..., Pn] (+ Q if optimize_Q)
            decision="pos_P":  x = [pos1, ..., posn, P1, ..., Pn] (+ Q if optimize_Q)
        """
        if not hasattr(self, 'search_space_dg'):
            raise ValueError("Call define_search_space() first.")
        
        cfg = self.search_space_dg
        n_dg = cfg["n_dg"]
        x = np.asarray(x).ravel()
        
        # Extract buses
        if cfg["decision"] == "P":
            # Fixed buses
            buses = cfg["candidates"]
            idx_P = 0
        else:
            # Variable buses
            candidates = cfg["candidates"]
            indices = np.clip(np.round(x[:n_dg]).astype(int), 0, len(candidates) - 1)
            buses = [candidates[i] for i in indices]
            idx_P = n_dg
        
        # Extract active powers
        P = np.clip(x[idx_P:idx_P + n_dg], cfg["P_min"], cfg["P_max"])
        
        # Calculate reactive powers
        if cfg["q_mode"] == "limits" and optimize_Q:
            idx_Q = idx_P + n_dg
            Q = np.clip(x[idx_Q:idx_Q + n_dg], cfg["Q_min"], cfg["Q_max"])
        elif cfg["q_mode"] == "pf":
            pf = np.clip(cfg["pf"], 0.01, 1.0)
            Q = P * np.tan(np.arccos(pf))
        else:  # q_mode == "zero"
            Q = np.zeros(n_dg)
        
        # Clear and apply
        if clear:
            self.P_dg[:] = 0.0
            self.Q_dg[:] = 0.0
        
        for i, bus in enumerate(buses):
            self.P_dg[bus] += P[i]
            self.Q_dg[bus] += Q[i]
        
        return buses, P, Q
