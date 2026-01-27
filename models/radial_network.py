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
    - R_ohm: Resistance of the branch [Ohm].
    - X_ohm: Reactance of the branch [Ohm].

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
