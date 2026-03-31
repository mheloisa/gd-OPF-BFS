import numpy as np
from .base import MetaheuristicBase

def repair_unique(vec, k):
        """ Repair discrete vector to avoid duplicates"""

        vec = np.clip(np.asarray(vec, dtype=int), 1, k).copy()

        used = set()
        dup_idx = []
        for i, v in enumerate(vec):
            if v in used:
                dup_idx.append(i)
            else:
                used.add(v)

        if not dup_idx:
            return vec

        available = list(set(range(1, k+1)) - used)
        np.random.shuffle(available)

        for i in dup_idx:
            # como k >> n no seu caso, normalmente sempre haverá disponível
            vec[i] = available.pop() if available else np.random.randint(1, k+1)

        return vec


class Particle:
    def __init__(self, m, n, x_min, x_max, k, obj_func):
        # m: número de variáveis contínuas, n: número de variáveis discretas, k: valores possíveis discretos
        # x_min, x_max: limites contínuos, obj_func: função objetivo
        self.m = m
        self.n = n
        self.x_min, self.x_max = x_min, x_max
        self.k = k
        self.position_cont = np.random.uniform(x_min, x_max, m)
        self.position_disc = np.random.randint(1, k+1, n)
        self.velocity_cont = np.zeros(m)
        self.velocity_disc = np.zeros(n)
        self.best_position_cont = np.copy(self.position_cont)
        self.best_position_disc = np.random.choice(np.arange(1, k+1), size=n, replace=False)
        self.best_value = obj_func(self.get_position())
        self.obj_func = obj_func

    def get_position(self):
        return {
        'continuous': self.position_cont,
        'discrete': self.position_disc
    }

    def update_personal_best(self):
        value = self.obj_func(self.get_position())
        if value < self.best_value:
            self.best_value = value
            self.best_position_cont = np.copy(self.position_cont)
            self.best_position_disc = np.copy(self.position_disc)
    
class PSO_Optimizer(MetaheuristicBase):
    """ Particle Swarm Optimization for mixed continuous-discrete problems."""
    def __init__(self, obj_func, m, n, x_min, x_max, k, num_particles=30, w=0.7, c1=1.5, c2=1.5, max_iter=100):
        
        super().__init__(obj_func, m, n, x_min, x_max, k, num_particles, max_iter)
        
        self.m = m
        self.n = n
        self.x_min = x_min
        self.x_max = x_max
        self.k = k
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.swarm = [Particle(m, n, x_min, x_max, k, obj_func) for _ in range(num_particles)]
        self.gbest_value = float('inf')
        self.gbest_cont = None
        self.gbest_disc = None
        self.history = []
        self._update_global_best()

    def _update_global_best(self):
        for p in self.swarm:
            if p.best_value < self.gbest_value:
                self.gbest_value = p.best_value
                self.gbest_cont = np.copy(p.best_position_cont)
                self.gbest_disc = np.copy(p.best_position_disc)


    def optimize(self, verbose=False):
        """Run the PSO optimization process."""

        for iter in range(self.max_iter):
            for p in self.swarm:
                # Update continuous variables
                r1 = np.random.rand(self.m)
                r2 = np.random.rand(self.m)
                p.velocity_cont = (
                    self.w * p.velocity_cont +
                    self.c1 * r1 * (p.best_position_cont - p.position_cont) +
                    self.c2 * r2 * (self.gbest_cont - p.position_cont)
                )
                p.position_cont += p.velocity_cont
                # Clamp to limits
                p.position_cont = np.clip(p.position_cont, self.x_min, self.x_max)

                # Update discrete variables (using a velocity-based probability for bit flips or changes)
                r1 = np.random.rand(self.n)
                r2 = np.random.rand(self.n)
                p.velocity_disc = (
                    self.w * p.velocity_disc +
                    self.c1 * r1 * (p.best_position_disc - p.position_disc) +
                    self.c2 * r2 * (self.gbest_disc - p.position_disc)
                )
                # For discrete variables, map velocity to change decision
                new_pos_disc = p.position_disc + np.round(p.velocity_disc).astype(int)
                # Clamp and wrap to allowed discrete values
                new_pos_disc = np.clip(new_pos_disc, 1, self.k) 
                p.position_disc = repair_unique(new_pos_disc, self.k)

                # Update personal best
                p.update_personal_best()
            # Update global best
            self._update_global_best()
            self.history.append(self.gbest_value)

            if verbose and ((iter + 1) % 100 == 0 or iter ==0):
                print(f"Iteration {iter+1}/{self.max_iter}: Best Fitness = {self.gbest_value:.6f}")

        best_solution = {
        'continuous': self.gbest_cont,
        'discrete': self.gbest_disc
    }
        # Update base class attributes
        self.best_solution = best_solution
        self.best_fitness = self.gbest_value
        self.convergence_history = self.history

        return best_solution, self.gbest_value, self.history
