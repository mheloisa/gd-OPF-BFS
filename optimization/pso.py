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
    def __init__(self, D_continuous, D_discrete, lb_cont, ub_cont, ub_disc, objective_function):
        # m: número de variáveis contínuas, n: número de variáveis discretas, k: valores possíveis discretos
        # x_min, x_max: limites contínuos, objective_function: função objetivo
        self.D_continuous = D_continuous
        self.D_discrete = D_discrete
        self.lb_cont, self.ub_cont = lb_cont, ub_cont
        self.ub_disc = ub_disc
        self.position_cont = np.random.uniform(lb_cont, ub_cont, D_continuous)
        self.position_disc = np.random.randint(1, ub_disc+1, D_discrete)
        self.velocity_cont = np.zeros(D_continuous)
        self.velocity_disc = np.zeros(D_discrete)
        self.best_position_cont = np.copy(self.position_cont)
        self.best_position_disc = np.random.choice(np.arange(1, self.ub_disc+1), size=self.D_discrete, replace=False)
        self.best_value = objective_function(self.get_position())
        self.objective_function = objective_function

    def get_position(self):
        return {
        'continuous': self.position_cont,
        'discrete': self.position_disc
    }

    def update_personal_best(self):
        value = self.objective_function(self.get_position())
        if value < self.best_value:
            self.best_value = value
            self.best_position_cont = np.copy(self.position_cont)
            self.best_position_disc = np.copy(self.position_disc)
    
class PSO_Optimizer(MetaheuristicBase):
    """ Particle Swarm Optimization for mixed continuous-discrete problems."""
    def __init__(self, objective_function, D_continuous, D_discrete, lb_cont, ub_cont, ub_disc, 
                 num_particles=30, w=0.7, c1=1.5, c2=1.5, max_iter=100, enforce_unique_discrete=True):
        
        super().__init__(objective_function, D_continuous, D_discrete, lb_cont, ub_cont, ub_disc, num_particles, max_iter)
        
        self.enforce_unique_discrete = enforce_unique_discrete
        self.D_continuous = D_continuous
        self.D_discrete = D_discrete
        self.lb_cont = lb_cont
        self.ub_cont = ub_cont
        self.ub_disc = int(ub_disc)
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.swarm = [Particle(D_continuous, D_discrete, lb_cont, ub_cont, ub_disc, objective_function) for _ in range(num_particles)]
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
                r1 = np.random.rand(self.D_continuous)
                r2 = np.random.rand(self.D_continuous)
                p.velocity_cont = (
                    self.w * p.velocity_cont +
                    self.c1 * r1 * (p.best_position_cont - p.position_cont) +
                    self.c2 * r2 * (self.gbest_cont - p.position_cont)
                )
                p.position_cont += p.velocity_cont
                # Clamp to limits
                p.position_cont = np.clip(p.position_cont, self.lb_cont, self.ub_cont)

                # Update discrete variables (using a velocity-based probability for bit flips or changes)
                r1 = np.random.rand(self.D_discrete)
                r2 = np.random.rand(self.D_discrete)
                p.velocity_disc = (
                    self.w * p.velocity_disc +
                    self.c1 * r1 * (p.best_position_disc - p.position_disc) +
                    self.c2 * r2 * (self.gbest_disc - p.position_disc)
                )
                # For discrete variables, map velocity to change decision
                new_pos_disc = p.position_disc + np.round(p.velocity_disc).astype(int)
                # Clamp and wrap to allowed discrete values
                new_pos_disc = np.clip(new_pos_disc, 1, self.ub_disc).astype(int)
                if self.enforce_unique_discrete:
                    p.position_disc = repair_unique(new_pos_disc, self.ub_disc)
                else:
                    p.position_disc = new_pos_disc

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
