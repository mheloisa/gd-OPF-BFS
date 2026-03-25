'''
LMO (otimização baseada na média logaritma) programada em Python por
Benemar A. Souza em outubro de 2025 para resolver problemas de otimização
contínua, combinatória ou mista.

Referência:
Dagal, I., Harrison, A., Mbasso, W.F. et al.
Logarithmic mean optimization a metaheuristic algorithm for global and
case specific energy optimization. Sci Rep 15, 18155 (2025).
https://doi.org/10.1038/s41598-025-00594-2.
'''

import numpy as np
import math
import matplotlib.pyplot as plt
import time

from .base import MetaheuristicBase

class LMO_Optimizer(MetaheuristicBase):
    """
    Logarithmic Mean-Based Optimization (LMO) for mized optimzation problems.
    
    Reference:
    Dagal, I., Harrison, A., Mbasso, W.F. et al.
    Logarithmic mean optimization a metaheuristic algorithm for global and
    case specific energy optimization. Sci Rep 15, 18155 (2025)
    """

    def __init__(self, objective_function, D_continuous, D_discrete, lb_cont,
                 ub_cont, ub_disc, population_size, max_iterations, beta=1.0):
        
        super().__init__(objective_function, D_continuous, D_discrete, lb_cont, ub_cont, ub_disc, population_size, max_iterations, beta)
        
        self.beta = self.beta
        self.D_total = self.D_continuous + self.D_discrete

        self.lb_full = np.array([lb_cont] * D_continuous + [1] * D_discrete)
        self.ub_full = np.array([ub_cont] * D_continuous + [ub_disc] * D_discrete)

    def decode_solution(self, solution_vector):
        cont_part = solution_vector[:self.D_continuous]
        disc_part_continuous = solution_vector[self.D_continuous:]
        
        disc_part_integer = np.round(disc_part_continuous).astype(int)
        disc_part_integer = np.clip(disc_part_integer, 1, self.ub_disc)
        
        return {'continuous': cont_part, 'discrete': disc_part_integer}

    def logarithmic_mean(self,xi, xj):
        D = len(xi)
        L = np.zeros(D)
        for k in range(D):
            x_i = xi[k]
            x_j = xj[k]
            if np.abs(x_i - x_j) < 1e-9:
                L[k] = x_i
            else:
                num = np.log(np.abs(x_i) + 1e-9) - np.log(np.abs(x_j) + 1e-9)
                den = x_i - x_j
                L[k] = num / den
        return L
    
    def optimize(self, verbose=False):

        """Run the LMO optimization process."""

        self.convergence_history = []

        # A população interna é sempre contínua
        pop = self.lb_full + np.random.rand(self.population_size, self.D_total) * (self.ub_full - self.lb_full)
        fitness = np.array([self.objective_function(self.decode_solution(ind)) for ind in pop])
        
        best_idx = np.argmin(fitness)
        x_best_internal = pop[best_idx].copy()
        self.f_best = fitness[best_idx]
        

        for t in range(1, self.max_iterations + 1):
            indices = np.random.permutation(self.population_size)   
            
            for i in range(self.population_size):
                xi = pop[i]
                xj = pop[indices[i]]
                
                L_val = self.logarithmic_mean(xi, xj)
                
                rand_val = np.random.rand(self.D_total)
                perturbation = self.beta * (rand_val - 0.5) * (self.ub_full - self.lb_full)
                
                x_new_internal = L_val + perturbation
                
                alpha_t = t / self.max_iterations
                x_final_internal = (1 - alpha_t) * x_new_internal + alpha_t * x_best_internal
                x_final_internal = np.clip(x_final_internal, self.lb_full, self.ub_full)
                
                decoded_final = self.decode_solution(x_final_internal)
                f_final = self.objective_function(decoded_final)
                
                worst_idx = np.argmax(fitness)
                if f_final < fitness[worst_idx]:
                    pop[worst_idx] = x_final_internal
                    fitness[worst_idx] = f_final
                    
                    if f_final < self.f_best:
                        x_best_internal = x_final_internal.copy()
                        f_best = f_final
            
            self.convergence_history.append(self.f_best/1e6)

            if verbose and (t % 100 == 0 or t == self.max_iterations):
                print(f"Iteração {t}/{self.max_iterations}: Melhor Fitness = {self.f_best:.10f}")
                
        self.best_solution_decoded = self.decode_solution(x_best_internal)
        return self.best_solution_decoded, self.f_best, self.convergence_history

    def plot_convergence(history):
        plt.figure(figsize=(12, 7))
        plt.semilogy(history, linewidth=2)
        plt.title('Gráfico de Convergência do LMO', fontsize=16)
        plt.xlabel('Iteração', fontsize=16)
        plt.ylabel('Perdas em MW', fontsize=16)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.show()

