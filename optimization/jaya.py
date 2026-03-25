import numpy as np
import matplotlib.pyplot as plt
import time

from .base import MetaheuristicBase

class JAYA_Optimizer(MetaheuristicBase):
    """
    JAYA Algorithm: parameter-free optimization algorithm.
    
    Reference:
    Rao, R. V. (2016). Jaya: A simple and new optimization algorithm for 
    solving constrained and unconstrained optimization problems..
    """
    
    def __init__(self, 
                 objective_function,
                 D_continuous,
                 D_discrete,
                 lb_cont,
                 ub_cont,
                 ub_disc,
                 population_size,
                 max_iterations):
        """
        
        Parameters:
        -----------
        objective_function : function
            Objective function to minimize or maximize. Should accept a dict with keys 
            'continuous' and 'discrete'.
        D_continuous : int
            Number of continuous variables
        D_discrete : int
            Number of discrete variables
        lb_cont : float
            Lower limit of continuous variables
        ub_cont : float
            Upper limit of continuous variables
        ub_disc : int
            Upper limit of discrete variables (integer)
        population_size : int
            Size of the population
        max_iterations : int
            Maximum number of iterations
        """

        super().__init__(objective_function, D_continuous, D_discrete, lb_cont, ub_cont,
                          ub_disc, population_size, max_iterations)
        
        self.D_total = D_continuous + D_discrete
        
        # Build full bounds
        self.lb_full = np.array([lb_cont] * D_continuous + [1] * D_discrete)
        self.ub_full = np.array([ub_cont] * D_continuous + [ub_disc] * D_discrete)
        
        self.convergence_history = []
        
    def decode_solution(self, solution_vector):
        """
        Decode internal vector to continuous and discrete variables.
        
        Parameters:
        -----------
        solution_vector : array
            Vector with all variables (continuous followed by discrete)
            
        Returns:
        --------
        dict with 'continuous' (array) and 'discrete' (array of integers)
        """
        cont_part = solution_vector[:self.D_continuous]
        disc_part_continuous = solution_vector[self.D_continuous:]
        
        # Round and ensure bounds for discrete variables
        disc_part_integer = np.round(disc_part_continuous).astype(int)
        disc_part_integer = np.clip(disc_part_integer, 1, self.ub_disc)
        
        return {'continuous': cont_part, 'discrete': disc_part_integer}
    
    def initialize_population(self):
        """Initialize population randomly."""  
        population = self.lb_full + np.random.rand(self.population_size, self.D_total) * (self.ub_full - self.lb_full)
        return population
    
    def evaluate_population(self, population):
        """Evaluate the objective function for the entire population."""
        fitness = np.array([
            self.objective_function(self.decode_solution(ind)) 
            for ind in population
        ])
        return fitness
    
    def get_best_worst(self, fitness):
        """Get indices of best and worst solutions."""
        best_idx = np.argmin(fitness)
        worst_idx = np.argmax(fitness)

        return best_idx, worst_idx
    
    def update_solution(self, population, fitness):
        """
        Update solutions using JAYA equation:
        X'(j,k,i) = X(j,k,i) + r1(j,i)[X(j,best,i) - |X(j,k,i)|] 
                              - r2(j,i)[X(j,worst,i) - |X(j,k,i)|]
        """
        best_idx, worst_idx = self.get_best_worst(fitness)
        best_solution = population[best_idx]
        worst_solution = population[worst_idx]
        
        new_population = np.zeros_like(population)
        
        for k in range(self.population_size):
            # Random numbers for each variable
            r1 = np.random.random(self.D_total)
            r2 = np.random.random(self.D_total)
            
            # Jaya equation
            new_population[k] = (
                population[k] + 
                r1 * (best_solution - np.abs(population[k])) -
                r2 * (worst_solution - np.abs(population[k]))
            )
            
            # Ensure within bounds
            new_population[k] = np.clip(new_population[k], self.lb_full, self.ub_full)
        
        return new_population
    
    def optimize(self, verbose=True):
        """
        Runs Jaya optimization.
        
        Parameters:
        -----------
        verbose : bool
            If True, displays progress
            
        Returns:
        --------
        best_solution : dict
            Best solution found {'continuous': array, 'discrete': array}
        best_fitness : float
            Value of the objective function at the best solution
        convergence_history : list
            History of the best fitness at each iteration
        """
        start_time = time.time()
        
        # Initialize the population
        population = self.initialize_population()
        fitness = self.evaluate_population(population)
        
        # Identify the best initial solution
        best_idx, _ = self.get_best_worst(fitness)
        global_best_internal = population[best_idx].copy()
        self.best_fitness = fitness[best_idx]
        
        if verbose:
            print("="*80)
            print("                    JAYA ALGORITHM - OPTIMIZATION")
            print("="*80)
            print(f"Continuous Variables: {self.D_continuous}")
            print(f"Discrete Variables: {self.D_discrete}")
            print(f"Total Variables: {self.D_total}")
            print(f"Population Size: {self.population_size}")
            print(f"NNumber of Iterations: {self.max_iterations}")
            print(f"Best initial fitness: {self.best_fitness:.10f}")
            print("="*80 + "\n")
        
        # Main loop
        for iteration in range(self.max_iterations):
            # Update solutions
            new_population = self.update_solution(population, fitness)
            new_fitness = self.evaluate_population(new_population)
            
            # Greedy selection: accept only if it improves
            for k in range(self.population_size):
                if new_fitness[k] < fitness[k]:
                    population[k] = new_population[k]
                    fitness[k] = new_fitness[k]
            
            # Update global best
            best_idx, _ = self.get_best_worst(fitness)
            if fitness[best_idx] < self.best_fitness:
                global_best_internal = population[best_idx].copy()
                self.best_fitness = fitness[best_idx]
        
            self.convergence_history.append(self.best_fitness)
            
            if verbose and ((iteration + 1) % 100 == 0 or iteration == 0):
                print(f"Iteração {iteration + 1}/{self.max_iterations}: Melhor Fitness = {self.best_fitness:.10f}")
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Decodifica melhor solução
        self.best_solution = self.decode_solution(global_best_internal)
        
        return self.best_solution, self.best_fitness, self.convergence_history
    
    def plot_convergence(self):
        """Plota o gráfico de convergência."""
        plt.figure(figsize=(12, 7))
        plt.semilogy(self.convergence_history, linewidth=2, color='blue')
        plt.title('Gráfico de Convergência do Algoritmo Jaya', fontsize=16)
        plt.xlabel('Iteração', fontsize=16)
        plt.ylabel('Fitness', fontsize=16)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        plt.show()
