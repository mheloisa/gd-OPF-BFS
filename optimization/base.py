from abc import ABC, abstractmethod
import matplotlib.pyplot as plt

class MetaheuristicBase(ABC):
    """Abstract base class for metaheuristic optimization algorithms."""

    def __init__(self, objective_function, D_continuous, D_discrete, 
                 lb_cont, ub_cont, ub_disc, population_size, max_iter):
            
        self.objective_function = objective_function
        self.D_continuous = D_continuous
        self.D_discrete = D_discrete
        self.lb_cont = lb_cont
        self.ub_cont = ub_cont
        self.ub_disc = ub_disc
        self.population_size = population_size
        self.max_iterations = max_iter

        
        self.best_solution = None
        self.best_fitness = float('inf')
        self.convergence_history = []

    @abstractmethod
    def optimize(self, verbose=False):
        """Run the optimization process."""
        pass

    def plot_convergence(self, history=None):
        """Plot the convergence history.
            """
        if history is None:
            history = self.convergence_history
        plt.figure(figsize=(12, 7))
        plt.semilogy(history, linewidth=2, color='blue')
        plt.title(f'Convergence of {self.__class__.__name__}', fontsize=16)
        plt.xlabel('Iteration', fontsize=16)
        plt.ylabel('Best Fitness', fontsize=16)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        plt.show()