from objectives.obj_functions import BenchmarkFunctions
from optimization.lmo import LMO_Optimizer
from optimization.pso import PSO_Optimizer
from optimization.jaya import JAYA_Optimizer
from utils.statistical_analysis import MultipleRunAnalysis
import numpy as np


class DummyBenchmarkNetwork:
    """
    Adapter to reuse MultipleRunAnalysis without changing its code.
    Stores the latest decoded solution and exposes the attributes/methods
    expected by the analysis class.
    """
    def __init__(self, D_continuous, D_discrete):
        self.D_continuous = D_continuous
        self.D_discrete = D_discrete
        self.n_bus = 2
        self.slack_bus = 0
        self.V_base = np.ones(self.n_bus, dtype=float)
        self.last_solution = None

    def apply_dg_from_optimizer(self, solution_dict):
        self.last_solution = {
            'continuous': np.asarray(solution_dict['continuous'], dtype=float),
            'discrete': np.asarray(solution_dict['discrete'], dtype=int)
        }

        buses = self.last_solution['discrete']
        P = self.last_solution['continuous']
        Q = np.zeros_like(P, dtype=float)
        return buses, P, Q


class DummyBenchmarkSolver:
    """
    Adapter to emulate the interface expected by MultipleRunAnalysis.
    Returns the benchmark value in solve_power_flow().
    """
    def __init__(self, benchmark_function):
        self.benchmark_function = benchmark_function
        self.V_mag = np.ones(2, dtype=float)

    def solve_power_flow(self, network, verbose=False):
        if network.last_solution is None:
            raise ValueError("No solution stored in DummyBenchmarkNetwork.")

        value = float(self.benchmark_function(network.last_solution))

        # fictitious voltage profile only to satisfy MultipleRunAnalysis
        self.V_mag = np.ones(network.n_bus, dtype=float)

        return value


def build_optimizer_config(optimizer_name, N_POP, MAX_ITER):
    if optimizer_name == "LMO":
        return LMO_Optimizer, {
            'population_size': N_POP,
            'max_iterations': MAX_ITER,
            'beta': 1.0
        }

    elif optimizer_name == "PSO":
        return PSO_Optimizer, {
            'num_particles': N_POP,
            'max_iter': MAX_ITER,
            'w': 0.7,
            'c1': 1.5,
            'c2': 1.5,
            'enforce_unique_discrete': False
        }

    elif optimizer_name == "JAYA":
        return JAYA_Optimizer, {
            'population_size': N_POP,
            'max_iterations': MAX_ITER
        }

    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def main():
    # Select optimizer
    optimizer_name = "JAYA"   # "PSO", "JAYA", "LMO"

    # Select function
    function_name = "rastrigin"  # "ackley", "rastrigin"

    # CONFIGURATION
    if function_name == "ackley":
        D_continuous = 5
        D_discrete = 5
        lb_cont = -32
        ub_cont = 32
        ub_disc = 64
    elif function_name == "rastrigin":
        D_continuous = 5
        D_discrete = 5
        lb_cont = -50
        ub_cont = 50
        ub_disc = 100
    else:
        raise ValueError(f"Unknown function: {function_name}")

    N_RUNS = 30
    N_POP = 100
    MAX_ITER = 1000

    print(f"Population: {N_POP}")
    print(f"Iterations: {MAX_ITER}")
    print(f"Continuous vars: {D_continuous}")
    print(f"Discrete vars: {D_discrete}")

    benchmark = BenchmarkFunctions(func_name=function_name, use_discrete=True)

    optimizer_class, optimizer_kwargs = build_optimizer_config(
        optimizer_name, N_POP, MAX_ITER
    )

    dummy_network = DummyBenchmarkNetwork(D_continuous, D_discrete)
    dummy_solver = DummyBenchmarkSolver(benchmark)

    analysis = MultipleRunAnalysis(
        network=dummy_network,
        power_flow_solver=dummy_solver,
        objective_function=benchmark,
        opt_params={
            'D_continuous': D_continuous,
            'D_discrete': D_discrete,
            'lb_cont': lb_cont,
            'ub_cont': ub_cont,
            'ub_disc': ub_disc
        },
        optimizer_class=optimizer_class,
        optimizer_kwargs=optimizer_kwargs
    )

    stats = analysis.run_multiple_times(n_runs=N_RUNS, verbose=True)
    best_solution = analysis.best_overall_solution
    best_idx = analysis.best_overall_idx

    print("\n=======================================================")
    print(f"      STATISTICAL FINAL REPORT {optimizer_name}")
    print(f"      FUNCTION {function_name}")
    print("=======================================================")

    print(f"\nBest value over all runs: {analysis.results['best_fitness'][best_idx]:.10f}")
    print(f"Mean objective value:     {stats['fitness']['mean']:.10f}")
    print(f"Median objective value:   {stats['fitness']['median']:.10f}")
    print(f"Std objective value:      {stats['fitness']['std']:.10f}")

    print(f"\nBest Continuous Variables (m = {D_continuous}):")
    print(best_solution['continuous'])

    print(f"\nBest Discrete Variables (n = {D_discrete}):")
    print(best_solution['discrete'])


    analysis.plot_convergence_comparison(
        n_samples=10,
        save_path=f"results_{function_name}_{optimizer_name}_convergence_multi.png"
    )

    df = analysis.export_to_csv(
        f"results_{function_name}_{optimizer_name}_statistical.csv"
    )

    print(f"\nData preview:")
    print(df.head())

    print(f"\nStats summary:")
    print(df.describe())


if __name__ == "__main__":
    main()