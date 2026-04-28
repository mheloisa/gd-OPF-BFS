from pathlib import Path
import time
import numpy as np

from models.radial_network import radialNetwork
from power_flow.power_sum import PowerFlowBFS
from objectives.obj_functions import LossMinimizationObjective
from optimization.lmo import LMO_Optimizer
from optimization.pso import PSO_Optimizer
from optimization.jaya import JAYA_Optimizer
from utils.statistical_analysis import MultipleRunAnalysis


def main():
    base_dir = Path(__file__).resolve().parent
    feeder_file = base_dir / "data" / "Rede417barrasAdaptado.txt"

    feeder = radialNetwork(feeder_file)

    print("n_bus =", feeder.n_bus)
    print("n_branches =", len(feeder.branches))
    print("children[0] =", feeder.children[0])

    pf_solver = PowerFlowBFS(feeder, tol=1e-3, max_iter=100)

    total_load_p = float(np.sum(feeder.P_load))
    total_load_q = float(np.sum(feeder.Q_load))
    losses_base = pf_solver.solve_power_flow(feeder, verbose=False)

    print("\n=== INFORMATIONS OF THE NETWORK ===")
    print(f"Total active load: {total_load_p:.3f} MW")
    print(f"Total reactive load: {total_load_q:.3f} Mvar")
    print(f"Active power losses (base case): {losses_base:.3f} MW")

    # Define search space
    n_dg = 10
    penetration_limit = 0.30 * total_load_p

    feeder.define_search_space(
        candidate_buses=None,
        P_min = 0.0,
        P_max = penetration_limit / n_dg,
        n_dg=n_dg,
        decision="pos_P",
        position_mode="free",
        q_mode="pf",
        verbose=True
    )

    # Select optimizer
    optimizer_name = "PSO"  # Options: "PSO", "JAYA", "LMO"

    # Get optimization parameters
    opt_params = feeder.get_optimization_parameters(optimize_Q=False)

    # Create objective function
    objective = LossMinimizationObjective(
        network=feeder,
        power_flow_solver=pf_solver,
        penetration_limit=penetration_limit,
        V_min=0.95,
        V_max=1.05
    )

    # CONFIGURATION
    N_RUNS = 100
    N_POP = 100
    MAX_ITER = 1000

    print(f"Population: {N_POP}")
    print(f"Iterations: {MAX_ITER}")
    print(f"Continuous vars: {opt_params['D_continuous']}")
    print(f"Discrete vars: {opt_params['D_discrete']}")

    if optimizer_name == "LMO":
        optimizer_class = LMO_Optimizer
        optimizer_kwargs = {
            'population_size': N_POP,
            'max_iterations': MAX_ITER,
            'beta': 1.0
        }
    
    elif optimizer_name == "PSO":
        optimizer_class = PSO_Optimizer
        optimizer_kwargs = {
            'num_particles': N_POP,
            'max_iter': MAX_ITER,
            'w': 0.7,
            'c1': 1.5,
            'c2': 1.5,
            'enforce_unique_discrete': True
        }
    
    elif optimizer_name == "JAYA":
        optimizer_class = JAYA_Optimizer
        optimizer_kwargs = {
            'population_size': N_POP,
            'max_iterations': MAX_ITER
        }

    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    # Run analysis
    analysis = MultipleRunAnalysis(
        network=feeder,
        power_flow_solver=pf_solver,
        objective_function=objective,
        opt_params=opt_params,
        optimizer_class=optimizer_class,
        optimizer_kwargs=optimizer_kwargs
    )
    # Run multiple times and get stats
    stats = analysis.run_multiple_times(n_runs=N_RUNS, verbose=True)

    print("\n" + "="*60)
    print("Results Analysis")
    print("="*60)

    # Boxplot
    analysis.plot_boxplot(save_path=f'results_{optimizer_name}_boxplot.png')

    # Convergence comparison
    analysis.plot_convergence_comparison(
        n_samples=10, 
        save_path=f'results_{optimizer_name}_convergence_multi.png'
    )

    # Export results
    df = analysis.export_to_csv(f'results_{optimizer_name}_statistical.csv')
    print(f"\nData preview:")
    print(df.head())
    print(f"\nStats summary:")
    print(df.describe())

    # Apply best solution
    best_solution = analysis.best_overall_solution
    buses, P, Q = feeder.apply_dg_from_optimizer(best_solution)
    losses_opt = pf_solver.solve_power_flow(feeder, verbose=False)

    # Calculate metrics
    total_gen = float(np.sum(P))
    reduction_abs = losses_base - losses_opt
    reduction_pct = 100 * reduction_abs / losses_base

    print(f"\n--- {optimizer_name} Optimization Results ---")
    print(f"Total DG power: {total_gen:.3f} MW ({100*total_gen/total_load_p:.1f}% of load)")
    print(f"Penetration limit: {penetration_limit:.3f} MW")
    print(f"\nLosses without DG: {losses_base:.3f} MW")
    print(f"Losses with DG: {losses_opt:.3f} MW")
    print(f"Reduction: {reduction_abs:.3f} MW ({reduction_pct:.2f}%)")

    print(f"\n--- DG Allocation ---")
    print("BUS  |  P_DG (MW)")
    print("-" * 20)
    order = np.argsort(buses)
    for j in order:
        print(f"{int(buses[j]):>4}  |  {float(P[j]):>8.3f}") 

if __name__ == "__main__":
    main()