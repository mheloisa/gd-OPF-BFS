from pathlib import Path
import time
import numpy as np

from models.radial_network import radialNetwork
from power_flow.power_sum import PowerFlowBFS
from objectives.obj_functions import LossMinimizationObjective
from optimization.lmo import LMO_Optimizer
from optimization.pso import PSO_Optimizer
from optimization.jaya import JAYA_Optimizer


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
    optimizer_name = "LMO"  # Options: "PSO", "JAYA", "LMO"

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

    N_POP = 100
    MAX_ITER = 1000

    print(f"Population: {N_POP}")
    print(f"Iterations: {MAX_ITER}")
    print(f"Continuous vars: {opt_params['D_continuous']}")
    print(f"Discrete vars: {opt_params['D_discrete']}")

    if optimizer_name == "LMO":
        optimizer = LMO_Optimizer(
            objective_function=objective,
            D_continuous=opt_params["D_continuous"],
            D_discrete=opt_params["D_discrete"],
            lb_cont=opt_params["lb_cont"],
            ub_cont=opt_params["ub_cont"],
            ub_disc=opt_params["ub_disc"],
            population_size=N_POP,
            max_iterations=MAX_ITER,
            beta=1.0
        )
    
    elif optimizer_name == "PSO":
        optimizer = PSO_Optimizer(
            obj_func=objective,
            m=opt_params["D_continuous"],
            n=opt_params["D_discrete"],
            x_min=opt_params["lb_cont"],
            x_max=opt_params["ub_cont"],
            k=opt_params["ub_disc"],
            num_particles=N_POP,
            max_iter=MAX_ITER,
            w=0.7,
            c1=1.5,
            c2=1.5
        )
    
    elif optimizer_name == "JAYA":
        optimizer = JAYA_Optimizer(
            objective_function=objective,
            D_continuous=opt_params["D_continuous"],
            D_discrete=opt_params["D_discrete"],
            lb_cont=opt_params["lb_cont"],
            ub_cont=opt_params["ub_cont"],
            ub_disc=opt_params["ub_disc"],
            population_size=N_POP,
            max_iterations=MAX_ITER
        )

    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    # Run optimization
    start_time = time.time()
    best_solution, best_fitness, history = optimizer.optimize(verbose=True)
    end_time = time.time()
    execution_time = end_time - start_time

    print("\n" + "="*60)
    print("Results Analysis")
    print("="*60)

    # Apply best solution
    buses, P, Q = feeder.apply_dg_from_optimizer(best_solution)
    losses_opt = pf_solver.solve_power_flow(feeder, verbose=False)

    # Calculate metrics
    total_gen = float(np.sum(P))
    reduction_abs = losses_base - losses_opt
    reduction_pct = 100 * reduction_abs / losses_base

    print(f"\n--- {optimizer_name} Optimization Results ---")
    print(f"Execution time: {execution_time:.2f} seconds ({execution_time/60:.2f} minutes)")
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

    # Voltage profile
    V_pu = pf_solver.V_mag / feeder.V_base
    idx = np.arange(feeder.n_bus) != feeder.slack_bus
    V_valid = V_pu[idx]
    V_valid = V_valid[np.isfinite(V_valid) & (V_valid > 0)]
    
    if V_valid.size:
        print(f"\n--- Voltage Profile (p.u.) ---")
        print(f"V_min = {V_valid.min():.4f} pu")
        print(f"V_max = {V_valid.max():.4f} pu")

    print("\n" + "="*60)
    print("Optimization Complete")
    print("="*60)   
    
    # Plot convergence
    optimizer.plot_convergence(history)

if __name__ == "__main__":
    main()