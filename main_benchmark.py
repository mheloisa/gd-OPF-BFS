from objectives.obj_functions import BenchmarkFunctions
from optimization.lmo import LMO_Optimizer
from optimization.pso import PSO_Optimizer
from optimization.jaya import JAYA_Optimizer
import time
from utils.statistical_analysis import MultipleRunAnalysis

def main():
    # Select optimizer
    optimizer_name = "LMO"  # Options: "PSO", "JAYA", "LMO"

    # Select function
    function_name = "ackley"  # Options: "ackley", "rastrigin"

    # CONFIGURATION
    D_continuous = 5
    D_discrete = 5
    lb_cont = -32
    ub_cont = 32
    ub_disc = 64
    N_RUNS = 30
    N_POP = 100
    MAX_ITER = 1000

    print(f"Population: {N_POP}")
    print(f"Iterations: {MAX_ITER}")
    print(f"Continuous vars: {D_continuous}")
    print(f"Discrete vars: {D_discrete}")

    # Create benchmark function instance
    benchmark = BenchmarkFunctions(func_name=function_name, use_discrete=True)

    if optimizer_name == "LMO":
        optimizer = LMO_Optimizer(
            objective_function=benchmark,
            D_continuous=D_continuous,
            D_discrete=D_discrete,
            lb_cont=lb_cont,
            ub_cont=ub_cont,
            ub_disc=ub_disc,
            population_size=N_POP,
            max_iterations=MAX_ITER,
            beta=1.0
        )    
    
    elif optimizer_name == "PSO":
        optimizer = PSO_Optimizer(
            objective_function=benchmark,
            D_continuous=D_continuous,
            D_discrete=D_discrete,
            lb_cont=lb_cont,
            ub_cont=ub_cont,
            ub_disc=ub_disc,
            num_particles=N_POP,
            max_iter=MAX_ITER,
            w=0.7,
            c1=1.5,
            c2=1.5,
            enforce_unique_discrete = False
        )
    
    elif optimizer_name == "JAYA":
        optimizer = JAYA_Optimizer(
            objective_function=benchmark,
            D_continuous=D_continuous,
            D_discrete=D_discrete,
            lb_cont=lb_cont,
            ub_cont=ub_cont,
            ub_disc=ub_disc,
            population_size=N_POP,
            max_iterations=MAX_ITER
        )

    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    start_time = time.time()          
    best_solution, best_fitness, history = optimizer.optimize(verbose=True)
    execution_time = time.time() - start_time

    print("\n=======================================================")
    print(f"      OPTIMIZATION FINAL REPORT {optimizer_name}")
    print(f"      FUNCTION {function_name}")
    print(f"\nExecution time: {execution_time:.4f} seconds")
    print(f"Best Value Found: {best_fitness:.10f}\n")

    if D_continuous > 0:
            print(f"Best Continuous Variables (m = {D_continuous}):")
            print(best_solution['continuous'])
        
    if D_discrete > 0:
        print(f"\nBest Discrete Variables (n = {D_discrete}):")
        print(best_solution['discrete'])

    else:
        print(f"Best Fitness: {best_fitness}")
        print(f"Best Solution: {best_solution}")
    
    
    #optimizer.plot_convergence(history)

if __name__ == "__main__":
    main()
