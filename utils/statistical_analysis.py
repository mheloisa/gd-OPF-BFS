import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from pathlib import Path
import traceback
from matplotlib.ticker import ScalarFormatter, MaxNLocator

# Preserva texto editável no SVG e fontes vetoriais no PDF.
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42

class MultipleRunAnalysis:
    """Run optimizer multiple times and compute statistical metrics."""

    def __init__(self, network, power_flow_solver, objective_function,
                 opt_params, optimizer_class, optimizer_kwargs):
        """
        Parameters:
        -----------
        network : radialNetwork instance
        power_flow_solver : PowerFlowBFS instance
        objective_function : Objective function
        opt_params: Dict with optimization parameters
        optimizer_class: Class of the optimizer to use
        optimizer_kwargs: Additional kwargs for the optimizer (beta, w, c1, c2)

        """

        self.network = network
        self.pf_solver = power_flow_solver
        self.objective_function = objective_function
        self.opt_params = opt_params
        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = optimizer_kwargs

        self.results = {
            'best_fitness': [],
            'best_solution': [],
            'execution_time': [],
            'convergence_history': [],
            'final_losses': [],
            'total_dg_power': [],
            'voltage_min': [],
            'voltage_max': []
        }

    def run_multiple_times(self, n_runs=100, verbose=True, save_best=True):
        """
        Run optimizer multiple times
        
        Parameters:
            n_runs: Number of independent runs
            verbose: Print progress
            save_best: Save best overall solution
        
        Returns:
            Dictionary with statistical results
        """

        if verbose:
            print(f"\n{'='*60}")
            print(f"Running {self.optimizer_class.__name__} {n_runs} times")
            print(f"{'='*60}\n")

        successful_runs = 0
        failed_runs = 0

        for run in range(n_runs):
            try:
                if verbose:
                    print(f"Run {run + 1}/{n_runs}: Initializing optimizer...", end=" ", flush=True)
                
                optimizer= self.optimizer_class(
                    objective_function = self.objective_function,
                    D_continuous = self.opt_params["D_continuous"],
                    D_discrete = self.opt_params["D_discrete"],
                    lb_cont = self.opt_params["lb_cont"],
                    ub_cont = self.opt_params["ub_cont"],
                    ub_disc = self.opt_params["ub_disc"],
                    **self.optimizer_kwargs
                )
                if verbose:
                    print("Running optimization...", end=" \n", flush=True)

                start_time = time.time()
                best_solution, best_fitness, history = optimizer.optimize(verbose=False)
                execution_time = time.time() - start_time

                # Apply solution and get metrics
                buses, P, Q = self.network.apply_dg_from_optimizer(best_solution)
                losses = self.pf_solver.solve_power_flow(self.network, verbose=False)
                
                V_pu = np.divide(
                    self.pf_solver.V_mag, self.network.V_base,
                    out=np.full_like(self.pf_solver.V_mag, np.nan),
                    where=self.network.V_base > 0
                )

                # Voltage metrics
                idx = np.arange(self.network.n_bus) != self.network.slack_bus
                V_pu_valid = V_pu[idx]
                V_pu_valid = V_pu_valid[np.isfinite(V_pu_valid) & (V_pu_valid > 0)]

                # Store results
                self.results['best_fitness'].append(best_fitness)
                self.results['best_solution'].append(best_solution)
                self.results['execution_time'].append(execution_time)
                self.results['convergence_history'].append(history)
                self.results['final_losses'].append(losses)
                self.results['total_dg_power'].append(float(np.sum(P)))
                self.results['voltage_min'].append(V_pu_valid.min() if V_pu_valid.size > 0 else np.nan)
                self.results['voltage_max'].append(V_pu_valid.max() if V_pu_valid.size > 0 else np.nan)

                successful_runs +=1

                if verbose and (run + 1) % 10 == 0:
                        print(f"Run {run + 1}/{n_runs} completed | "
                            f"Best fitness: {best_fitness:.6f} | "
                            f"Time: {execution_time:.2f}s")
            except Exception as e:
                failed_runs += 1
                print(f"\nERROR in Run {run + 1}: {str(e)}")
                print(f"Traceback:")
                traceback.print_exc()
                print()
                continue
       
        print(f"\n{'='*60}")
        print(f"Successful runs: {successful_runs}/{n_runs}")
        print(f"Failed runs: {failed_runs}/{n_runs}")
        print(f"{'='*60}\n")

        # Compute statistics
        stats = self._compute_statistics()

        if save_best:
             self.best_overall_idx = np.argmin(self.results['best_fitness'])
             self.best_overall_solution = self.results['best_solution'][self.best_overall_idx]

        if verbose:
            self._print_statistics(stats)
            
        return stats
    
    def _compute_statistics(self):
         
         """Compute statistical metrics"""
         
         if len(self.results['final_losses']) == 0:
            return {}
         
         stats = {
            'losses': {
                'mean': np.mean(self.results['final_losses']),
                'median': np.median(self.results['final_losses']),
                'std': np.std(self.results['final_losses']),
                'min': np.min(self.results['final_losses']),
                'max': np.max(self.results['final_losses']),
                'q1': np.percentile(self.results['final_losses'], 25),
                'q3': np.percentile(self.results['final_losses'], 75)
            },
            'execution_time': {
                'mean': np.mean(self.results['execution_time']),
                'median': np.median(self.results['execution_time']),
                'std': np.std(self.results['execution_time']),
                'min': np.min(self.results['execution_time']),
                'max': np.max(self.results['execution_time'])
            },
            'fitness': {
                'mean': np.mean(self.results['best_fitness']),
                'median': np.median(self.results['best_fitness']),
                'std': np.std(self.results['best_fitness']),
                'min': np.min(self.results['best_fitness']),
                'max': np.max(self.results['best_fitness'])
            },
            'total_dg_power': {
                'mean': np.mean(self.results['total_dg_power']),
                'std': np.std(self.results['total_dg_power'])
            },
            'voltage': {
                'min_mean': np.mean(self.results['voltage_min']),
                'min_std': np.std(self.results['voltage_min']),
                'max_mean': np.mean(self.results['voltage_max']),
                'max_std': np.std(self.results['voltage_max'])
            },
            'n_runs': len(self.results['final_losses'])
        }
        
         return stats 
    
    def plot_boxplot(self, save_path=None):
        """Generate boxplot of losses"""
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        bp = ax.boxplot([self.results['final_losses']], 
                        labels=[self.optimizer_class.__name__],
                        patch_artist=True,
                        showmeans=True)
        
        # Styling
        bp['boxes'][0].set_facecolor('#2E86AB')
        bp['boxes'][0].set_alpha(0.7)
        bp['means'][0].set_marker('D')
        bp['means'][0].set_markerfacecolor('red')
        bp['means'][0].set_markersize(8)
        
        ax.set_ylabel('Losses (MW)', fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Boxplot saved to: {save_path}")
        
    

    def plot_convergence_comparison(self, n_samples=10, save_path=None):
        """Plot convergence curves from multiple runs"""

        fig, ax = plt.subplots(figsize=(8.0, 5.8))

        # Plot sample of convergence curves
        indices = np.random.choice(
            len(self.results['convergence_history']),
            min(n_samples, len(self.results['convergence_history'])),
            replace=False
        )

        for idx in indices:
            ax.plot(
                self.results['convergence_history'][idx],
                alpha=0.22,
                color='black',
                linewidth=1.5
            )

        # Plot best run
        best_idx = self.best_overall_idx
        ax.plot(
            self.results['convergence_history'][best_idx],
            color='#2E86AB',
            linewidth=2.8,
            label='Best Run'
        )

        # Plot average convergence
        max_len = max(len(h) for h in self.results['convergence_history'])
        avg_convergence = np.zeros(max_len)
        counts = np.zeros(max_len)

        for history in self.results['convergence_history']:
            for i, val in enumerate(history):
                avg_convergence[i] += val
                counts[i] += 1

        avg_convergence = avg_convergence / counts
        ax.plot(
            avg_convergence,
            color='red',
            linewidth=2.8,
            linestyle='--',
            label='Average'
        )

        # Labels
        ax.set_xlabel('Iteration', fontsize=18)
        ax.set_ylabel('Fitness (MW)', fontsize=18)

        # Ticks
        ax.tick_params(axis='both', labelsize=15, width=1.2, length=6)

        # Improve Y-axis formatting
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

        # Small padding so curves do not stick to borders
        ax.margins(x=0.02, y=0.08)

        # Grid
        ax.grid(True, alpha=0.3)

        # Legend
        ax.legend(
            fontsize=15,
            loc='upper right',
            frameon=True
        )

        plt.tight_layout()

        if save_path:
            base = save_path.rsplit('.', 1)[0]
            plt.savefig(f"{base}.svg", bbox_inches='tight')
            plt.savefig(f"{base}.pdf", bbox_inches='tight')
            plt.savefig(f"{base}.png", dpi=400, bbox_inches='tight')
            print(f"Convergence comparison saved to: {base}.svg")
            print(f"Convergence comparison saved to: {base}.pdf")
            print(f"Convergence comparison saved to: {base}.png")

        plt.close(fig)
        
        
        
    def _print_statistics(self, stats):
        """Print statistical summary"""
        
        print(f"\n{'='*70}")
        print("STATISTICAL ANALYSIS RESULTS")
        print(f"{'='*70}\n")
        
        print(f"Number of runs: {stats['n_runs']}")
        
        print(f"\n--- Losses (MW) ---")
        print(f"Mean:   {stats['losses']['mean']:.6f}")
        print(f"Median: {stats['losses']['median']:.6f}")
        print(f"Std:    {stats['losses']['std']:.6f}")
        print(f"Min:    {stats['losses']['min']:.6f}")
        print(f"Max:    {stats['losses']['max']:.6f}")
        print(f"Q1:     {stats['losses']['q1']:.6f}")
        print(f"Q3:     {stats['losses']['q3']:.6f}")
        
        print(f"\n--- Execution Time (seconds) ---")
        print(f"Mean:   {stats['execution_time']['mean']:.2f}")
        print(f"Median: {stats['execution_time']['median']:.2f}")
        print(f"Std:    {stats['execution_time']['std']:.2f}")
        
        print(f"\n--- Voltage Profile (p.u.) ---")
        print(f"Mean V_min: {stats['voltage']['min_mean']:.4f} ± {stats['voltage']['min_std']:.4f}")
        print(f"Mean V_max: {stats['voltage']['max_mean']:.4f} ± {stats['voltage']['max_std']:.4f}")
        
        print(f"\n{'='*70}\n")

    def export_to_csv(self, filepath):
        """Export results to CSV"""
        
        df = pd.DataFrame({
            'run': range(1, len(self.results['final_losses']) + 1),
            'losses': self.results['final_losses'],
            'fitness': self.results['best_fitness'],
            'execution_time': self.results['execution_time'],
            'total_dg_power': self.results['total_dg_power'],
            'voltage_min': self.results['voltage_min'],
            'voltage_max': self.results['voltage_max']
        })
        
        df.to_csv(filepath, index=False)
        print(f"Results exported to: {filepath}")
        
        return df

