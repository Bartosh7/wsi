import autograd.numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from cecpy.benchmark import CECEdition, CECEvaluator
from solver import solver, SolverParameters

dimensions = [10, 30]
evaluator = CECEvaluator(CECEdition.CEC2017, dimensions=dimensions)

def rosenbrock_f3(x):
    x_np = np.array(x, dtype=np.float64)
    return evaluator(3, x_np)[0]

def ackley_f18(x):
    x_np = np.array(x, dtype=np.float64)
    return evaluator(18, x_np)[0]

def run_experiments():
    np.random.seed(42)
    
    bounds = (-100.0, 100.0) 
    pop_size = 20
    
    sigmas = [0.1, 0.5, 5.0]
    crossovers = ["averaging", "uniform"]
    
    functions = {
        "F3_Rosenbrock": {"func": rosenbrock_f3, "optimum": 300.0},
        "F18_Ackley": {"func": ackley_f18, "optimum": 1800.0}
    }
    
    initial_populations = {}
    
    print("Wartości początkowe w losowej populacji (Najlepszy f(x) i Średnia f(x)):")
    for dim in dimensions:
        pop = np.random.uniform(bounds[0], bounds[1], (pop_size, dim))
        initial_populations[dim] = pop
        print(f"--- Wymiar {dim}D ---")
        for func_name, data in functions.items():
            evals = [data["func"](ind) for ind in pop]
            best_val = np.min(evals)
            mean_val = np.mean(evals)
            print(f" - {func_name:<15}: Najlepszy = {best_val:.2e} | Średnia = {mean_val:.2e}")
    print()
    
    print(f"{'Funkcja':<15} | {'Wymiar':<6} | {'Krzyżowanie':<12} | {'Sigma':<6} | {'Generacje':<10} | {'Czas [s]':<10} | {'Status':<25} | {'Wynik f(x)':<12} | {'Średnia f(x)':<12}")
    print("-" * 115)
    
    colors = {0.1: 'tab:blue', 0.5: 'tab:orange', 5.0: 'tab:green'}
    
    for func_name, data in functions.items():
        eval_func = data["func"]
        optimum = data["optimum"]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle(f"Zbieżność ES(λ+μ) {func_name.replace('_', ' ')}", fontsize=16)
        
        for d_idx, dim in enumerate(dimensions):
            pop = initial_populations[dim]
            max_evals = 100 * dim
            
            results = {c: {} for c in crossovers}
            
            for c_idx, crossover in enumerate(crossovers):
                for sigma in sigmas:
                    params = SolverParameters(
                        population_size=pop_size,
                        children_size=20,
                        mutation_strength=sigma,
                        crossover_type=crossover,
                        max_evaluations=max_evals,
                        bounds=bounds,
                        max_stagnation=20
                    )
                    
                    result = solver(
                        eval_func=eval_func, 
                        initial_population=pop, 
                        params=params
                    )
                    
                    mean_hist = result.mean_y_history if hasattr(result, 'mean_y_history') else result.y_history
                    final_mean = mean_hist[-1]
                    
                    print(f"{func_name:<15} | {dim:<6} | {crossover:<12} | {sigma:<6} | {result.evaluations_count:<10} | "
                          f"{result.time_taken:<10.4f} | {result.stop_reason:<25} | {result.y_found:<10.2e} | {final_mean:<10.2e}")
                    
                    results[crossover][sigma] = {
                        'best': result.y_history,
                        'mean': mean_hist
                    }
            
            max_y_best = max(max(res_data['best']) for cross in results.values() for res_data in cross.values())
            
            for c_idx, crossover in enumerate(crossovers):
                ax = axes[d_idx, c_idx]
                
                for sigma in sigmas:
                    best_hist = results[crossover][sigma]['best']
                    mean_hist = results[crossover][sigma]['mean']
                    generations = range(len(best_hist))
                    
                    ax.plot(generations, best_hist, color=colors[sigma], linewidth=2)
                    ax.plot(generations, mean_hist, color=colors[sigma], linestyle='--', alpha=0.7, linewidth=1.5)

                ax.set_title(f"{dim}D - Krzyżowanie: {crossover.capitalize()}", fontsize=12)
                ax.set_xlabel("Generacja", fontsize=11)
                
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                
                if c_idx == 0:
                    ax.set_ylabel("Wartość funkcji celu (log)", fontsize=11)
                    
                ax.set_yscale("log")
                ax.set_ylim(top=max_y_best * 1.5, bottom=optimum * 0.8) 
                ax.axhline(y=optimum, color='r', linestyle=':', linewidth=2)
                
                custom_legend = [
                    Line2D([0], [0], color='black', lw=2, linestyle='-', label='Najlepszy osobnik'),
                    Line2D([0], [0], color='black', lw=1.5, linestyle='--', alpha=0.7, label='Średnia populacji'),
                    Line2D([0], [0], color=colors[0.1], lw=2, label='sigma=0.1'),
                    Line2D([0], [0], color=colors[0.5], lw=2, label='sigma=0.5'),
                    Line2D([0], [0], color=colors[5.0], lw=2, label='sigma=5.0'),
                    Line2D([0], [0], color='r', lw=2, linestyle=':', label=f'Optimum ({optimum})')
                ]
                
                if "Rosenbrock" in func_name:
                    legend_pos = 'upper right'
                else:
                    legend_pos = 'lower left'
                
                ax.legend(handles=custom_legend, fontsize=9, loc=legend_pos)
                ax.grid(True, which="both", ls="--", alpha=0.5)

        print("-" * 115)
        
        plt.tight_layout()
        filename = f"zbieznosc_{func_name.lower()}.png"
        plt.savefig(filename, dpi=300)
        plt.close()

if __name__ == "__main__":
    run_experiments()