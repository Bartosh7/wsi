import sys
import os
import importlib.util
import autograd.numpy as np
import matplotlib.pyplot as plt

def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

path_solver_sgd = os.path.join(parent_dir, "zadanie_1", "solver.py")
path_solver_es = os.path.join(parent_dir, "zadanie_2", "solver.py")

sgd_module = load_module_from_path("sgd_module", path_solver_sgd)
sgd_solver = sgd_module.solver
SgdParams = sgd_module.SolverParameters

es_module = load_module_from_path("es_module", path_solver_es)
es_solver = es_module.solver
EsParams = es_module.SolverParameters

def quadratic(x):
    return np.sum(x**2)

def rosenbrock(x):
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)

def ackley(x):
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    n = len(x)
    sum_sq = np.sum(x**2)
    sum_cos = np.sum(np.cos(c * x))
    return -a * np.exp(-b * np.sqrt(sum_sq / n)) - np.exp(sum_cos / n) + a + np.exp(1)

def run_comparison():
    np.random.seed(42)
    dimensions = [10, 30]
    
    funcs = [
        ("Kwadratowa", quadratic, 0.1),
        ("Rosenbrock", rosenbrock, 0.00005), 
        ("Ackley", ackley, 0.1)
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    fig.suptitle("Porównanie ES(μ+λ) oraz SGD - ta sama ilość wywołań funkcji celu", fontsize=16)

    print(f"{'Funkcja':<15} | {'Wymiar':<6} | {'Algorytm':<8} | {'f(x0) pocz.':<12} | {'Ewaluacje':<10} | {'Czas [s]':<10} | {'Status':<25} | {'Wynik f(x)':<12}")
    print("-" * 117)

    for r_idx, dim in enumerate(dimensions):
        for c_idx, (name, func, alpha) in enumerate(funcs):
            ax = axes[r_idx, c_idx]
            max_evals = 100 * dim
            
            pop_size = 20
            initial_pop = np.random.uniform(-100, 100, (pop_size, dim))
            
            fitness_values = np.array([func(ind) for ind in initial_pop])
            best_idx = np.argmin(fitness_values)
            
            x0 = initial_pop[best_idx].copy()
            f_x0 = fitness_values[best_idx] 

            es_params = EsParams(
                population_size=pop_size,
                children_size=20,
                mutation_strength=0.5, 
                crossover_type="averaging",
                max_evaluations=max_evals,
                bounds=(-100.0, 100.0),
                max_stagnation=20
            )
            res_es = es_solver(eval_func=func, initial_population=initial_pop, params=es_params)
            es_y = res_es.y_history
            es_evals_x = np.linspace(1, max_evals, len(es_y))
            ax.plot(es_evals_x, es_y, color='tab:blue', linestyle='-', linewidth=2, label="Strategia Ewolucyjna (ES)")
            
            print(f"{name:<15} | {dim:<6} | {'ES':<8} | {f_x0:<12.2e} | {res_es.evaluations_count:<10} | "
                  f"{res_es.time_taken:<10.4f} | {res_es.stop_reason:<25} | {res_es.y_found:<10.2e}")

            sgd_params = SgdParams(
                alpha=alpha, 
                max_iterations=max_evals, 
                min_grad_norm=1e-6,
            )
            res_sgd = sgd_solver(eval_func=func, x0=x0, params=sgd_params, bounds=(-100.0, 100.0))
            sgd_y = res_sgd.y_checked
            sgd_evals_x = np.linspace(1, max_evals, len(sgd_y))
            ax.plot(sgd_evals_x, sgd_y, color='tab:red', linestyle='--', linewidth=2, label="Gradient Prosty (SGD)")
            
            print(f"{name:<15} | {dim:<6} | {'SGD':<8} | {f_x0:<12.2e} | {res_sgd.iterations_count:<10} | "
                  f"{res_sgd.time_taken:<10.4f} | {res_sgd.stop_reason:<25} | {res_sgd.y_found:<10.2e}")
            
            ax.set_title(f"Funkcja {name}\nWymiar: {dim}D", fontsize=12)
            
            if r_idx == 1:
                ax.set_xlabel("Liczba wywołań funkcji celu (FE)", fontsize=11)
            if c_idx == 0:
                ax.set_ylabel("Wartość funkcji (skala log)", fontsize=11)
            
            ax.set_yscale("log")
            ax.grid(True, which="both", ls="--", alpha=0.5)
            
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=10)

    print("-" * 117)
    plt.tight_layout()
    plt.savefig("porownanie_es_sgd.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    run_comparison()