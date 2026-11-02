import autograd.numpy as np
import matplotlib.pyplot as plt
from solver import solver, SolverParameters


def quadratic(x):
    return np.sum(x**2)


def rosenbrock(x):
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


def ackley(x):
    a = 20.0
    b = 0.2
    c = 2.0 * np.pi
    n = len(x)
    sum_sq = np.sum(x**2)
    sum_cos = np.sum(np.cos(c * x))
    return -a * np.exp(-b * np.sqrt(sum_sq / n)) - np.exp(sum_cos / n) + a + np.exp(1)


def run_experiments():
    np.random.seed(42)

    n_dimensions = 10
    x0 = np.random.uniform(-10, 10, size=n_dimensions)

    alphas = [0.001, 0.01, 0.1, 1, 10, 100]
    max_iter = 10000
    min_grad_norm = 1e-6

    functions = {
        "Kwadratowa": quadratic,
        "Rosenbrocka": rosenbrock,
        "Ackleya": ackley,
    }

    linestyles = ["-", "--", "-."]
    linewidths = [3.0, 2.0, 1.0]

    print(f"Współrzędne punktu startowego x0:\n{x0}\n")

    print("Wartości początkowe funkcji w punkcie x0 (f(x0)):")
    for func_name, func in functions.items():
        y0 = func(x0)
        print(f" - {func_name:<12}: {y0:.2e}")
    print()

    print(
        f"{'Funkcja':<15} | {'Alpha':<7} | {'Iteracje':<10} | {'Czas [s]':<10} | {'Status':<25} | {'Wynik f(x)':<10}"
    )
    print("-" * 85)

    for func_name, func in functions.items():

        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle(f"Zbieżność - Funkcja {func_name}", fontsize=18)

        axes[0, 0].set_title("Małe kroki (alfa <= 0.1) - Skala X: liniowa")
        axes[0, 1].set_title("Duże kroki (alfa >= 1) - Skala X: liniowa")
        axes[1, 0].set_title("Małe kroki (alfa <= 0.1) - Skala X: logarytmiczna")
        axes[1, 1].set_title("Duże kroki (alfa >= 1) - Skala X: logarytmiczna")

        for ax in axes.flat:
            ax.set_xlabel("Liczba iteracji (t)")
            ax.set_ylabel("Wartość funkcji q(x_t)")
            ax.set_yscale("log")
            ax.grid(True, which="both", linestyle="--", linewidth=0.5)

        axes[1, 0].set_xscale("symlog")
        axes[1, 1].set_xscale("symlog")

        for i, alpha in enumerate(alphas):
            params = SolverParameters(
                alpha=alpha, max_iterations=max_iter, min_grad_norm=min_grad_norm
            )

            result = solver(eval_func=func, x0=x0, params=params)

            print(
                f"{func_name:<15} | {alpha:<7} | {result.iterations_count:<10} | "
                f"{result.time_taken:<10.4f} | {result.stop_reason:<25} | {result.y_found:<10.2e}"
            )

            iterations = range(result.iterations_count + 1)

            col = 0 if i < 3 else 1

            style_idx = i % 3

            line = axes[0, col].plot(
                iterations,
                result.y_checked,
                label=f"alpha = {alpha}",
                alpha=0.8,
                linewidth=linewidths[style_idx],
                linestyle=linestyles[style_idx],
            )
            axes[0, col].plot(
                iterations[-1],
                result.y_checked[-1],
                marker="o",
                markersize=6,
                color=line[0].get_color(),
            )

            axes[1, col].plot(
                iterations,
                result.y_checked,
                label=f"alpha = {alpha}",
                alpha=0.9,
                linewidth=linewidths[style_idx],
                linestyle=linestyles[style_idx],
            )
            axes[1, col].plot(
                iterations[-1],
                result.y_checked[-1],
                marker="o",
                markersize=6,
                color=line[0].get_color(),
            )

        for ax in axes.flat:
            ax.legend(loc="upper right")

        plt.tight_layout()
        filename = f"zbieznosc_{func_name.lower()}.png"
        plt.savefig(filename, dpi=300)
        plt.close()

        print("-" * 85)


if __name__ == "__main__":
    run_experiments()
