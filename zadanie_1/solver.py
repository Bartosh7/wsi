from dataclasses import dataclass
from typing import Callable, Sequence
import time
import autograd.numpy as np
from autograd import grad


@dataclass
class SolverParameters:
    alpha: float
    max_iterations: int
    min_step_size: float


@dataclass
class SolverResult:
    x_found: Sequence[float]
    y_found: float
    step_size: float
    iterations_count: int
    time_taken: float
    x_checked: list[Sequence[float]]
    y_checked: list[float]


def solver(
    eval_func: Callable[[Sequence[float]], float],
    x0: Sequence[float],
    params: SolverParameters,
) -> SolverResult:

    x = np.array(x0, dtype=float)

    x_checked = [x.copy()]
    y_checked = [eval_func(x)]
    iterations_count = 0
    step_size = float("inf")

    count_gradient = grad(eval_func)

    start_time = time.time()

    while iterations_count < params.max_iterations and step_size > params.min_step_size:
        gradient = count_gradient(x)
        x_new = x - params.alpha * gradient

        step_size = np.linalg.norm(x_new - x)
        x = x_new

        x_checked.append(x.copy())
        y_checked.append(eval_func(x))
        iterations_count += 1

    time_taken = time.time() - start_time

    return SolverResult(
        x_found=x,
        y_found=eval_func(x),
        step_size=step_size,
        iterations_count=iterations_count,
        time_taken=time_taken,
        x_checked=x_checked,
        y_checked=y_checked,
    )
