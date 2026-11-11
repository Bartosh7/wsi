from dataclasses import dataclass
from typing import Callable, Sequence
import time
import autograd.numpy as np
from autograd import grad


@dataclass
class SolverParameters:
    alpha: float
    max_iterations: int
    min_grad_norm: float


@dataclass
class SolverResult:
    x_found: Sequence[float]
    y_found: float
    iterations_count: int
    time_taken: float
    x_checked: list[Sequence[float]]
    y_checked: list[float]
    stop_reason: str


def solver(
    eval_func: Callable[[Sequence[float]], float],
    x0: Sequence[float],
    params: SolverParameters,
    bounds: tuple[float, float] = (-10.0, 10.0)
) -> SolverResult:

    x = np.array(x0, dtype=float)
    x_checked = [x.copy()]
    y_checked = [eval_func(x)]
    iterations_count = 0
    count_gradient = grad(eval_func)
    start_time = time.time()
    stop_reason = "max_iterations"

    while iterations_count < params.max_iterations:
        gradient = count_gradient(x)
        grad_norm = np.linalg.norm(gradient)

        if grad_norm < params.min_grad_norm:
            stop_reason = "min_grad_norm_reached"
            break

        x_new = x - params.alpha * gradient

        x = np.clip(x_new, bounds[0], bounds[1])

        x_checked.append(x.copy())
        current_y = eval_func(x)
        y_checked.append(current_y)
        iterations_count += 1

    time_taken = time.time() - start_time

    return SolverResult(
        x_found=x,
        y_found=y_checked[-1],
        iterations_count=iterations_count,
        time_taken=time_taken,
        x_checked=x_checked,
        y_checked=y_checked,
        stop_reason=stop_reason,
    )
