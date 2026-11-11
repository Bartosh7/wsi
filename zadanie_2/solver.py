from dataclasses import dataclass
import time
from typing import Callable, Sequence
import autograd.numpy as np

@dataclass
class SolverParameters:
    population_size: int        
    children_size: int        
    mutation_strength: float    
    crossover_type: str         
    max_evaluations: int  
    max_stagnation: int     
    bounds: tuple[float, float]


@dataclass
class SolverResult:
    x_found: Sequence[float]
    y_found: float
    evaluations_count: int
    time_taken: float
    x_history: list[Sequence[float]] 
    y_history: list[float]           
    mean_y_history: list[float]      
    stop_reason: str


def crossover(parent1: Sequence[float], parent2: Sequence[float], crossover_type: str) -> np.ndarray:
    p1 = np.array(parent1, dtype=float)
    p2 = np.array(parent2, dtype=float)
    
    if crossover_type == "averaging":
        w = np.random.rand()
        child = w * p1 + (1 - w) * p2
        
    elif crossover_type == "uniform":
        mask = np.random.rand(len(p1)) < 0.5
        child = np.where(mask, p1, p2)
        
    else:
        raise ValueError("Choose a valid crossover type: 'averaging' or 'uniform'")
        
    return child

def mutate(x: np.ndarray, sigma: float, bounds: tuple[float, float]) -> np.ndarray:
    noise = np.random.normal(loc=0.0, scale=1.0, size=len(x))
    mutant = x + sigma * noise
    
    return np.clip(mutant, bounds[0], bounds[1])


def solver(
    eval_func: Callable[[Sequence[float]], float],
    initial_population: Sequence[Sequence[float]],
    params: SolverParameters,
) -> SolverResult:

    if len(initial_population) != params.population_size:
        raise ValueError(
            f"Initial population size ({len(initial_population)}) does not match population size ({params.population_size})."
        )

    start_time = time.time()
    
    population = []
    for ind in initial_population:
        clipped_x = np.clip(np.array(ind, dtype=float), params.bounds[0], params.bounds[1])
        y = eval_func(clipped_x)
        population.append((clipped_x, y))
        
    evaluations_count = params.population_size
    iterations_count = 0
    
    population.sort(key=lambda element: element[1])
    
    x_history = [population[0][0].copy()]
    y_history = [population[0][1]]
    mean_y_history = [np.mean([y for x, y in population])]
    
    best_value = population[0][1]
    stagnation_count = 0
    stop_reason = "max_evaluations"

    while evaluations_count < params.max_evaluations:
        children = []
        
        for _ in range(params.children_size):
            idx1, idx2 = np.random.choice(params.population_size, 2, replace=True)

            p1_x = population[idx1][0]
            p2_x = population[idx2][0]
            
            child_x = crossover(p1_x, p2_x, params.crossover_type)
            child_x = mutate(child_x, params.mutation_strength, params.bounds)
            child_y = eval_func(child_x)
            
            children.append((child_x, child_y))
            
            evaluations_count += 1
            if evaluations_count >= params.max_evaluations:
                break


        all_individuals = population + children
        all_individuals.sort(key=lambda element: element[1])
        
        population = all_individuals[:params.population_size]
        
        current_best_value = population[0][1] 
        
        if  best_value - current_best_value > 1e-6:
            best_value = current_best_value
            stagnation_count = 0
        else:
            stagnation_count += 1
            
        x_history.append(population[0][0].copy())
        y_history.append(current_best_value)

        mean_y_history.append(np.mean([y for x, y in population]))
        
        iterations_count += 1
        
        if stagnation_count >= params.max_stagnation:
            stop_reason = f"stagnation_{params.max_stagnation}_iters"
            break

    time_taken = time.time() - start_time

    return SolverResult(
        x_found=population[0][0],   
        y_found=population[0][1],   
        evaluations_count=evaluations_count,
        time_taken=time_taken,
        x_history=x_history,
        y_history=y_history,
        mean_y_history=mean_y_history,
        stop_reason=stop_reason,
    )