"""
feasibility_checker.py (Version 02 - CMP3005 Term Project)
Independent feasibility checker that validates capacity, customer coverage,
fleet count, and exact cost recomputation.
"""
from typing import Tuple, List
from cvrp_core import CVRPInstance, CVRPSolution


def verify_solution(instance: CVRPInstance, solution: CVRPSolution, strict_fleet: bool = True) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    n = instance.num_clinics
    visited: List[int] = []
    active_routes = [r for r in solution.routes if r]

    if strict_fleet and len(active_routes) > instance.num_drones:
        errors.append(f"Fleet limit exceeded: {len(active_routes)} routes > K={instance.num_drones}")

    for idx, route in enumerate(active_routes):
        load = sum(instance.demands[c] for c in route)
        if load > instance.capacity:
            errors.append(f"Route {idx} overload: demand {load} > Q={instance.capacity}")
        visited.extend(route)

    if len(visited) != n:
        errors.append(f"Visited count mismatch: {len(visited)} != n={n}")
    if set(visited) != set(range(1, n + 1)):
        missing = set(range(1, n + 1)) - set(visited)
        dups = len(visited) - len(set(visited))
        errors.append(f"Customer coverage invalid: missing={len(missing)}, duplicates={dups}")

    recomputed = instance.solution_cost(active_routes)
    if abs(recomputed - solution.total_cost) > 1e-6:
        errors.append(f"Cost mismatch: reported={solution.total_cost:.4f} vs recomputed={recomputed:.4f}")

    return len(errors) == 0, errors
