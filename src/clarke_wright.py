"""
clarke_wright.py (Version 02 - CMP3005 Term Project, Task 3)
Deterministic Clarke-Wright Savings Constructive Baseline: O(n^2 log n).
"""
import time
from typing import List, Tuple
from cvrp_core import CVRPInstance, CVRPSolution, SolverMetrics
from feasibility_checker import verify_solution


def solve_clarke_wright(instance: CVRPInstance) -> CVRPSolution:
    start_time = time.perf_counter()
    n = instance.num_clinics
    d = instance.dist_matrix
    Q = instance.capacity
    ops = 0

    # Initialize: one route per customer [i]
    routes: List[List[int]] = [[i] for i in range(1, n + 1)]
    route_load: List[int] = [instance.demands[i] for i in range(1, n + 1)]
    cust_route: List[int] = list(range(n))  # cust i -> index in routes (for i in 1..n, use i-1)

    # Compute savings s(i, j) = d(0, i) + d(0, j) - d(i, j)
    savings: List[Tuple[float, int, int]] = []
    for i in range(1, n + 1):
        d0i = d[0][i]
        for j in range(i + 1, n + 1):
            s = d0i + d[0][j] - d[i][j]
            savings.append((s, i, j))
            ops += 1

    savings.sort(key=lambda x: x[0], reverse=True)
    ops += len(savings)

    for s, i, j in savings:
        if s <= 0:
            break
        ri_idx = cust_route[i - 1]
        rj_idx = cust_route[j - 1]
        if ri_idx == rj_idx:
            continue
        ri = routes[ri_idx]
        rj = routes[rj_idx]
        if not ri or not rj:
            continue

        if route_load[ri_idx] + route_load[rj_idx] > Q:
            ops += 1
            continue

        # Check if i and j are endpoints of their respective routes
        merged = None
        if ri[-1] == i and rj[0] == j:
            merged = ri + rj
        elif rj[-1] == j and ri[0] == i:
            merged = rj + ri
        elif ri[0] == i and rj[0] == j:
            merged = list(reversed(ri)) + rj
        elif ri[-1] == i and rj[-1] == j:
            merged = ri + list(reversed(rj))
        ops += 1

        if merged is not None:
            routes[ri_idx] = merged
            route_load[ri_idx] += route_load[rj_idx]
            for c in rj:
                cust_route[c - 1] = ri_idx
            routes[rj_idx] = []
            route_load[rj_idx] = 0

    active_routes = [r for r in routes if r]
    wall_time = time.perf_counter() - start_time
    total_cost = instance.solution_cost(active_routes)
    sol = CVRPSolution(
        algorithm="Clarke_Wright",
        routes=active_routes,
        total_cost=total_cost,
        is_feasible=False,
        metrics=SolverMetrics(
            primitive_ops=ops,
            wall_time_sec=wall_time,
            iterations_or_gens=1,
            convergence_history=[(wall_time, total_cost)],
        ),
    )
    ok, _ = verify_solution(instance, sol, strict_fleet=False)
    sol.is_feasible = ok
    return sol


if __name__ == "__main__":
    from instance_generator import generate_medidrone_instance
    inst = generate_medidrone_instance(n=100, seed=562)
    sol = solve_clarke_wright(inst)
    print(f"[clarke_wright.py] Cost={sol.total_cost:.2f}, Routes={len(sol.routes)} (K={inst.num_drones}), Ops={sol.metrics.primitive_ops:,}, Time={sol.metrics.wall_time_sec:.4f}s")
