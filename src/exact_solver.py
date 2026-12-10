"""
exact_solver.py (Version 02 - CMP3005 Term Project, Task 2c)
Computes the exact global optimum for tiny CVRP instances (n <= 10) using:
1. Subset Held-Karp TSP Dynamic Programming for every capacity-feasible subset S.
2. Exact Set-Partitioning DP over bitmasks to find the minimum-cost <= K-route partition.
"""
import time
from typing import Dict, List, Tuple
from cvrp_core import CVRPInstance, CVRPSolution, SolverMetrics
from feasibility_checker import verify_solution


def solve_exact(instance: CVRPInstance) -> CVRPSolution:
    start_time = time.perf_counter()
    n = instance.num_clinics
    assert n <= 12, "Exact DP solver is intended for tiny instances (n <= 12)."
    d = instance.dist_matrix
    Q = instance.capacity
    K = instance.num_drones
    full_mask = (1 << n) - 1
    ops = 0

    # Step 1: Precompute optimal TSP tour for every feasible subset mask
    feasible_route_cost: Dict[int, float] = {}
    feasible_route_seq: Dict[int, List[int]] = {}

    for mask in range(1, full_mask + 1):
        load = sum(instance.demands[i + 1] for i in range(n) if (mask >> i) & 1)
        if load > Q:
            continue
        nodes = [i + 1 for i in range(n) if (mask >> i) & 1]
        m = len(nodes)
        if m == 1:
            u = nodes[0]
            feasible_route_cost[mask] = d[0][u] + d[u][0]
            feasible_route_seq[mask] = [u]
            ops += 1
            continue

        # Held-Karp DP on nodes
        dp: Dict[Tuple[int, int], float] = {}
        parent: Dict[Tuple[int, int], int] = {}
        for idx, u in enumerate(nodes):
            dp[(1 << idx, idx)] = d[0][u]
            parent[(1 << idx, idx)] = -1
            ops += 1

        sub_full = (1 << m) - 1
        for sub in range(1, sub_full + 1):
            for last in range(m):
                if not ((sub >> last) & 1):
                    continue
                cur_cost = dp.get((sub, last))
                if cur_cost is None:
                    continue
                u = nodes[last]
                for nxt in range(m):
                    if (sub >> nxt) & 1:
                        continue
                    v = nodes[nxt]
                    n_sub = sub | (1 << nxt)
                    cand = cur_cost + d[u][v]
                    ops += 1
                    if cand < dp.get((n_sub, nxt), float("inf")):
                        dp[(n_sub, nxt)] = cand
                        parent[(n_sub, nxt)] = last

        best_c = float("inf")
        best_last = -1
        for last in range(m):
            c = dp.get((sub_full, last), float("inf")) + d[nodes[last]][0]
            if c < best_c:
                best_c = c
                best_last = last

        # Reconstruct route
        seq: List[int] = []
        curr_sub = sub_full
        curr_idx = best_last
        while curr_idx != -1:
            seq.append(nodes[curr_idx])
            prev_idx = parent[(curr_sub, curr_idx)]
            curr_sub ^= (1 << curr_idx)
            curr_idx = prev_idx
        seq.reverse()
        feasible_route_cost[mask] = best_c
        feasible_route_seq[mask] = seq

    # Step 2: Set-partitioning DP: dp_part[k][mask] = min cost using k routes
    INF = float("inf")
    dp_part = [{0: 0.0}] + [{} for _ in range(K)]
    part_choice: List[Dict[int, int]] = [{} for _ in range(K + 1)]

    for k in range(1, K + 1):
        prev_layer = dp_part[k - 1]
        curr_layer = dp_part[k]
        # Copy k-1 layer (using <= k routes)
        for mask, val in prev_layer.items():
            curr_layer[mask] = val
            part_choice[k][mask] = 0

        for mask in range(1, full_mask + 1):
            # Iterate over submasks of mask
            sub = mask
            while sub > 0:
                if sub in feasible_route_cost:
                    rem = mask ^ sub
                    if rem in prev_layer:
                        cand = prev_layer[rem] + feasible_route_cost[sub]
                        ops += 1
                        if cand < curr_layer.get(mask, INF):
                            curr_layer[mask] = cand
                            part_choice[k][mask] = sub
                sub = (sub - 1) & mask

    best_cost = dp_part[K].get(full_mask, INF)
    routes: List[List[int]] = []
    if best_cost < INF:
        curr_mask = full_mask
        for k in range(K, 0, -1):
            chosen = part_choice[k].get(curr_mask, 0)
            if chosen > 0:
                routes.append(feasible_route_seq[chosen])
                curr_mask ^= chosen

    wall_time = time.perf_counter() - start_time
    sol = CVRPSolution(
        algorithm="Exact_DP",
        routes=routes,
        total_cost=instance.solution_cost(routes),
        is_feasible=False,
        metrics=SolverMetrics(primitive_ops=ops, wall_time_sec=wall_time, iterations_or_gens=1),
    )
    ok, _ = verify_solution(instance, sol)
    sol.is_feasible = ok
    return sol


if __name__ == "__main__":
    from instance_generator import generate_tiny_instance
    for n in (7, 8, 9):
        inst = generate_tiny_instance(n, seed=100 + n)
        sol = solve_exact(inst)
        print(f"[exact_solver.py] n={n}: OPT={sol.total_cost:.2f}, feasible={sol.is_feasible}, routes={len(sol.routes)}, time={sol.metrics.wall_time_sec:.4f}s")
