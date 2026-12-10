"""
ts_solver.py (Version 02 - CMP3005 Term Project, Task 5)
Tabu Search initialized with Clarke-Wright Savings.
Implements 4 neighborhoods with O(1) delta evaluation:
  1. 1-0 Relocate (inter-route & intra-route)
  2. 1-1 Swap (inter-route)
  3. 2-opt (intra-route)
  4. 2-opt* (inter-route tail exchange)
Includes Tabu tenure, Aspiration criterion, and strict capacity feasibility.
"""
import math
import random
import time
from typing import Dict, List, Tuple, Optional
from cvrp_core import (
    CVRPInstance, CVRPSolution, SolverMetrics,
    delta_intra_2opt, delta_relocate, delta_swap,
)
from clarke_wright import solve_clarke_wright
from feasibility_checker import verify_solution


class TabuSearchSolver:
    def __init__(
        self,
        instance: CVRPInstance,
        max_iterations: int = 300,
        tabu_tenure: Optional[int] = None,
        time_limit: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        self.instance = instance
        self.max_iterations = max_iterations
        self.tabu_tenure = tabu_tenure if tabu_tenure is not None else max(7, int(round(1.5 * math.sqrt(instance.num_clinics))))
        self.time_limit = time_limit
        self.seed = seed

    def solve(self) -> CVRPSolution:
        rng = random.Random(self.seed)
        start_time = time.perf_counter()
        d = self.instance.dist_matrix
        demands = self.instance.demands
        Q = self.instance.capacity

        # Initial solution: Clarke-Wright Savings
        cw_sol = solve_clarke_wright(self.instance)
        routes: List[List[int]] = [r[:] for r in cw_sol.routes]
        loads: List[int] = [sum(demands[c] for c in r) for r in routes]
        current_cost = cw_sol.total_cost
        total_ops = cw_sol.metrics.primitive_ops

        best_routes = [r[:] for r in routes]
        best_cost = current_cost
        history: List[Tuple[float, float]] = [(time.perf_counter() - start_time, best_cost)]

        # Tabu list: maps (customer, route_idx) or ('2opt', u, v) -> expiration iteration
        tabu_until: Dict[Tuple, int] = {}
        iters = 0

        while iters < self.max_iterations:
            if self.time_limit is not None and (time.perf_counter() - start_time) >= self.time_limit:
                break
            iters += 1

            best_move = None
            best_delta = float("inf")
            num_r = len(routes)

            # 1. Neighborhood: 1-0 Relocate (inter-route)
            for r1 in range(num_r):
                route1 = routes[r1]
                for i in range(len(route1)):
                    u = route1[i]
                    qu = demands[u]
                    for r2 in range(num_r):
                        if r1 == r2:
                            continue
                        if loads[r2] + qu > Q:
                            continue
                        route2 = routes[r2]
                        for pos in range(len(route2) + 1):
                            delta = delta_relocate(route1, i, route2, pos, d)
                            total_ops += 1
                            is_tabu = tabu_until.get(("reloc", u, r2), 0) > iters
                            if is_tabu and (current_cost + delta >= best_cost - 1e-9):
                                continue
                            # Small random tie-breaking noise for seed diversity
                            noisy = delta + rng.uniform(-1e-6, 1e-6)
                            if noisy < best_delta:
                                best_delta = delta
                                best_move = ("reloc", r1, i, r2, pos, u)

            # 2. Neighborhood: 1-1 Swap (inter-route)
            for r1 in range(num_r):
                route1 = routes[r1]
                for r2 in range(r1 + 1, num_r):
                    route2 = routes[r2]
                    for i in range(len(route1)):
                        u = route1[i]
                        qu = demands[u]
                        for j in range(len(route2)):
                            v = route2[j]
                            qv = demands[v]
                            if loads[r1] - qu + qv > Q or loads[r2] - qv + qu > Q:
                                continue
                            delta = delta_swap(route1, i, route2, j, d)
                            total_ops += 1
                            is_tabu = (tabu_until.get(("swap", u, v), 0) > iters) or (tabu_until.get(("swap", v, u), 0) > iters)
                            if is_tabu and (current_cost + delta >= best_cost - 1e-9):
                                continue
                            if delta < best_delta:
                                best_delta = delta
                                best_move = ("swap", r1, i, r2, j, u, v)

            # 3. Neighborhood: Intra-route 2-opt
            for r1 in range(num_r):
                route1 = routes[r1]
                m = len(route1)
                if m < 3:
                    continue
                for i in range(m - 1):
                    for j in range(i + 1, m):
                        delta = delta_intra_2opt(route1, i, j, d)
                        total_ops += 1
                        u, v = route1[i], route1[j]
                        is_tabu = tabu_until.get(("2opt", min(u, v), max(u, v)), 0) > iters
                        if is_tabu and (current_cost + delta >= best_cost - 1e-9):
                            continue
                        if delta < best_delta:
                            best_delta = delta
                            best_move = ("2opt", r1, i, j, u, v)

            # 4. Neighborhood: Inter-route 2-opt* (tail exchange)
            for r1 in range(num_r):
                route1 = routes[r1]
                if not route1:
                    continue
                # Prefix loads for O(1) capacity check
                pref1 = [0] * (len(route1) + 1)
                for idx, c in enumerate(route1):
                    pref1[idx + 1] = pref1[idx] + demands[c]
                for r2 in range(r1 + 1, num_r):
                    route2 = routes[r2]
                    if not route2:
                        continue
                    pref2 = [0] * (len(route2) + 1)
                    for idx, c in enumerate(route2):
                        pref2[idx + 1] = pref2[idx] + demands[c]

                    for i in range(len(route1) + 1):
                        head1_load = pref1[i]
                        tail1_load = pref1[-1] - head1_load
                        u_end = 0 if i == 0 else route1[i - 1]
                        u_next = 0 if i == len(route1) else route1[i]
                        for j in range(len(route2) + 1):
                            head2_load = pref2[j]
                            tail2_load = pref2[-1] - head2_load
                            if head1_load + tail2_load > Q or head2_load + tail1_load > Q:
                                continue
                            v_end = 0 if j == 0 else route2[j - 1]
                            v_next = 0 if j == len(route2) else route2[j]
                            delta = (d[u_end][v_next] + d[v_end][u_next]) - (d[u_end][u_next] + d[v_end][v_next])
                            total_ops += 1
                            is_tabu = tabu_until.get(("2opt*", u_end, v_end), 0) > iters
                            if is_tabu and (current_cost + delta >= best_cost - 1e-9):
                                continue
                            if delta < best_delta:
                                best_delta = delta
                                best_move = ("2opt*", r1, i, r2, j, u_end, v_end)

            if best_move is None:
                break

            # Apply best move
            mtype = best_move[0]
            if mtype == "reloc":
                _, r1, i, r2, pos, u = best_move
                routes[r1].pop(i)
                routes[r2].insert(pos, u)
                loads[r1] -= demands[u]
                loads[r2] += demands[u]
                tabu_until[("reloc", u, r1)] = iters + self.tabu_tenure
            elif mtype == "swap":
                _, r1, i, r2, j, u, v = best_move
                routes[r1][i], routes[r2][j] = v, u
                loads[r1] = loads[r1] - demands[u] + demands[v]
                loads[r2] = loads[r2] - demands[v] + demands[u]
                tabu_until[("swap", u, v)] = iters + self.tabu_tenure
            elif mtype == "2opt":
                _, r1, i, j, u, v = best_move
                routes[r1][i:j + 1] = reversed(routes[r1][i:j + 1])
                tabu_until[("2opt", min(u, v), max(u, v))] = iters + self.tabu_tenure
            elif mtype == "2opt*":
                _, r1, i, r2, j, u_end, v_end = best_move
                new_r1 = routes[r1][:i] + routes[r2][j:]
                new_r2 = routes[r2][:j] + routes[r1][i:]
                routes[r1] = new_r1
                routes[r2] = new_r2
                loads[r1] = sum(demands[c] for c in new_r1)
                loads[r2] = sum(demands[c] for c in new_r2)
                tabu_until[("2opt*", u_end, v_end)] = iters + self.tabu_tenure

            # Remove empty routes
            if any(not r for r in routes):
                paired = [(r, l) for r, l in zip(routes, loads) if r]
                routes = [p[0] for p in paired]
                loads = [p[1] for p in paired]

            current_cost += best_delta
            if current_cost < best_cost - 1e-9:
                best_cost = current_cost
                best_routes = [r[:] for r in routes]
                history.append((time.perf_counter() - start_time, best_cost))

        wall_time = time.perf_counter() - start_time
        true_best = self.instance.solution_cost(best_routes)
        sol = CVRPSolution(
            algorithm="Tabu_Search",
            routes=best_routes,
            total_cost=true_best,
            is_feasible=False,
            metrics=SolverMetrics(
                primitive_ops=total_ops,
                wall_time_sec=wall_time,
                iterations_or_gens=iters,
                convergence_history=history,
            ),
            seed=self.seed,
        )
        ok, _ = verify_solution(self.instance, sol, strict_fleet=False)
        sol.is_feasible = ok
        return sol


if __name__ == "__main__":
    from instance_generator import generate_medidrone_instance
    inst = generate_medidrone_instance(n=100, seed=562)
    sol = TabuSearchSolver(inst, max_iterations=150, time_limit=2.0, seed=42).solve()
    print(f"[ts_solver.py] Cost={sol.total_cost:.2f}, Feasible={sol.is_feasible}, Iters={sol.metrics.iterations_or_gens}, Ops={sol.metrics.primitive_ops:,}, Time={sol.metrics.wall_time_sec:.3f}s")
