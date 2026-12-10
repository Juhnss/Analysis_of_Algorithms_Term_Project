"""
ga_solver.py (Version 02 - CMP3005 Term Project, Task 4)
Genetic Algorithm with Giant Tour + Prins' Split DP, Binary Tournament,
Order Crossover (OX), Inversion Mutation, Elitism, Duplicate Rejection,
Clarke-Wright Seeding, and optional Memetic 2-opt local search.
"""
import random
import time
from typing import List, Tuple, Optional
from cvrp_core import CVRPInstance, CVRPSolution, SolverMetrics, delta_intra_2opt
from clarke_wright import solve_clarke_wright
from feasibility_checker import verify_solution


class GASolver:
    def __init__(
        self,
        instance: CVRPInstance,
        pop_size: int = 60,
        max_generations: int = 250,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.20,
        elite_size: int = 2,
        memetic: bool = False,
        time_limit: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        self.instance = instance
        self.pop_size = pop_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size
        self.memetic = memetic
        self.time_limit = time_limit
        self.seed = seed

    def split_dp(self, tour: List[int]) -> Tuple[float, List[List[int]], int]:
        """Prins' Split DP: optimal partitioning of giant tour in O(n * L) <= O(n^2)."""
        n = len(tour)
        d = self.instance.dist_matrix
        demands = self.instance.demands
        Q = self.instance.capacity
        INF = float("inf")
        V = [INF] * (n + 1)
        P = [0] * (n + 1)
        V[0] = 0.0
        ops = 0

        for i in range(n):
            if V[i] >= INF:
                continue
            load = 0
            cost = 0.0
            for j in range(i, n):
                u = tour[j]
                load += demands[u]
                if load > Q:
                    break
                if j == i:
                    cost = d[0][u] + d[u][0]
                else:
                    prev = tour[j - 1]
                    cost = cost - d[prev][0] + d[prev][u] + d[u][0]
                ops += 1
                cand = V[i] + cost
                if cand < V[j + 1]:
                    V[j + 1] = cand
                    P[j + 1] = i

        # Reconstruct routes
        routes: List[List[int]] = []
        idx = n
        while idx > 0:
            prev_idx = P[idx]
            routes.append(tour[prev_idx:idx])
            idx = prev_idx
        routes.reverse()
        return V[n], routes, ops

    def _local_2opt_routes(self, routes: List[List[int]]) -> Tuple[List[List[int]], int]:
        """Optional memetic intra-route 2-opt polish."""
        d = self.instance.dist_matrix
        ops = 0
        polished: List[List[int]] = []
        for r in routes:
            if len(r) < 3:
                polished.append(r)
                continue
            cur = r[:]
            improved = True
            while improved:
                improved = False
                m = len(cur)
                for i in range(m - 1):
                    for j in range(i + 1, m):
                        delta = delta_intra_2opt(cur, i, j, d)
                        ops += 1
                        if delta < -1e-9:
                            cur[i:j + 1] = reversed(cur[i:j + 1])
                            improved = True
                            break
                    if improved:
                        break
            polished.append(cur)
        return polished, ops

    @staticmethod
    def _order_crossover(p1: List[int], p2: List[int], rng: random.Random) -> List[int]:
        n = len(p1)
        a, b = sorted(rng.sample(range(n), 2))
        child = [-1] * n
        child[a:b + 1] = p1[a:b + 1]
        in_seg = set(p1[a:b + 1])
        pos = (b + 1) % n
        for gene in p2[b + 1:] + p2[:b + 1]:
            if gene not in in_seg:
                child[pos] = gene
                pos = (pos + 1) % n
        return child

    @staticmethod
    def _mutate_inversion(chrom: List[int], rng: random.Random) -> List[int]:
        n = len(chrom)
        if n < 2:
            return chrom[:]
        a, b = sorted(rng.sample(range(n), 2))
        res = chrom[:]
        res[a:b + 1] = reversed(res[a:b + 1])
        return res

    def solve(self) -> CVRPSolution:
        rng = random.Random(self.seed)
        start_time = time.perf_counter()
        n = self.instance.num_clinics
        total_ops = 0

        # Seed population with Clarke-Wright Savings + random permutations
        cw_sol = solve_clarke_wright(self.instance)
        cw_tour = [c for r in cw_sol.routes for c in r]
        population: List[List[int]] = [cw_tour]
        seen = {tuple(cw_tour)}
        base = list(range(1, n + 1))
        while len(population) < self.pop_size:
            cand = base[:]
            rng.shuffle(cand)
            t_cand = tuple(cand)
            if t_cand not in seen:
                seen.add(t_cand)
                population.append(cand)

        evaluated: List[Tuple[float, List[int], List[List[int]]]] = []
        for chrom in population:
            cost, routes, ops = self.split_dp(chrom)
            total_ops += ops
            evaluated.append((cost, chrom, routes))
        evaluated.sort(key=lambda x: x[0])

        best_cost, best_chrom, best_routes = evaluated[0][0], evaluated[0][1][:], [r[:] for r in evaluated[0][2]]
        history: List[Tuple[float, float]] = [(time.perf_counter() - start_time, best_cost)]
        gens = 0

        while gens < self.max_generations:
            if self.time_limit is not None and (time.perf_counter() - start_time) >= self.time_limit:
                break
            gens += 1
            next_pop: List[Tuple[float, List[int], List[List[int]]]] = []
            next_seen = set()

            # Elitism
            for idx in range(min(self.elite_size, len(evaluated))):
                c_val, ch, rts = evaluated[idx]
                t_ch = tuple(ch)
                if t_ch not in next_seen:
                    next_seen.add(t_ch)
                    next_pop.append((c_val, ch[:], [r[:] for r in rts]))

            attempts = 0
            while len(next_pop) < self.pop_size and attempts < self.pop_size * 4:
                attempts += 1
                # Binary tournament selection
                i1, i2 = rng.sample(range(len(evaluated)), 2)
                p1 = evaluated[i1][1] if evaluated[i1][0] < evaluated[i2][0] else evaluated[i2][1]
                j1, j2 = rng.sample(range(len(evaluated)), 2)
                p2 = evaluated[j1][1] if evaluated[j1][0] < evaluated[j2][0] else evaluated[j2][1]

                if rng.random() < self.crossover_rate and n >= 2:
                    child = self._order_crossover(p1, p2, rng)
                else:
                    child = p1[:]

                if rng.random() < self.mutation_rate:
                    child = self._mutate_inversion(child, rng)

                t_child = tuple(child)
                if t_child in next_seen:
                    continue
                next_seen.add(t_child)

                cost, routes, ops = self.split_dp(child)
                total_ops += ops
                if self.memetic:
                    routes, m_ops = self._local_2opt_routes(routes)
                    total_ops += m_ops
                    child = [c for r in routes for c in r]
                    cost = self.instance.solution_cost(routes)
                next_pop.append((cost, child, routes))

            # Fill remaining if duplicates exhausted attempts
            while len(next_pop) < self.pop_size:
                cand = base[:]
                rng.shuffle(cand)
                cost, routes, ops = self.split_dp(cand)
                total_ops += ops
                next_pop.append((cost, cand, routes))

            next_pop.sort(key=lambda x: x[0])
            evaluated = next_pop
            if evaluated[0][0] < best_cost - 1e-9:
                best_cost = evaluated[0][0]
                best_chrom = evaluated[0][1][:]
                best_routes = [r[:] for r in evaluated[0][2]]
                history.append((time.perf_counter() - start_time, best_cost))

        wall_time = time.perf_counter() - start_time
        sol = CVRPSolution(
            algorithm="GA_Memetic" if self.memetic else "GA_Split",
            routes=best_routes,
            total_cost=self.instance.solution_cost(best_routes),
            is_feasible=False,
            metrics=SolverMetrics(
                primitive_ops=total_ops,
                wall_time_sec=wall_time,
                iterations_or_gens=gens,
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
    sol = GASolver(inst, pop_size=40, max_generations=60, time_limit=2.0, seed=42).solve()
    print(f"[ga_solver.py] Cost={sol.total_cost:.2f}, Feasible={sol.is_feasible}, Gens={sol.metrics.iterations_or_gens}, Ops={sol.metrics.primitive_ops:,}, Time={sol.metrics.wall_time_sec:.3f}s")
