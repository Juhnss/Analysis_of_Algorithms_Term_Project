"""
cvrp_core.py (Version 02 - CMP3005 Term Project)
Shared data contracts, O(1) delta evaluation helpers, and distance utilities
for MediDrone Istanbul CVRP.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import math


@dataclass
class CVRPInstance:
    name: str
    coords: List[Tuple[float, float]]   # index 0 = depot, 1..n = clinics
    demands: List[int]                  # index 0 = 0, 1..n = q_i
    capacity: int                       # Q
    num_drones: int                     # K
    bosphorus_x: Optional[float] = 500.0
    bosphorus_penalty: float = 150.0    # P = 150
    round_int: bool = False             # True for CVRPLIB EUC_2D
    dist_matrix: List[List[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.dist_matrix:
            self.dist_matrix = self._compute_dist_matrix()

    @property
    def num_clinics(self) -> int:
        return len(self.coords) - 1

    def side(self, idx: int) -> int:
        """0 = European (x < 500), 1 = Asian (x >= 500)."""
        if self.bosphorus_x is None:
            return 0
        return 0 if self.coords[idx][0] < self.bosphorus_x else 1

    def _compute_dist_matrix(self) -> List[List[float]]:
        n_total = len(self.coords)
        mat = [[0.0] * n_total for _ in range(n_total)]
        for i in range(n_total):
            xi, yi = self.coords[i]
            si = self.side(i)
            for j in range(i + 1, n_total):
                xj, yj = self.coords[j]
                d = math.hypot(xi - xj, yi - yj)
                if self.round_int:
                    d = float(int(round(d)))
                elif self.bosphorus_x is not None and si != self.side(j):
                    d += self.bosphorus_penalty
                mat[i][j] = d
                mat[j][i] = d
        return mat

    def route_cost(self, route: List[int]) -> float:
        if not route:
            return 0.0
        d = self.dist_matrix
        cost = d[0][route[0]] + d[route[-1]][0]
        for idx in range(len(route) - 1):
            cost += d[route[idx]][route[idx + 1]]
        return cost

    def solution_cost(self, routes: List[List[int]]) -> float:
        return sum(self.route_cost(r) for r in routes if r)

    def count_bosphorus_crossings(self, routes: List[List[int]]) -> Tuple[int, int]:
        """Returns (routes_crossing_strait, total_strait_crossings)."""
        if self.bosphorus_x is None:
            return 0, 0
        routes_crossing = 0
        total_crossings = 0
        for r in routes:
            if not r:
                continue
            seq = [0] + r + [0]
            rc = sum(1 for k in range(len(seq) - 1) if self.side(seq[k]) != self.side(seq[k + 1]))
            total_crossings += rc
            if rc > 0:
                routes_crossing += 1
        return routes_crossing, total_crossings


@dataclass
class SolverMetrics:
    primitive_ops: int = 0
    wall_time_sec: float = 0.0
    iterations_or_gens: int = 0
    convergence_history: List[Tuple[float, float]] = field(default_factory=list)  # (time_sec, best_cost)


@dataclass
class CVRPSolution:
    algorithm: str
    routes: List[List[int]]
    total_cost: float
    is_feasible: bool
    metrics: SolverMetrics
    seed: Optional[int] = None


def delta_intra_2opt(route: List[int], i: int, j: int, d: List[List[float]]) -> float:
    """O(1) cost change for reversing route[i:j+1]."""
    a = 0 if i == 0 else route[i - 1]
    b = route[i]
    c = route[j]
    e = 0 if j == len(route) - 1 else route[j + 1]
    return (d[a][c] + d[b][e]) - (d[a][b] + d[c][e])


def delta_relocate(
    r_from: List[int], idx_from: int,
    r_to: List[int], idx_to: int,
    d: List[List[float]]
) -> float:
    """O(1) cost change for moving r_from[idx_from] into r_to at position idx_to (different routes)."""
    u = r_from[idx_from]
    prev_u = 0 if idx_from == 0 else r_from[idx_from - 1]
    next_u = 0 if idx_from == len(r_from) - 1 else r_from[idx_from + 1]
    rem_delta = d[prev_u][next_u] - (d[prev_u][u] + d[u][next_u])

    prev_v = 0 if idx_to == 0 else r_to[idx_to - 1]
    next_v = 0 if idx_to == len(r_to) else r_to[idx_to]
    ins_delta = (d[prev_v][u] + d[u][next_v]) - d[prev_v][next_v]
    return rem_delta + ins_delta


def delta_swap(
    r1: List[int], i: int,
    r2: List[int], j: int,
    d: List[List[float]]
) -> float:
    """O(1) cost change for swapping r1[i] and r2[j] across two different routes."""
    u = r1[i]
    v = r2[j]
    p1 = 0 if i == 0 else r1[i - 1]
    n1 = 0 if i == len(r1) - 1 else r1[i + 1]
    p2 = 0 if j == 0 else r2[j - 1]
    n2 = 0 if j == len(r2) - 1 else r2[j + 1]
    old_cost = d[p1][u] + d[u][n1] + d[p2][v] + d[v][n2]
    new_cost = d[p1][v] + d[v][n1] + d[p2][u] + d[u][n2]
    return new_cost - old_cost


if __name__ == "__main__":
    coords = [(500.0, 500.0), (200.0, 400.0), (250.0, 450.0), (700.0, 600.0), (750.0, 550.0)]
    inst = CVRPInstance("test", coords, [0, 10, 15, 20, 10], capacity=40, num_drones=2)
    r1 = [1, 2]
    r2 = [3, 4]
    d = inst.dist_matrix
    # Verify O(1) delta_relocate matches full recalculation
    d_est = delta_relocate(r1, 0, r2, 1, d)
    r1_new = [2]
    r2_new = [3, 1, 4]
    d_true = inst.solution_cost([r1_new, r2_new]) - inst.solution_cost([r1, r2])
    assert abs(d_est - d_true) < 1e-9, f"Relocate delta mismatch: {d_est} vs {d_true}"
    # Verify O(1) delta_swap matches full recalculation
    s_est = delta_swap(r1, 1, r2, 0, d)
    s_true = inst.solution_cost([[1, 3], [2, 4]]) - inst.solution_cost([r1, r2])
    assert abs(s_est - s_true) < 1e-9, f"Swap delta mismatch: {s_est} vs {s_true}"
    print("[cvrp_core.py] All self-tests passed.")
