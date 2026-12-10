import os
import sys
import unittest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cvrp_core import CVRPInstance, CVRPSolution, SolverMetrics, delta_intra_2opt, delta_relocate, delta_swap
from feasibility_checker import verify_solution


class TestCVRPCoreAndFeasibility(unittest.TestCase):
    def setUp(self) -> None:
        self.coords = [
            (500.0, 500.0),  # Depot (x=500 -> Asian side boundary)
            (200.0, 400.0),  # Eur
            (250.0, 450.0),  # Eur
            (700.0, 600.0),  # Asia
            (750.0, 550.0),  # Asia
        ]
        self.demands = [0, 10, 15, 20, 10]
        self.inst = CVRPInstance("test_inst", self.coords, self.demands, capacity=40, num_drones=2)

    def test_distance_matrix_symmetry_and_zero_diagonal(self) -> None:
        d = self.inst.dist_matrix
        n = len(self.coords)
        for i in range(n):
            self.assertEqual(d[i][i], 0.0)
            for j in range(i + 1, n):
                self.assertAlmostEqual(d[i][j], d[j][i], places=9)

    def test_triangle_inequality_with_bosphorus_penalty(self) -> None:
        d = self.inst.dist_matrix
        n = len(self.coords)
        for i in range(n):
            for k in range(n):
                for j in range(n):
                    self.assertLessEqual(d[i][j], d[i][k] + d[k][j] + 1e-9)

    def test_o1_delta_helpers_match_full_recalculation(self) -> None:
        d = self.inst.dist_matrix
        r1 = [1, 2]
        r2 = [3, 4]

        # Relocate clinic 1 from r1[0] into r2[1]
        d_est = delta_relocate(r1, 0, r2, 1, d)
        d_true = self.inst.solution_cost([[2], [3, 1, 4]]) - self.inst.solution_cost([r1, r2])
        self.assertAlmostEqual(d_est, d_true, places=9)

        # Swap r1[1] and r2[0]
        s_est = delta_swap(r1, 1, r2, 0, d)
        s_true = self.inst.solution_cost([[1, 3], [2, 4]]) - self.inst.solution_cost([r1, r2])
        self.assertAlmostEqual(s_est, s_true, places=9)

        # Intra-route 2-opt on [1, 2, 3, 4]
        r_long = [1, 2, 3, 4]
        t_est = delta_intra_2opt(r_long, 1, 2, d)
        t_true = self.inst.route_cost([1, 3, 2, 4]) - self.inst.route_cost(r_long)
        self.assertAlmostEqual(t_est, t_true, places=9)

    def test_feasibility_checker_catches_violations(self) -> None:
        valid_routes = [[1, 2], [3, 4]]
        valid_sol = CVRPSolution("test", valid_routes, self.inst.solution_cost(valid_routes), True, SolverMetrics())
        ok, errs = verify_solution(self.inst, valid_sol, strict_fleet=True)
        self.assertTrue(ok, f"Expected valid solution, got {errs}")

        # Overload violation: demand 10+15+20 = 45 > Q=40
        bad_routes = [[1, 2, 3], [4]]
        bad_sol = CVRPSolution("test", bad_routes, self.inst.solution_cost(bad_routes), True, SolverMetrics())
        ok, errs = verify_solution(self.inst, bad_sol, strict_fleet=True)
        self.assertFalse(ok)
        self.assertTrue(any("overload" in e.lower() for e in errs))


if __name__ == "__main__":
    unittest.main()
