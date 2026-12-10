import os
import sys
import tempfile
import unittest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from instance_generator import generate_tiny_instance, generate_medidrone_instance
from exact_solver import solve_exact
from clarke_wright import solve_clarke_wright
from ga_solver import GASolver
from ts_solver import TabuSearchSolver
from feasibility_checker import verify_solution
from tsplib_parser import parse_vrp_file


class TestSolversAndParser(unittest.TestCase):
    def test_tsplib_parser_euc2d_rounding(self) -> None:
        sample_vrp = (
            "NAME : Test-n4-k2\n"
            "TYPE : CVRP\n"
            "DIMENSION : 4\n"
            "EDGE_WEIGHT_TYPE : EUC_2D\n"
            "CAPACITY : 20\n"
            "NODE_COORD_SECTION\n"
            "1 0 0\n"
            "2 3 4\n"
            "3 6 8\n"
            "4 10 0\n"
            "DEMAND_SECTION\n"
            "1 0\n"
            "2 10\n"
            "3 10\n"
            "4 10\n"
            "DEPOT_SECTION\n"
            "1\n"
            "-1\n"
            "EOF\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".vrp", delete=False) as tmp:
            tmp.write(sample_vrp)
            tmp_path = tmp.name
        try:
            inst = parse_vrp_file(tmp_path)
            self.assertEqual(inst.num_clinics, 3)
            self.assertEqual(inst.capacity, 20)
            self.assertEqual(inst.num_drones, 2)
            self.assertEqual(inst.dist_matrix[0][1], 5.0)
        finally:
            os.remove(tmp_path)

    def test_clarke_wright_feasible_and_deterministic(self) -> None:
        inst = generate_medidrone_instance(n=20, seed=562)
        sol1 = solve_clarke_wright(inst)
        sol2 = solve_clarke_wright(inst)
        ok, errs = verify_solution(inst, sol1, strict_fleet=False)
        self.assertTrue(ok, f"CW infeasible: {errs}")
        self.assertEqual(sol1.total_cost, sol2.total_cost)

    def test_exact_vs_metaheuristics_on_tiny_n7(self) -> None:
        inst = generate_tiny_instance(n=7, seed=107)
        exact_sol = solve_exact(inst)
        ga_sol = GASolver(inst, pop_size=30, max_generations=60, time_limit=1.0, seed=101).solve()
        ts_sol = TabuSearchSolver(inst, max_iterations=100, time_limit=1.0, seed=101).solve()

        for sol in (exact_sol, ga_sol, ts_sol):
            ok, errs = verify_solution(inst, sol, strict_fleet=True)
            self.assertTrue(ok, f"Infeasible {sol.algorithm}: {errs}")

        self.assertAlmostEqual(ga_sol.total_cost, exact_sol.total_cost, places=4)
        self.assertAlmostEqual(ts_sol.total_cost, exact_sol.total_cost, places=4)

    def test_ga_memetic_and_tabu_on_n15(self) -> None:
        inst = generate_medidrone_instance(n=15, seed=562)
        cw_sol = solve_clarke_wright(inst)
        ga_mem = GASolver(inst, pop_size=25, max_generations=30, memetic=True, time_limit=1.0, seed=101).solve()
        ts_sol = TabuSearchSolver(inst, max_iterations=80, time_limit=1.0, seed=101).solve()

        ok_ga, _ = verify_solution(inst, ga_mem, strict_fleet=False)
        ok_ts, _ = verify_solution(inst, ts_sol, strict_fleet=False)
        self.assertTrue(ok_ga)
        self.assertTrue(ok_ts)
        self.assertLessEqual(ga_mem.total_cost, cw_sol.total_cost + 1e-6)
        self.assertLessEqual(ts_sol.total_cost, cw_sol.total_cost + 1e-6)


if __name__ == "__main__":
    unittest.main()
