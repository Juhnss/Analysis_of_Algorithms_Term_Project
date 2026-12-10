"""
benchmark_v2.py (Version 02 - CMP3005 Term Project)
Executes the complete experimental suite:
  1. Tiny ground-truth instances (n=7, 8, 9) with Exact DP optimum & 10-seed hit rates
  2. MediDrone Istanbul n=100 10-seed equal-time-budget comparison + Wilcoxon test
  3. Bosphorus penalty impact (P=0 vs P=150) on strait crossings
  4. Task 6 log-log empirical complexity scaling sweep (n in {15, 30, 50, 80, 100, 150, 200})
  5. Task 7 parameter sensitivity study (Tabu tenure & GA mutation rate)
Saves all raw CSVs and JSON route telemetry to results/.
"""
import csv
import json
import os
import statistics
from typing import List
import numpy as np
from scipy.stats import wilcoxon

from instance_generator import generate_medidrone_instance, generate_tiny_instance
from exact_solver import solve_exact
from clarke_wright import solve_clarke_wright
from ga_solver import GASolver
from ts_solver import TabuSearchSolver
from feasibility_checker import verify_solution

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]


def run_tiny_experiments() -> None:
    rows = []
    print("\n=== 1. TINY INSTANCES (n=7, 8, 9) GROUND TRUTH ===")
    for n in (7, 8, 9):
        inst = generate_tiny_instance(n, seed=100 + n)
        opt_sol = solve_exact(inst)
        cw_sol = solve_clarke_wright(inst)
        opt = opt_sol.total_cost

        for algo_name, runner in [
            ("GA_Split", lambda s: GASolver(inst, pop_size=40, max_generations=100, time_limit=0.5, seed=s).solve()),
            ("GA_Memetic", lambda s: GASolver(inst, pop_size=40, max_generations=100, memetic=True, time_limit=0.5, seed=s).solve()),
            ("Tabu_Search", lambda s: TabuSearchSolver(inst, max_iterations=150, time_limit=0.5, seed=s).solve()),
        ]:
            costs = []
            hits = 0
            times = []
            for s in SEEDS:
                sol = runner(s)
                ok, errs = verify_solution(inst, sol, strict_fleet=False)
                assert ok, f"Infeasible {algo_name} on n={n}: {errs}"
                costs.append(sol.total_cost)
                times.append(sol.metrics.wall_time_sec)
                if abs(sol.total_cost - opt) <= 1e-4:
                    hits += 1
            best_c = min(costs)
            mean_c = statistics.mean(costs)
            gap_best = 100.0 * (best_c - opt) / opt
            gap_mean = 100.0 * (mean_c - opt) / opt
            rows.append({
                "n": n, "opt": round(opt, 4), "cw_cost": round(cw_sol.total_cost, 4),
                "algorithm": algo_name, "best": round(best_c, 4), "mean": round(mean_c, 4),
                "std": round(statistics.stdev(costs), 4), "opt_hits_of_10": hits,
                "gap_best_pct": round(gap_best, 3), "gap_mean_pct": round(gap_mean, 3),
                "mean_time_s": round(statistics.mean(times), 4),
            })
            print(f"n={n} OPT={opt:.2f} | {algo_name:11s}: Best={best_c:.2f} (Gap {gap_best:.2f}%), Hits={hits}/10")

    with open(os.path.join(OUT_DIR, "tiny_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_medidrone_100() -> None:
    print("\n=== 2. MEDIDRONE ISTANBUL (n=100, 10 SEEDS, BUDGET=2.5s) ===")
    inst = generate_medidrone_instance(n=100, seed=562)
    cw_sol = solve_clarke_wright(inst)
    cw_rc, cw_tc = inst.count_bosphorus_crossings(cw_sol.routes)
    print(f"Clarke-Wright Baseline: Cost={cw_sol.total_cost:.2f}, Routes={len(cw_sol.routes)}, StraitCrossRoutes={cw_rc} (TotalCross={cw_tc})")

    budget = 2.5
    all_rows = []
    conv_rows = []
    algo_costs = {"GA_Split": [], "GA_Memetic": [], "Tabu_Search": []}
    best_overall = {}

    for algo_name in ("GA_Split", "GA_Memetic", "Tabu_Search"):
        costs = []
        times = []
        ops_list = []
        best_sol = None
        for s in SEEDS:
            if algo_name == "GA_Split":
                sol = GASolver(inst, pop_size=60, max_generations=5000, memetic=False, time_limit=budget, seed=s).solve()
            elif algo_name == "GA_Memetic":
                sol = GASolver(inst, pop_size=50, max_generations=5000, memetic=True, time_limit=budget, seed=s).solve()
            else:
                sol = TabuSearchSolver(inst, max_iterations=5000, time_limit=budget, seed=s).solve()

            ok, errs = verify_solution(inst, sol, strict_fleet=False)
            assert ok, f"Infeasible {algo_name} seed={s}: {errs}"
            rc, tc = inst.count_bosphorus_crossings(sol.routes)
            costs.append(sol.total_cost)
            times.append(sol.metrics.wall_time_sec)
            ops_list.append(sol.metrics.primitive_ops)
            algo_costs[algo_name].append(sol.total_cost)
            all_rows.append({
                "instance": inst.name, "algorithm": algo_name, "seed": s,
                "cost": round(sol.total_cost, 4), "routes": len(sol.routes),
                "strait_crossing_routes": rc, "total_crossings": tc,
                "iters_or_gens": sol.metrics.iterations_or_gens,
                "primitive_ops": sol.metrics.primitive_ops,
                "wall_time_s": round(sol.metrics.wall_time_sec, 4),
            })
            if best_sol is None or sol.total_cost < best_sol.total_cost:
                best_sol = sol

            if s == SEEDS[0]:
                for t_pt, c_pt in sol.metrics.convergence_history:
                    conv_rows.append({"algorithm": algo_name, "time_s": round(t_pt, 4), "cost": round(c_pt, 4)})

        best_rc, best_tc = inst.count_bosphorus_crossings(best_sol.routes)
        best_overall[algo_name] = {
            "cost": round(best_sol.total_cost, 4),
            "routes": best_sol.routes,
            "strait_crossing_routes": best_rc,
            "total_crossings": best_tc,
        }
        print(f"{algo_name:11s}: Best={min(costs):.2f}, Mean={statistics.mean(costs):.2f}, Std={statistics.stdev(costs):.2f}, StraitCrossRoutes={best_rc}")

    # Wilcoxon signed-rank test: GA_Split vs Tabu_Search & GA_Memetic vs Tabu_Search
    stat1, p1 = wilcoxon(algo_costs["GA_Split"], algo_costs["Tabu_Search"])
    stat2, p2 = wilcoxon(algo_costs["GA_Memetic"], algo_costs["Tabu_Search"])
    print(f"Wilcoxon GA_Split vs Tabu_Search: stat={stat1:.2f}, p={p1:.5f}")
    print(f"Wilcoxon GA_Memetic vs Tabu_Search: stat={stat2:.2f}, p={p2:.5f}")

    # Bosphorus penalty impact: P=0 vs P=150
    inst_p0 = generate_medidrone_instance(n=100, seed=562, bosphorus_penalty=0.0, name="MediDrone_P0")
    ts_p0 = TabuSearchSolver(inst_p0, max_iterations=5000, time_limit=budget, seed=SEEDS[0]).solve()
    rc0, tc0 = inst_p0.count_bosphorus_crossings(ts_p0.routes)
    print(f"Bosphorus P=0 vs P=150 (TS seed {SEEDS[0]}): P=0 -> {rc0} crossing routes ({tc0} crossings); P=150 -> {best_overall['Tabu_Search']['strait_crossing_routes']} crossing routes ({best_overall['Tabu_Search']['total_crossings']} crossings)")

    with open(os.path.join(OUT_DIR, "medidrone_100_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(OUT_DIR, "convergence_n100.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["algorithm", "time_s", "cost"])
        w.writeheader()
        w.writerows(conv_rows)
    with open(os.path.join(OUT_DIR, "best_routes_n100.json"), "w") as f:
        json.dump({
            "coords": inst.coords,
            "demands": inst.demands,
            "cw_cost": round(cw_sol.total_cost, 4),
            "wilcoxon_ga_vs_ts_p": float(p1),
            "wilcoxon_memetic_vs_ts_p": float(p2),
            "p0_crossing_routes": rc0,
            "p0_total_crossings": tc0,
            "best": best_overall,
        }, f, indent=2)


def run_scaling_sweep() -> None:
    print("\n=== 3. TASK 6 LOG-LOG COMPLEXITY SCALING SWEEP ===")
    ns = [15, 30, 50, 80, 100, 150, 200]
    rows = []
    for n in ns:
        inst = generate_medidrone_instance(n=n, seed=562 + n)
        ga = GASolver(inst, pop_size=30, max_generations=15, time_limit=None, seed=42).solve()
        ts = TabuSearchSolver(inst, max_iterations=15, time_limit=None, seed=42).solve()
        ga_t_per_gen = ga.metrics.wall_time_sec / max(1, ga.metrics.iterations_or_gens)
        ts_t_per_iter = ts.metrics.wall_time_sec / max(1, ts.metrics.iterations_or_gens)
        rows.append({
            "n": n,
            "ga_time_per_gen_s": round(ga_t_per_gen, 6),
            "ga_ops_per_gen": round(ga.metrics.primitive_ops / max(1, ga.metrics.iterations_or_gens), 1),
            "ts_time_per_iter_s": round(ts_t_per_iter, 6),
            "ts_ops_per_iter": round(ts.metrics.primitive_ops / max(1, ts.metrics.iterations_or_gens), 1),
        })
        print(f"n={n:3d} | GA/gen={ga_t_per_gen*1000:7.2f} ms | TS/iter={ts_t_per_iter*1000:7.2f} ms")

    log_n = np.log([r["n"] for r in rows])
    slope_ga, _ = np.polyfit(log_n, np.log([r["ga_time_per_gen_s"] for r in rows]), 1)
    slope_ts, _ = np.polyfit(log_n, np.log([r["ts_time_per_iter_s"] for r in rows]), 1)
    print(f"Empirical Log-Log Slopes: GA={slope_ga:.3f} (Theory <= 2.0, O(n*L)), TS={slope_ts:.3f} (Theory = 2.0, O(n^2))")

    with open(os.path.join(OUT_DIR, "scaling_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_sensitivity_study() -> None:
    print("\n=== 4. TASK 7 PARAMETER SENSITIVITY STUDY (n=60) ===")
    inst = generate_medidrone_instance(n=60, seed=562)
    rows = []
    for tenure in (5, 10, 15, 25, 40):
        costs = [TabuSearchSolver(inst, max_iterations=5000, tabu_tenure=tenure, time_limit=1.0, seed=s).solve().total_cost for s in SEEDS[:5]]
        rows.append({"algorithm": "Tabu_Search", "param": "tabu_tenure", "value": tenure, "mean_cost": round(statistics.mean(costs), 2), "best_cost": round(min(costs), 2)})
        print(f"TS tenure={tenure:2d}: Mean={statistics.mean(costs):.2f}, Best={min(costs):.2f}")

    for mut in (0.05, 0.15, 0.25, 0.40):
        costs = [GASolver(inst, pop_size=50, max_generations=5000, mutation_rate=mut, time_limit=1.0, seed=s).solve().total_cost for s in SEEDS[:5]]
        rows.append({"algorithm": "GA_Split", "param": "mutation_rate", "value": mut, "mean_cost": round(statistics.mean(costs), 2), "best_cost": round(min(costs), 2)})
        print(f"GA mut={mut:.2f}: Mean={statistics.mean(costs):.2f}, Best={min(costs):.2f}")

    with open(os.path.join(OUT_DIR, "sensitivity_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run_tiny_experiments()
    run_medidrone_100()
    run_scaling_sweep()
    run_sensitivity_study()
    print("\n[benchmark_v2.py] All Version 02 experiments completed and saved to results/.")
