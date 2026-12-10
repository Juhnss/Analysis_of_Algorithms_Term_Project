"""Root entrypoint to run the MediDrone Istanbul CVRP benchmark suite."""
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from benchmark_v2 import (
    run_tiny_experiments,
    run_medidrone_100,
    run_scaling_sweep,
    run_sensitivity_study,
)

if __name__ == "__main__":
    run_tiny_experiments()
    run_medidrone_100()
    run_scaling_sweep()
    run_sensitivity_study()
    print("\n[main.py] Full CMP 3005 benchmark suite completed. Outputs saved to results/.")
