"""
instance_generator.py (Version 02 - CMP3005 Term Project)
Generates:
1. Unique MediDrone Istanbul instance (Task 2b): 1000x1000 square, depot at (500,500),
   European (x < 500) & Asian (x >= 500) sides, 5 clusters + 20% uniform random,
   n=100, q_i in [1,30], Q=100, K=ceil(sum(q)/Q)+1, Bosphorus penalty P=150.
2. Tiny ground-truth instances (Task 2c): n=7, 8, 9.
3. Scaling sweep instances (Task 6): n in {15, 30, 50, 80, 100, 150, 200}.
"""
import math
import random
from typing import List, Tuple
from cvrp_core import CVRPInstance


def generate_medidrone_instance(
    n: int = 100,
    seed: int = 562,
    capacity: int = 100,
    bosphorus_penalty: float = 150.0,
    name: str = "MediDrone_Istanbul_100",
) -> CVRPInstance:
    rng = random.Random(seed)
    coords: List[Tuple[float, float]] = [(500.0, 500.0)]  # Depot at center

    # 5 clusters across European (x < 500) and Asian (x >= 500) sides
    cluster_centers = [
        (220.0, 720.0),  # European North (Şişli/Beşiktaş)
        (180.0, 320.0),  # European South (Fatih/Bakırköy)
        (360.0, 560.0),  # European Bosphorus Shore
        (740.0, 680.0),  # Asian North (Beykoz/Ümraniye)
        (780.0, 280.0),  # Asian South (Kadıköy/Maltepe)
    ]

    n_uniform = max(1, int(round(0.20 * n)))
    n_clustered = n - n_uniform

    for i in range(n_clustered):
        cx, cy = cluster_centers[i % len(cluster_centers)]
        x = min(985.0, max(15.0, rng.gauss(cx, 65.0)))
        y = min(985.0, max(15.0, rng.gauss(cy, 65.0)))
        coords.append((x, y))

    for _ in range(n_uniform):
        x = rng.uniform(15.0, 985.0)
        y = rng.uniform(15.0, 985.0)
        coords.append((x, y))

    demands = [0] + [rng.randint(1, 30) for _ in range(n)]
    num_drones = math.ceil(sum(demands) / capacity) + 1

    return CVRPInstance(
        name=name,
        coords=coords,
        demands=demands,
        capacity=capacity,
        num_drones=num_drones,
        bosphorus_x=500.0,
        bosphorus_penalty=bosphorus_penalty,
        round_int=False,
    )


def generate_tiny_instance(n: int, seed: int) -> CVRPInstance:
    """Tiny ground-truth instances (n=7, 8, 9) with Q=50 for exact solver verification."""
    return generate_medidrone_instance(
        n=n,
        seed=seed,
        capacity=50,
        bosphorus_penalty=150.0,
        name=f"MediDrone_Tiny_n{n}",
    )


if __name__ == "__main__":
    inst = generate_medidrone_instance(n=100, seed=562)
    eur = sum(1 for i in range(1, 101) if inst.side(i) == 0)
    asia = 100 - eur
    print(f"[instance_generator.py] {inst.name}: n={inst.num_clinics}, Q={inst.capacity}, K={inst.num_drones}, Eur={eur}, Asia={asia}, SumQ={sum(inst.demands)}")
