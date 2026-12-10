"""
tsplib_parser.py (Version 02 - CMP3005 Term Project)
Parser for TSPLIB / CVRPLIB (.vrp) benchmark files (e.g., Augerat Set A).
Rounds EUC_2D distances to the nearest integer per CVRPLIB specification.
"""
import re
from typing import List, Tuple
from cvrp_core import CVRPInstance


def parse_vrp_file(filepath: str) -> CVRPInstance:
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    name = "CVRPLIB_Instance"
    dimension = 0
    capacity = 0
    num_drones = 0
    coords_dict = {}
    demands_dict = {}
    depot_id = 1
    section = None

    for line in lines:
        if line.startswith("NAME"):
            name = line.split(":", 1)[1].strip()
            m = re.search(r"-k(\d+)", name)
            if m:
                num_drones = int(m.group(1))
        elif line.startswith("DIMENSION"):
            dimension = int(line.split(":", 1)[1].strip())
        elif line.startswith("CAPACITY"):
            capacity = int(line.split(":", 1)[1].strip())
        elif line == "NODE_COORD_SECTION":
            section = "COORD"
        elif line == "DEMAND_SECTION":
            section = "DEMAND"
        elif line == "DEPOT_SECTION":
            section = "DEPOT"
        elif line == "EOF":
            break
        elif section == "COORD":
            parts = line.split()
            coords_dict[int(parts[0])] = (float(parts[1]), float(parts[2]))
        elif section == "DEMAND":
            parts = line.split()
            demands_dict[int(parts[0])] = int(parts[1])
        elif section == "DEPOT":
            val = int(line.split()[0])
            if val != -1:
                depot_id = val

    # Re-index so depot is at index 0 and customers at 1..n
    other_ids = sorted(i for i in range(1, dimension + 1) if i != depot_id)
    ordered_ids = [depot_id] + other_ids
    coords: List[Tuple[float, float]] = [coords_dict[i] for i in ordered_ids]
    demands: List[int] = [demands_dict[i] for i in ordered_ids]

    if num_drones == 0:
        import math
        num_drones = math.ceil(sum(demands) / capacity) + 1

    return CVRPInstance(
        name=name,
        coords=coords,
        demands=demands,
        capacity=capacity,
        num_drones=num_drones,
        bosphorus_x=None,
        bosphorus_penalty=0.0,
        round_int=True,
    )
