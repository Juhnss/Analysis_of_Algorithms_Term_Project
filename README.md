# MediDrone Istanbul — Capacitated Vehicle Routing Problem (CVRP)

**Course:** CMP 3005 – Analysis of Algorithms (Fall 2026–2027)  
**Lecturer:** Dr. Günet Eroğlu  
**Author:** Can Alasli (2100562)  
**Instance Seed:** `562` (last 4 digits of student ID `2100562`: `0562`)

---

## Repository Structure

```text
MediDrone-Istanbul-CVRP/
├── main.py                              # Root runner for all CMP 3005 experiments
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Standard Python exclusions
├── README.md                            # Project documentation & reproduction guide
├── src/
│   ├── cvrp_core.py                     # Data contracts, distance matrix, O(1) delta helpers
│   ├── instance_generator.py            # MediDrone Istanbul (n=100, P=150) & tiny instances
│   ├── tsplib_parser.py                 # CVRPLIB / Augerat Set A (.vrp) parser (EUC_2D)
│   ├── feasibility_checker.py           # Independent solution & capacity validator
│   ├── exact_solver.py                  # Held-Karp + Set-Partitioning DP for n=7,8,9
│   ├── clarke_wright.py                 # Deterministic O(n^2 log n) Clarke–Wright Savings
│   ├── ga_solver.py                     # Giant-Tour GA + O(n*L) Prins' Split DP + Memetic 2-opt
│   ├── ts_solver.py                     # Multi-neighborhood Tabu Search with O(1) delta moves
│   └── benchmark_v2.py                  # 10-seed evaluation, Wilcoxon test & log-log scaling
├── results/
│   ├── tiny_results.csv                 # Exact OPT vs. metaheuristics (n = 7, 8, 9)
│   ├── medidrone_100_results.csv        # 10-seed equal-budget (2.5s) benchmark (n = 100)
│   ├── convergence_n100.csv             # Time-to-convergence trace (seed = 101)
│   ├── scaling_results.csv              # Log-log complexity sweep (n = 15..200)
│   ├── sensitivity_results.csv          # Tabu tenure & GA mutation sensitivity (n = 60)
│   └── best_routes_n100.json            # Best route coordinates & Bosphorus crossings (seed=562)
├── docs/
│   ├── MediDrone_CMP3005_Report.pdf     # Final academic report (PDF)
│   ├── MediDrone_CMP3005_Report.docx    # Editable Word report (DOCX)
│   └── MediDrone_CMP3005_Presentation.pptx # Oral defense presentation (PPTX)
└── web/
    └── MediDrone_Istanbul_CVRP_v2.html  # Interactive browser dashboard
```

---

## Quick Start & Reproduction

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Full Benchmark Suite
```bash
python main.py
```
This reproduces all CSVs and JSON route outputs in `results/`:
- Tiny ground-truth verification (`n = 7, 8, 9`)
- `MediDrone_Istanbul_100` (`n = 100`, `Q = 100`, `P = 150`, `seed = 562`, 10 seeds, 2.5s budget)
- Task 6 log–log complexity scaling sweep (`n ∈ {15, 30, 50, 80, 100, 150, 200}`)
- Task 7 parameter sensitivity study (`n = 60`)

### 3. Run Individual Module Self-Tests
```bash
cd src
python cvrp_core.py
python exact_solver.py
python clarke_wright.py
python ga_solver.py
python ts_solver.py
```
