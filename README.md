# FragSched

**Error-Aware Multi-Fidelity Scheduling of Fragment-Based Electronic-Structure Workflows on Preemptible Cloud Resources**

Jayant Joshi · Arushi Gupta · Nisha Chaurasia  
Dr B R Ambedkar National Institute of Technology Jalandhar, India

---

## Overview

FragSched is a three-phase scheduler that assigns quantum-chemistry fidelity levels (HF or MP2) to molecular fragments under a compute budget, minimising total HF approximation error.

```
Phase 1  →  Phase 1b  →  Phase 2  →  Phase 3
HF Probes   Oracle MP2   Greedy Plan  MP2 Upgrades
            (trains δ̂ predictor)
```

**Key results** (5 molecules, B = 30 s upgrade budget):

| Policy | Residual error (Eₕ) |
|---|---|
| **FragSched** | **0.000** |
| LPT | 1.371 |
| HEFT | 1.598 |
| WorkStealing | 1.453 |

FragSched achieves the same accuracy as a cost-only ML baseline at **2.6–5.4× lower upgrade cost**.

---

## Repository structure

```
fragsched/
├── scheduler/
│   ├── policy.py          # FragSched greedy fidelity planner
│   └── predictor.py       # Online ridge-regression cost/error predictor
├── baselines/
│   └── policies.py        # LPT, HEFT, WorkStealing, MLCostOnly
├── chemistry/
│   ├── fragmenters.py     # BRICS and MFCC fragmentation via RDKit
│   └── tasks.py           # PySCF HF and MP2 task execution
├── experiments/
│   └── driver.py          # Main experiment runner (Ray, AWS or local)
├── simulator/
│   └── des.py             # Discrete-event simulation (calibrated from traces)
├── notebooks/
│   └── fragSched.ipynb   # Kaggle: CPU timing + GPU + DES
├── data/
│   ├── molecules_20.smi               # 20 molecules used in AWS experiments
│   ├── molecules_100.smi              # Full 100-molecule ChEMBL dataset
│   ├── run1_cpu_characterisation.json # 30-fragment real PySCF timing (Kaggle)
│   ├── run2_gpu_speedup.json          # GPU vs CPU comparison (T4, 24 fragments)
│   └── run3_des_simulation.json       # DES results, 3000 molecules, 10 seeds
├── cluster.yaml           # Ray cluster config for AWS spot instances
├── requirements.txt       # Python dependencies
└── LICENSE                # Apache 2.0
```

---

## Quickstart — reproduce the 5-molecule experiment (CPU, ~10 min)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all five policies on 5 molecules at 4 budget levels
python experiments/driver.py \
    --molecules data/molecules_20.smi \
    --n_molecules 5 \
    --budgets 30 60 120 240 \
    --fragmenters brics mfcc \
    --seed 42

# Output: traces/summary_<timestamp>.json
```

---

## AWS cluster experiments (20 molecules)

Requires an AWS account and a key pair. Edit `cluster.yaml` and replace `YOUR_AWS_KEY_PAIR_NAME` with your actual key name.

```bash
# Start cluster (m7i-flex.large spot, ap-south-1)
ray up cluster.yaml

# Submit experiment (20 molecules, 300 s budget)
ray submit cluster.yaml experiments/driver.py \
    --molecules data/molecules_20.smi \
    --budgets 300 \
    --seed 42

# Stop cluster (always do this to avoid charges)
ray down cluster.yaml
```

---

## Kaggle notebooks (CPU timing + GPU comparison + DES)

Upload `notebooks/fragsched_kaggle_fixed.ipynb` to [Kaggle](https://www.kaggle.com) and run all cells in order:

- **Run 1** (~1–2 hrs): Real PySCF HF + MP2 timing on 30 BRICS fragments
- **Run 2** (~30 min, GPU runtime required): GPU4PySCF vs CPU speedup
- **Run 3** (~2 min): Discrete-event simulation at 3000-molecule scale

Results are saved to `/kaggle/working/fragsched_results/` and can be downloaded from the Kaggle Output panel.

---

## Dataset

`data/molecules_20.smi` and `data/molecules_100.smi` contain canonical SMILES for approved drug-like molecules drawn from [ChEMBL](https://www.ebi.ac.uk/chembl/), spanning three size tiers:

| Tier | Heavy atoms | Count (100-mol set) |
|---|---|---|
| Small | 8–14 | 34 |
| Medium | 15–22 | 33 |
| Large | 23–32 | 33 |

The JSON files in `data/` contain the raw experimental outputs (timing traces, GPU speedup measurements, DES results) that back the paper's tables.

<!-- ---

## Citation

```bibtex
@article{joshi2026fragsched,
  title   = {Error-Aware Multi-Fidelity Scheduling of Fragment-Based
             Electronic-Structure Workflows on Preemptible Cloud Resources},
  author  = {Joshi, Jayant and Gupta, Arushi and Chaurasia, Nisha},
  journal = {Future Generation Computer Systems},
  year    = {2026},
  note    = {Under review}
}
``` -->

---

## License

Apache 2.0 — see [LICENSE](LICENSE).