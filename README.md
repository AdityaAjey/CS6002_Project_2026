# HRC Extension Experiments

Extensions to: *"Almost-stable" matchings in the Hospitals/Residents problem with Couples*  
Manlove, McBride & Trimble, Constraints (2017) 22:50–72
There are total 4 experiments here. They are numbered 5,7,9 and 10. The experiments 1 to 4 are already done in the paper and the 6th and 8th took too much time.
---

## Setup

```bash
pip install matplotlib
python experiments_ip.py          # run all 4 experiments
python experiments_ip.py --exp 5  # run 5th experiment
python experiments.py --n 500  # use 500 instances per config (default: 100)
```

Results (CSV + PNG) are saved to `results_ip/`.

---

## File structure

```
hrc_core.py        — HRC data model + blocking-pair detection
hrc_generator.py   — Random instance generator with new parametric controls
hrc_ip_solver.py   — Uses scipy.milp to solve our linear program
experiments_ip.py     — All 4 experiments + plots
results_ip/           — Output directory (created on first run)
```

