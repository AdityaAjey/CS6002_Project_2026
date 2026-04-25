"""
experiments_ip.py
-----------------
Six extension experiments using the EXACT IP solver (scipy/HiGHS).
This replaces the greedy solver from experiments.py.

Run all:
    python experiments_ip.py

Run one experiment:
    python experiments_ip.py --exp 5   (or 7,9,10)

Results saved to results_ip/ as CSV + PNG.
"""

from __future__ import annotations
import argparse
import csv
import os
import time
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from hrc_generator import generate_instance
from hrc_ip_solver  import solve_min_bp_ip
from hrc_core       import compute_blocking_pairs

RESULTS_DIR  = "results_ip"
os.makedirs(RESULTS_DIR, exist_ok=True)

N_INSTANCES  = 100    
SEED_BASE    = 42
TIME_LIMIT   = 600.0  # per-instance solver time limit in seconds


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def run_batch(params_list: list[dict], n_instances: int) -> list[dict]:
    all_results = []
    for params in params_list:
        bp_counts, times, sizes = [], [], []
        solvable = 0

        for i in range(n_instances):
            inst = generate_instance(**params, seed=SEED_BASE + i)
            matching, n_bp, elapsed = solve_min_bp_ip(inst, time_limit=TIME_LIMIT)
            bp_counts.append(n_bp if n_bp >= 0 else 0)
            times.append(elapsed)
            sizes.append(matching.size())
            if n_bp == 0:
                solvable += 1

        row = dict(params)
        row['mean_bp']      = statistics.mean(bp_counts)
        row['max_bp']       = max(bp_counts)
        row['mean_time']    = statistics.mean(times)
        row['mean_size']    = statistics.mean(sizes)
        row['pct_solvable'] = 100 * solvable / n_instances
        all_results.append(row)
        print(f"  {params} => mean_bp={row['mean_bp']:.3f}  max_bp={row['max_bp']}  "
              f"solvable={row['pct_solvable']:.1f}%  mean_time={row['mean_time']*1000:.1f}ms")
    return all_results


def save_csv(rows: list[dict], filename: str):
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(fig, filename: str):
    path = os.path.join(RESULTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Exp 5: Hospital capacity distribution
# ---------------------------------------------------------------------------

def experiment_5(n_instances: int, time_limit: float):
    print("\n=== Exp 5 (IP): Hospital capacity distribution ===")
    params_list = [
        dict(n_residents=60, n_couples=6, n_hospitals=10,
             pref_min=3, pref_max=6, cap_distribution=d,
             pref_correlation=0.0, couple_locality=0.0)
        for d in ['uniform', 'skewed', 'power']
    ]
    results = run_batch(params_list, n_instances)
    save_csv(results, 'exp5_capacity.csv')

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = [r['cap_distribution'] for r in results]
    colors = ['#5DCAA5', '#7F77DD', '#F0997B']

    axes[0].bar(labels, [r['mean_bp']      for r in results], color=colors)
    axes[0].set_title('Mean blocking pairs (IP exact)')
    axes[0].set_ylabel('Blocking pairs')

    axes[1].bar(labels, [r['pct_solvable'] for r in results], color=colors)
    axes[1].set_title('Solvable instances (%)')
    axes[1].set_ylabel('%')

    axes[2].bar(labels, [r['mean_time']*1000 for r in results], color=colors)
    axes[2].set_title('Mean IP solve time (ms)')
    axes[2].set_ylabel('ms')

    fig.suptitle('Exp 5: Effect of hospital capacity distribution (exact IP)', fontsize=12)
    save_plot(fig, 'exp5_capacity.png')



# ---------------------------------------------------------------------------
# Exp 7: Couple preference locality
# ---------------------------------------------------------------------------

def experiment_7(n_instances: int, time_limit: float):
    print("\n=== Exp 7 (IP): Couple preference locality ===")
    localities    = [0.0, 0.25, 0.5, 0.75, 1.0]
    couple_counts = [5,10,15,20]
    all_results   = []

    for nc in couple_counts:
        for loc in localities:
            params = dict(n_residents=100, n_couples=nc, n_hospitals=10,
                          pref_min=3, pref_max=5, cap_distribution='skewed',
                          pref_correlation=0.0, couple_locality=loc)
            bp_list, solvable = [], 0
            for i in range(n_instances):
                inst = generate_instance(**params, seed=SEED_BASE + i)
                _, n_bp, _ = solve_min_bp_ip(inst, time_limit=time_limit)
                bp_list.append(n_bp if n_bp >= 0 else 0)
                if n_bp == 0:
                    solvable += 1
            row = dict(params)
            row['mean_bp']      = statistics.mean(bp_list)
            row['pct_solvable'] = 100 * solvable / n_instances
            all_results.append(row)
            print(f"  nc={nc} loc={loc} => mean_bp={row['mean_bp']:.3f}  "
                  f"solvable={row['pct_solvable']:.1f}%")

    save_csv(all_results, 'exp7_locality.csv')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['#534AB7', '#1D9E75', '#D85A30', '#C44E52']
    for ci, nc in enumerate(couple_counts):
        sub = [r for r in all_results if r['n_couples'] == nc]
        xl  = [r['couple_locality'] for r in sub]
        axes[0].plot(xl, [r['mean_bp']      for r in sub], 'o-', color=colors[ci], label=f'{nc} couples')
        axes[1].plot(xl, [r['pct_solvable'] for r in sub], 'o-', color=colors[ci], label=f'{nc} couples')

    for ax, title, ylabel in zip(axes,
        ['Mean blocking pairs vs. locality', 'Solvability vs. locality'],
        ['Mean blocking pairs', 'Solvable (%)']):
        ax.set_xlabel('Couple locality'); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.legend()

    fig.suptitle('Exp 7: Couple preference locality (exact IP)', fontsize=12)
    save_plot(fig, 'exp7_locality.png')


# ---------------------------------------------------------------------------
# Exp 9: Phase transition
# ---------------------------------------------------------------------------

def experiment_9(n_instances: int, time_limit: float):
    print("\n=== Exp 9 (IP): Phase transition ===")
    couple_values = list(range(0, 31, 2))
    results = []

    for nc in couple_values:
        bp_list, solvable = [], 0
        for i in range(n_instances):
            
            params = dict(n_residents=60, n_couples=nc, n_hospitals=10,
                          pref_min=3, pref_max=6, cap_distribution='skewed',
                          pref_correlation=0.0, couple_locality=0.0)
            inst = generate_instance(**params, seed=SEED_BASE + i)
            _, n_bp, _ = solve_min_bp_ip(inst, time_limit=time_limit)
            bp_list.append(max(0, n_bp))
            if n_bp == 0:
                solvable += 1
        row = {
            'n_couples': nc,
            'couple_pct': round(2 * nc / 60 * 100),
            'mean_bp': statistics.mean(bp_list),
            'pct_solvable': 100 * solvable / n_instances,
        }
        results.append(row)
        print(f"  couples={nc} ({row['couple_pct']}%) => "
              f"solvable={row['pct_solvable']:.1f}%  mean_bp={row['mean_bp']:.3f}")

    save_csv(results, 'exp9_phase.csv')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = [r['couple_pct'] for r in results]

    axes[0].plot(x, [r['pct_solvable'] for r in results], 'o-', color='#1D9E75', linewidth=2)
    axes[0].axhline(50, color='gray', linestyle='--', linewidth=0.8, label='50% line')
    axes[0].set_xlabel('Couples (% of residents)'); axes[0].set_ylabel('Solvable (%)')
    axes[0].set_title('Phase transition: solvability'); axes[0].legend()

    axes[1].plot(x, [r['mean_bp'] for r in results], 's-', color='#534AB7', linewidth=2)
    axes[1].set_xlabel('Couples (% of residents)'); axes[1].set_ylabel('Mean blocking pairs')
    axes[1].set_title('Phase transition: mean BP')

    fig.suptitle('Exp 9: Solvability phase transition (exact IP)', fontsize=12)
    save_plot(fig, 'exp9_phase.png')


# ---------------------------------------------------------------------------
# Exp 10: Blocking pair location analysis
# ---------------------------------------------------------------------------

def experiment_10(n_instances: int, time_limit: float):
    print("\n=== Exp 10 (IP): Blocking pair location analysis ===")
    # NOTE: n_instances here means "collect this many UNSOLVABLE instances".
    # Solvable instances (k=0) are skipped because they have no BPs to analyse.
    # Total instances generated will be higher than n_instances.
    # params = dict(n_residents=60, n_couples=10, n_hospitals=10,
    #               pref_min=3, pref_max=6, cap_distribution='skewed',
    #               pref_correlation=0.0, couple_locality=0.0)
    params = dict(n_residents=50, n_couples=8, n_hospitals=8,
                  pref_min=3, pref_max=6, cap_distribution='skewed',
                  pref_correlation=0.0, couple_locality=0.0)
    type_counts  = defaultdict(int)
    rank_counts  = defaultdict(int)
    total_bp     = 0
    n_collected  = 0   # counts unsolvable instances analysed
    i = 0              # counts total instances generated

    while n_collected < n_instances:
        inst = generate_instance(**params, seed=SEED_BASE + i)
        i += 1
        matching, n_bp, _ = solve_min_bp_ip(inst, time_limit=time_limit)
        if n_bp <= 0:
            continue   # skip solvable — nothing to analyse

        bps = compute_blocking_pairs(inst, matching)
        for bp in bps:
            bp_type = bp[0]
            type_counts[bp_type] += 1
            total_bp += 1
            if bp_type == 'T1':
                _, rid, hid = bp
                s = next(s for s in inst.singles if s.rid == rid)
                if hid in s.pref_list:
                    rank_counts[s.pref_list.index(hid) + 1] += 1
            else:
                _, cid, pos = bp
                rank_counts[pos + 1] += 1

        n_collected += 1

    print(f"  Generated {i} total instances to collect {n_collected} unsolvable ones")
    single_bps = type_counts.get('T1', 0)
    couple_bps = sum(v for k, v in type_counts.items() if k != 'T1')

    print(f"  Total BPs: {total_bp}  Singles(T1): {single_bps}  Couples: {couple_bps}")
    print(f"  Type breakdown: {dict(type_counts)}")
    print(f"  Rank distribution: {dict(sorted(rank_counts.items()))}")

    save_csv([{'type': k, 'count': v} for k, v in type_counts.items()],
             'exp10_bp_types.csv')
    save_csv([{'rank': k, 'count': v} for k, v in sorted(rank_counts.items())],
             'exp10_bp_ranks.csv')

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].pie([single_bps or 0.01, couple_bps or 0.01],
                labels=['Singles (T1)', 'Couples (T2/T3)'],
                colors=['#5DCAA5', '#7F77DD'], autopct='%1.1f%%')
    axes[0].set_title('BP agent type')

    if rank_counts:
        rk = sorted(rank_counts.keys())
        axes[1].bar(rk, [rank_counts[r] for r in rk], color='#534AB7')
    axes[1].set_xlabel('Rank in pref list'); axes[1].set_ylabel('Count')
    axes[1].set_title('Rank of blocking hospital')

    types  = list(type_counts.keys())
    counts = [type_counts[t] for t in types]
    col6   = ['#5DCAA5','#7F77DD','#F0997B','#FAC775','#E24B4A','#85B7EB']
    axes[2].bar(types, counts, color=col6[:len(types)])
    axes[2].set_xlabel('BP type'); axes[2].set_ylabel('Count')
    axes[2].set_title('BP type distribution (T1..T3d)')

    fig.suptitle('Exp 10: Blocking pair structure (exact IP)', fontsize=12)
    save_plot(fig, 'exp10_bp_analysis.png')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HRC IP extension experiments')
    parser.add_argument('--exp', type=int, default=0,
                        help='Experiment to run (5-10). 0=all.')
    parser.add_argument('--n', type=int, default=N_INSTANCES,
                        help=f'Instances per config (default {N_INSTANCES})')
    parser.add_argument('--tl', type=float, default=TIME_LIMIT,
                        help=f'Solver time limit per instance in seconds (default {TIME_LIMIT})')
    args = parser.parse_args()

    n  = args.n    # passed explicitly to every experiment — no global mutation
    tl = args.tl

    exp_map = {
        5:  lambda: experiment_5(n, tl),
        7:  lambda: experiment_7(n, tl),
        9:  lambda: experiment_9(n, tl),
        10: lambda: experiment_10(n, tl),
    }

    if args.exp == 0:
        for fn in exp_map.values():
            fn()
    elif args.exp in exp_map:
        exp_map[args.exp]()
    else:
        print(f"Unknown experiment {args.exp}. Choose 5-10.")
