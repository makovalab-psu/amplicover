#!/usr/bin/env python3
"""
plot_cluster_evaluation.py

5x1 vertical panels:
  1. Silhouette vs K
  2. Mean coverage (cluster-level, all 4 seeds, strip plot)
  3. Pass rate (cluster-level, all 4 seeds, strip plot)
  4. Cluster size + noise (stacked bar)
  5. Per-query coverage (mindist seed only, box + jitter per cluster within each K)

Input:
  - candidates.tsv
  - epsilon_sweep.tsv
  - coverage_summary.tsv
  - <candidate_dir>/cluster_<N>/mindist/coverage.tsv  (for panel 5)

Usage:
  python3 plot_cluster_evaluation.py \\
    --sweep_dir <outdir of cluster_mapping_sweep.py> \\
    --out <output.png>
"""

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


SEED_MARKERS = {
    'mindist':  'o',
    'mindist2': 's',
    'mindist3': '^',
    'meanlen':  'D',
    'maxlen':   'v',
}
SEED_ORDER = ['mindist', 'mindist2', 'mindist3', 'meanlen', 'maxlen']


# ============================================================
# I/O
# ============================================================
def load_tsv(path):
    rows = []
    with open(path) as f:
        header = f.readline().rstrip('\n').split('\t')
        for line in f:
            p = line.rstrip('\n').split('\t')
            rows.append(dict(zip(header, p)))
    return rows


def load_candidates(path):
    rows = load_tsv(path)
    out = []
    for r in rows:
        out.append({
            'dir_name': r['dir_name'],
            'epsilon': float(r['epsilon']),
            'K': int(r['n_clusters']),
            'silhouette': float(r['silhouette']),
            'n_noise': int(r['n_noise']),
        })
    return out


def load_sweep(path):
    rows = load_tsv(path)
    by_eps = {}
    for r in rows:
        eps = float(r['epsilon'])
        n_noise = int(r['n_noise'])
        sizes_str = r['cluster_sizes']
        sizes = [int(x) for x in sizes_str.split(',')] if sizes_str else []
        by_eps[eps] = {'n_noise': n_noise, 'sizes': sizes}
    return by_eps


def load_coverage_summary(path):
    rows = load_tsv(path)
    out = []
    for r in rows:
        if r['level'] not in ('cluster', 'global'):
            continue
        is_global = (r['level'] == 'global')
        out.append({
            'level': r['level'],
            'epsilon': float(r['epsilon']) if not is_global else None,
            'K': int(r['K']) if not is_global else None,
            'silhouette': float(r['silhouette']) if not is_global else None,
            'cluster': int(r['cluster']) if not is_global else None,
            'cluster_size': int(r['cluster_size']),
            'seed_type': r['seed_type'],
            'mean_coverage': float(r['mean_coverage']),
            'pass_rate': float(r['pass_rate']),
        })
    return out


def load_global_per_query_coverage(sweep_dir):
    """Load global mindist coverage.tsv -> list of per-query cov."""
    cov_tsv = os.path.join(sweep_dir, "global", "mindist", "global_mindist_coverage.tsv")
    if not os.path.exists(cov_tsv):
        return []
    covs = []
    with open(cov_tsv) as f:
        f.readline()
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) < 2:
                continue
            covs.append(float(p[1]))
    return covs


def load_per_query_coverage(sweep_dir, candidates):
    """For each candidate's cluster, load mindist coverage.tsv -> per-query cov list.
    Return: {(K, cluster): [cov, cov, ...]}
    """
    out = {}
    for c in candidates:
        dname = c['dir_name']
        cand_path = os.path.join(sweep_dir, dname)
        if not os.path.isdir(cand_path):
            continue
        for cluster_dir in sorted(os.listdir(cand_path)):
            if not cluster_dir.startswith("cluster_"):
                continue
            full_path = os.path.join(cand_path, cluster_dir)
            if not os.path.isdir(full_path):
                continue
            try:
                cl_id = int(cluster_dir.split("_")[1])
            except (IndexError, ValueError):
                continue
            cov_tsv = os.path.join(cand_path, cluster_dir, "mindist",
                                    f"cluster_{cl_id}_mindist_coverage.tsv")
            if not os.path.exists(cov_tsv):
                continue
            covs = []
            with open(cov_tsv) as f:
                f.readline()  # header
                for line in f:
                    p = line.rstrip('\n').split('\t')
                    if len(p) < 2:
                        continue
                    covs.append(float(p[1]))
            out[(c['K'], cl_id)] = covs
    return out


# ============================================================
# Plot
# ============================================================
def plot_5panel(candidates, sweep, cov_rows, per_query_cov,
                global_cov_rows, global_query_cov,
                global_n_arms,
                out_path, cov_threshold=0.5, pass_threshold=0.7):
    Ks = sorted({c['K'] for c in candidates})
    # x-axis: global at -1, K at 0,1,2,...
    K_to_x = {K: i for i, K in enumerate(Ks)}
    GLOBAL_X = -1
    x_pos = list(range(len(Ks)))
    all_x_pos = [GLOBAL_X] + x_pos
    all_x_labels = ["global"] + [f"K={K}" for K in Ks]

    K_to_cand = {}
    for c in candidates:
        if c['K'] not in K_to_cand or c['silhouette'] > K_to_cand[c['K']]['silhouette']:
            K_to_cand[c['K']] = c

    cand_keys = {(c['epsilon'], c['K']) for c in candidates}
    cluster_cov_rows = [r for r in cov_rows
                        if r['level'] == 'cluster' and (r['epsilon'], r['K']) in cand_keys]

    fig, axes = plt.subplots(5, 1, figsize=(8, 11), sharex=True,
                              gridspec_kw={'height_ratios': [0.8, 0.8, 0.8, 0.8, 1.6]})

    # Build (K, cluster_id) -> color_index mapping (consistent with panels 4, 5)
    K_cluster_color = {}
    for K in Ks:
        cluster_ids = sorted({cl for (kk, cl) in per_query_cov.keys() if kk == K})
        for ci, cl_id in enumerate(cluster_ids):
            K_cluster_color[(K, cl_id)] = plt.cm.tab10(ci % 10)
    GLOBAL_COLOR = 'gray'
    rng = np.random.default_rng(42)

    # --- Panel 1: Silhouette ---
    ax = axes[0]
    sil_y = [K_to_cand[K]['silhouette'] for K in Ks]
    ax.plot(x_pos, sil_y, ':', color='gray', linewidth=1)
    ax.scatter(x_pos, sil_y, c='black', s=40, zorder=3)
    for i, K in enumerate(Ks):
        ax.annotate(f"{K_to_cand[K]['silhouette']:.3f}",
                    (i, sil_y[i]), textcoords="offset points",
                    xytext=(8, 0), fontsize=8, va='center')
    # global: NA (no point)
    ax.text(GLOBAL_X, 0.5, "NA", ha='center', va='center', fontsize=9, color='gray')
    ax.set_ylabel("Silhouette", fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(True, axis='y', alpha=0.3)

    # --- Panel 2: Mean coverage ---
    ax = axes[1]
    for stype in SEED_ORDER:
        xs = []
        ys = []
        cs = []
        # cluster-level
        for K in Ks:
            cand_eps = K_to_cand[K]['epsilon']
            for r in cluster_cov_rows:
                if r['K'] != K or r['epsilon'] != cand_eps:
                    continue
                if r['seed_type'] != stype:
                    continue
                jit = rng.uniform(-0.15, 0.15)
                xs.append(K_to_x[K] + jit)
                ys.append(r['mean_coverage'])
                cs.append(K_cluster_color.get((K, r['cluster']), 'gray'))
        # global
        for r in global_cov_rows:
            if r['seed_type'] != stype:
                continue
            jit = rng.uniform(-0.15, 0.15)
            xs.append(GLOBAL_X + jit)
            ys.append(r['mean_coverage'])
            cs.append(GLOBAL_COLOR)
        ax.scatter(xs, ys, c=cs, s=30, alpha=0.7,
                   marker=SEED_MARKERS[stype], label=stype,
                   edgecolors='none')
    ax.axhline(cov_threshold, color='red', linestyle='--', alpha=0.4, linewidth=1)
    ax.set_ylabel("Cluster mean cov", fontsize=9)
    ax.set_ylim(0, 1.05)
    handles = [plt.scatter([], [], marker=SEED_MARKERS[s], c='black', s=30, label=s)
               for s in SEED_ORDER]
    ax.legend(handles=handles, fontsize=7, loc='lower right', ncol=5, frameon=False)
    ax.grid(True, axis='y', alpha=0.3)

    # --- Panel 3: Pass rate ---
    ax = axes[2]
    for stype in SEED_ORDER:
        xs = []
        ys = []
        cs = []
        for K in Ks:
            cand_eps = K_to_cand[K]['epsilon']
            for r in cluster_cov_rows:
                if r['K'] != K or r['epsilon'] != cand_eps:
                    continue
                if r['seed_type'] != stype:
                    continue
                jit = rng.uniform(-0.15, 0.15)
                xs.append(K_to_x[K] + jit)
                ys.append(r['pass_rate'])
                cs.append(K_cluster_color.get((K, r['cluster']), 'gray'))
        for r in global_cov_rows:
            if r['seed_type'] != stype:
                continue
            jit = rng.uniform(-0.15, 0.15)
            xs.append(GLOBAL_X + jit)
            ys.append(r['pass_rate'])
            cs.append(GLOBAL_COLOR)
        ax.scatter(xs, ys, c=cs, s=30, alpha=0.7,
                   marker=SEED_MARKERS[stype],
                   edgecolors='none')
    ax.axhline(pass_threshold, color='red', linestyle='--', alpha=0.4, linewidth=1)
    ax.set_ylabel("Pass rate", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis='y', alpha=0.3)

    # --- Panel 4: Cluster size + noise ---
    ax = axes[3]
    # global: single bar (all arms, gray)
    if global_n_arms > 0:
        ax.bar(GLOBAL_X, global_n_arms, width=0.6,
               color=GLOBAL_COLOR, edgecolor='white', linewidth=0.5)
        ax.text(GLOBAL_X, global_n_arms / 2, f"n={global_n_arms}",
                ha='center', va='center', fontsize=6, color='white')
    # cluster K
    for K in Ks:
        cand_eps = K_to_cand[K]['epsilon']
        sweep_info = sweep[cand_eps]
        n_noise = sweep_info['n_noise']
        cluster_ids = sorted({cl for (kk, cl) in per_query_cov.keys() if kk == K})
        x = K_to_x[K]
        bottom = 0
        for ci, cl_id in enumerate(cluster_ids):
            sz = len(per_query_cov[(K, cl_id)])
            color = plt.cm.tab10(ci % 10)
            ax.bar(x, sz, bottom=bottom, width=0.6,
                   color=color, edgecolor='white', linewidth=0.5)
            if sz >= 8:
                ax.text(x, bottom + sz / 2, str(sz),
                        ha='center', va='center', fontsize=6, color='white')
            bottom += sz
        if n_noise > 0:
            ax.bar(x, n_noise, bottom=bottom, width=0.6,
                   color='lightgray', edgecolor='white', linewidth=0.5)
            ax.text(x, bottom + n_noise / 2, f"n={n_noise}",
                    ha='center', va='center', fontsize=6, color='black')
    ax.set_ylabel("Arms\n(cluster + noise)", fontsize=9)
    ax.grid(True, axis='y', alpha=0.3)

    # --- Panel 5: Per-query coverage (mindist seed) ---
    ax = axes[4]
    # global box + jitter
    if global_query_cov:
        x_center = GLOBAL_X
        ax.boxplot(
            [global_query_cov], positions=[x_center], widths=0.4,
            patch_artist=False, showfliers=False,
            medianprops={'color': GLOBAL_COLOR, 'linewidth': 1.5},
            whiskerprops={'color': GLOBAL_COLOR, 'linewidth': 0.8},
            capprops={'color': GLOBAL_COLOR, 'linewidth': 0.8},
            boxprops={'color': GLOBAL_COLOR, 'linewidth': 0.8},
        )
        jit_x = x_center + rng.uniform(-0.15, 0.15, size=len(global_query_cov))
        ax.scatter(jit_x, global_query_cov, c=[GLOBAL_COLOR], s=10, alpha=0.6,
                   edgecolors='none', zorder=2)
    # cluster
    for K in Ks:
        cluster_ids = sorted({cl for (kk, cl) in per_query_cov.keys() if kk == K})
        n_cl = len(cluster_ids)
        if n_cl == 0:
            continue
        offsets = np.linspace(-0.35, 0.35, n_cl) if n_cl > 1 else [0]
        for ci, cl_id in enumerate(cluster_ids):
            covs = per_query_cov[(K, cl_id)]
            if not covs:
                continue
            x_center = K_to_x[K] + offsets[ci]
            color = plt.cm.tab10(ci % 10)
            ax.boxplot(
                [covs], positions=[x_center], widths=0.06,
                patch_artist=False, showfliers=False,
                medianprops={'color': color, 'linewidth': 1.5},
                whiskerprops={'color': color, 'linewidth': 0.8},
                capprops={'color': color, 'linewidth': 0.8},
                boxprops={'color': color, 'linewidth': 0.8},
            )
            jit_x = x_center + rng.uniform(-0.03, 0.03, size=len(covs))
            ax.scatter(jit_x, covs, c=[color], s=10, alpha=0.6,
                       edgecolors='none', zorder=2)
    ax.axhline(cov_threshold, color='red', linestyle='--', alpha=0.4, linewidth=1)
    ax.set_ylabel("Per-query coverage\n(mindist seed)", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis='y', alpha=0.3)

    # x-axis labels
    axes[-1].set_xticks(all_x_pos)
    axes[-1].set_xticklabels(all_x_labels)
    axes[-1].set_xlabel("Number of clusters", fontsize=11)

    fig.suptitle("Cluster evaluation: K vs metrics", fontsize=12, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[INFO] saved: {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sweep_dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--coverage_threshold', type=float, default=0.5)
    parser.add_argument('--pass_rate_threshold', type=float, default=0.7)
    args = parser.parse_args()

    cands_path = os.path.join(args.sweep_dir, "candidates.tsv")
    sweep_path = os.path.join(args.sweep_dir, "epsilon_sweep.tsv")
    cov_path = os.path.join(args.sweep_dir, "coverage_summary.tsv")
    for p in [cands_path, sweep_path, cov_path]:
        if not os.path.exists(p):
            sys.exit(f"[FATAL] missing: {p}")

    candidates = load_candidates(cands_path)
    sweep = load_sweep(sweep_path)
    cov_rows = load_coverage_summary(cov_path)
    per_query_cov = load_per_query_coverage(args.sweep_dir, candidates)

    # Global data
    global_cov_rows = [r for r in cov_rows if r['level'] == 'global']
    global_query_cov = load_global_per_query_coverage(args.sweep_dir)
    global_n_arms = global_cov_rows[0]['cluster_size'] if global_cov_rows else 0

    print(f"[INFO] {len(candidates)} candidates")
    print(f"[INFO] {len([r for r in cov_rows if r['level']=='cluster'])} cluster coverage rows")
    print(f"[INFO] {len(global_cov_rows)} global coverage rows")
    print(f"[INFO] {len(per_query_cov)} (K, cluster) groups for panel 5")
    print(f"[INFO] {len(global_query_cov)} global per-query coverage points")
    total_q = sum(len(v) for v in per_query_cov.values())
    print(f"[INFO] {total_q} per-query coverage data points (cluster panels)")

    plot_5panel(candidates, sweep, cov_rows, per_query_cov,
                global_cov_rows, global_query_cov, global_n_arms,
                args.out,
                cov_threshold=args.coverage_threshold,
                pass_threshold=args.pass_rate_threshold)


if __name__ == '__main__':
    main()
