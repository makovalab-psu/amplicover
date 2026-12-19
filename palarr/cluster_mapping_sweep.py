#!/usr/bin/env python3
"""
cluster_mapping_sweep.py

Epsilon sweep + per-cluster seed-based mapping + coverage assessment.

Pipeline:
  1. Load distance matrix + arms.fasta
  2. HDBSCAN epsilon sweep -> select candidates (top-3 silhouette + top-3 fewest clusters)
  3. For each candidate epsilon:
     - Re-run HDBSCAN -> cluster labels
     - For each cluster (size >= 2), pick up to 4 seeds:
       * mindist  (mash medoid: avg dist minimum)
       * mindist2 (avg dist 2nd)
       * mindist3 (avg dist 3rd)
       * meanlen  (closest to mean arm length)
     - For each seed: minimap2 map -> primary BAM -> aligned FASTA + coverage
  4. Global alignment: 4 seeds across all arms (noise excluded)
  5. Output coverage_summary.tsv

Verbose logging at every step for debugging.

Usage:
  python3 cluster_mapping_sweep.py \\
    --distance_matrix <path> \\
    --arms_fasta <path> \\
    --outdir <path> \\
    [--eps_min 0.0 --eps_max 0.5 --eps_step 0.02] \\
    [--min_cluster_size 5] \\
    [--coverage_threshold 0.5] \\
    [--pass_rate 0.7] \\
    [--threads 1] \\
    [--cleanup]
"""

import argparse
import os
import sys
import re
import shutil
import subprocess
from collections import defaultdict

import numpy as np
import hdbscan
import pysam
from sklearn.metrics import silhouette_score


# ============================================================
# BED helper
# ============================================================
def write_arms_bed(arms, out_bed, label):
    """Parse arm names like 'pal94.arm2::haplotype2-0000231:42127382-42357831'
    -> BED row: chrom<TAB>start<TAB>end<TAB>arm_name<TAB>label."""
    with open(out_bed, 'w') as f:
        for a in arms:
            parts = a.split("::")
            arm_name = parts[0]
            coord = parts[1]
            colon = coord.rfind(":")
            chrom = coord[:colon]
            rng = coord[colon+1:]
            dash = rng.find("-")
            start = rng[:dash]
            end = rng[dash+1:]
            f.write(f"{chrom}\t{start}\t{end}\t{arm_name}\t{label}\n")


# ============================================================
# Logging
# ============================================================
class Logger:
    def __init__(self, path):
        self.f = open(path, 'w')
    def __call__(self, msg):
        print(msg, flush=True)
        self.f.write(msg + '\n')
        self.f.flush()
    def close(self):
        self.f.close()


# ============================================================
# I/O
# ============================================================
def load_distance_matrix(path, log):
    log(f"[LOAD] distance matrix: {path}")
    arms = []
    rows = []
    with open(path) as f:
        header = f.readline().rstrip('\n').split('\t')[1:]
        for line in f:
            p = line.rstrip('\n').split('\t')
            arms.append(p[0])
            rows.append([float(x) for x in p[1:]])
    dist = np.array(rows, dtype=np.float64)
    if arms != header:
        sys.exit(f"[FATAL] distance matrix header-row arm mismatch")
    log(f"[LOAD] {len(arms)} arms, dist shape {dist.shape}")
    log(f"[LOAD] dist stats: min={dist.min():.4f} max={dist.max():.4f} "
        f"mean={dist.mean():.4f} median={np.median(dist):.4f}")
    return arms, dist


def load_fasta(path, log):
    log(f"[LOAD] arms fasta: {path}")
    seqs = {}
    cur = None
    buf = []
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('>'):
                if cur is not None:
                    seqs[cur] = ''.join(buf)
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur is not None:
            seqs[cur] = ''.join(buf)
    lens = [len(s) for s in seqs.values()]
    log(f"[LOAD] {len(seqs)} sequences, length min={min(lens)} max={max(lens)} "
        f"mean={np.mean(lens):.0f} median={int(np.median(lens))}")
    return seqs


def write_fasta(path, recs):
    with open(path, 'w') as f:
        for name, seq in recs:
            f.write(f">{name}\n{seq}\n")


# ============================================================
# Helper
# ============================================================
def run_cmd(cmd, log, prefix=""):
    log(f"[CMD] {prefix}{cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        sys.exit(f"[FATAL] command failed (exit {result.returncode}): {cmd}")


# ============================================================
# Epsilon sweep
# ============================================================
def run_hdbscan(dist, min_cluster_size, epsilon):
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        cluster_selection_epsilon=epsilon,
        metric='precomputed',
    )
    labels = clusterer.fit_predict(dist)
    return labels


def compute_silhouette(dist, labels):
    mask = labels != -1
    if mask.sum() < 2:
        return float('nan')
    uniq = set(labels[mask])
    if len(uniq) < 2:
        return float('nan')
    return silhouette_score(dist[mask][:, mask], labels[mask], metric='precomputed')


def epsilon_sweep(dist, eps_values, min_cluster_size, log):
    log(f"\n[SWEEP] running HDBSCAN at {len(eps_values)} epsilon values")
    log(f"[SWEEP] {'eps':>6} {'K':>4} {'noise':>6} {'silhouette':>11} "
        f"{'cluster_sizes':>30}")
    results = []
    for eps in eps_values:
        labels = run_hdbscan(dist, min_cluster_size, eps)
        n_clusters = len(set(labels) - {-1})
        n_noise = int(np.sum(labels == -1))
        sil = compute_silhouette(dist, labels)
        # cluster size distribution
        sizes = sorted([int(np.sum(labels == c)) for c in set(labels) if c != -1],
                       reverse=True)
        sizes_str = ','.join(map(str, sizes))[:28] if sizes else '-'
        sil_str = f"{sil:.4f}" if not np.isnan(sil) else "NA"
        log(f"[SWEEP] {eps:>6.3f} {n_clusters:>4} {n_noise:>6} {sil_str:>11} "
            f"{sizes_str:>30}")
        results.append({
            'epsilon': eps,
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'silhouette': sil,
            'cluster_sizes': sizes,
            'labels': labels,
        })
    return results


def pick_candidates(sweep_results, log):
    log(f"\n[PICK] selecting candidates")
    valid = [r for r in sweep_results
             if r['n_clusters'] >= 2 and not np.isnan(r['silhouette'])]
    log(f"[PICK] {len(valid)}/{len(sweep_results)} valid (n_clusters>=2, silhouette not NaN)")
    if not valid:
        print("[NO_PARARRAY] no valid sweep results (0 clusters); no palindrome array clusters", file=sys.stderr); sys.exit(42)

    # Top silhouette: dedup by K (keep first occurrence in each K group)
    by_sil = sorted(valid, key=lambda r: -r['silhouette'])
    top_sil = []
    seen_K = set()
    for r in by_sil:
        if r['n_clusters'] in seen_K:
            continue
        top_sil.append(r)
        seen_K.add(r['n_clusters'])
        if len(top_sil) >= 3:
            break

    log(f"[PICK] top 3 silhouette (unique K):")
    for r in top_sil:
        log(f"  eps={r['epsilon']:.3f}  K={r['n_clusters']}  sil={r['silhouette']:.4f}")

    # Fewest clusters (top 3 unique K)
    by_K = sorted(valid, key=lambda r: r['n_clusters'])
    top_K = []
    seen_K2 = set()
    for r in by_K:
        if r['n_clusters'] in seen_K2:
            continue
        top_K.append(r)
        seen_K2.add(r['n_clusters'])
        if len(top_K) >= 3:
            break

    log(f"[PICK] top 3 fewest cluster (unique K):")
    for r in top_K:
        log(f"  eps={r['epsilon']:.3f}  K={r['n_clusters']}  sil={r['silhouette']:.4f}")

    # Merge dedup by (n_clusters, epsilon)
    all_cands = top_sil + top_K
    seen = set()
    unique = []
    for r in all_cands:
        key = (r['n_clusters'], r['epsilon'])
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)

    log(f"[PICK] final {len(unique)} unique candidates after dedup:")
    for r in unique:
        log(f"  eps={r['epsilon']:.3f}  K={r['n_clusters']}  "
            f"sil={r['silhouette']:.4f}  noise={r['n_noise']}")
    return unique


def candidate_dir_name(r):
    eps_short = int(round(r['epsilon'] * 100))
    sil_short = int(round(r['silhouette'] * 100))
    return f"eps{eps_short:02d}_K{r['n_clusters']:02d}_sil{sil_short:02d}"


# ============================================================
# Seed selection
# ============================================================
def pick_seeds(cluster_arms, dist, arms_seqs, arm_to_idx, log, prefix="    "):
    n = len(cluster_arms)
    if n < 2:
        log(f"{prefix}[SEED] cluster too small (n={n}), no seeds")
        return {}

    # Sub-distance matrix
    idxs = [arm_to_idx[a] for a in cluster_arms]
    sub_dist = dist[np.ix_(idxs, idxs)]
    avg_dist = []
    for i in range(n):
        d = np.delete(sub_dist[i], i)
        avg_dist.append((cluster_arms[i], d.mean()))
    avg_dist.sort(key=lambda x: x[1])

    log(f"{prefix}[SEED] avg_dist ranking (top 5):")
    for i, (a, d) in enumerate(avg_dist[:5]):
        log(f"{prefix}  rank{i+1} {a} avg_dist={d:.4f}")

    seeds = {}
    seeds['mindist'] = avg_dist[0][0]
    if n >= 3:
        seeds['mindist2'] = avg_dist[1][0]
    if n >= 4:
        seeds['mindist3'] = avg_dist[2][0]

    # meanlen + maxlen
    lens = [(a, len(arms_seqs[a])) for a in cluster_arms]
    mean_len = np.mean([L for _, L in lens])
    meanlen_arm, meanlen_val = min(lens, key=lambda x: abs(x[1] - mean_len))
    seeds['meanlen'] = meanlen_arm
    log(f"{prefix}[SEED] mean_len={mean_len:.0f}  meanlen_arm={meanlen_arm} (len={meanlen_val})")

    maxlen_arm, maxlen_val = max(lens, key=lambda x: x[1])
    seeds['maxlen'] = maxlen_arm
    log(f"{prefix}[SEED] maxlen_arm={maxlen_arm} (len={maxlen_val})")

    log(f"{prefix}[SEED] selected seeds:")
    for stype, arm in seeds.items():
        log(f"{prefix}  {stype}: {arm}")

    # Detect duplicate seed assignments
    seen_arms = {}
    for stype, arm in seeds.items():
        if arm in seen_arms:
            log(f"{prefix}[SEED][WARN] {stype} same as {seen_arms[arm]}: arm={arm}")
        else:
            seen_arms[arm] = stype

    return seeds


# ============================================================
# Mapping + aligned fasta + coverage
# ============================================================
def map_and_extract(seed_arm, query_arms, arms_seqs, outdir,
                    mm2_opts, threads, log, prefix="      ",
                    name_prefix=""):
    os.makedirs(outdir, exist_ok=True)
    log(f"{prefix}[MAP] seed={seed_arm}  n_queries={len(query_arms)}  outdir={outdir}")

    seed_fa = os.path.join(outdir, f"{name_prefix}seed.fasta")
    seed_bed = os.path.join(outdir, f"{name_prefix}seed.bed")
    query_fa = os.path.join(outdir, f"{name_prefix}query.fasta")
    aln_bam = os.path.join(outdir, f"{name_prefix}aln.bam")
    primary_bam = os.path.join(outdir, f"{name_prefix}aln.primary.bam")
    aligned_fa = os.path.join(outdir, f"{name_prefix}aligned.fasta")
    cov_tsv = os.path.join(outdir, f"{name_prefix}coverage.tsv")

    write_fasta(seed_fa, [(seed_arm, arms_seqs[seed_arm])])
    write_arms_bed([seed_arm], seed_bed, "seed")
    run_cmd(f"samtools faidx {seed_fa}", log, prefix=prefix)

    write_fasta(query_fa, [(a, arms_seqs[a]) for a in query_arms])

    run_cmd(f"minimap2 {mm2_opts} -t {threads} {seed_fa} {query_fa} 2> {outdir}/{name_prefix}mm2.log "
            f"| samtools sort -@ {threads} -o {aln_bam} -",
            log, prefix=prefix)
    run_cmd(f"samtools index {aln_bam}", log, prefix=prefix)

    # Primary only (-F 0x900: exclude both secondary and supplementary alignments)
    run_cmd(f"samtools view -b -F 0x900 {aln_bam} > {primary_bam}", log, prefix=prefix)
    run_cmd(f"samtools index {primary_bam}", log, prefix=prefix)

    # BAM stats
    bam = pysam.AlignmentFile(primary_bam, "rb")
    seed_len = bam.get_reference_length(seed_arm)
    if seed_len <= 0:
        sys.exit(f"[FATAL] seed_len={seed_len} for {seed_arm}")
    log(f"{prefix}[MAP] seed_len={seed_len}")

    # Pass 1: collect best primary per query (matched M+=+X bases)
    qname_aln_count = defaultdict(int)
    best_aln = {}  # qname -> (matched, cigar_stats, AlignedSegment)
    for r in bam.fetch(seed_arm):
        if r.is_secondary or r.is_supplementary or r.is_unmapped:
            continue
        qname_aln_count[r.query_name] += 1
        # CIGAR ops: 0=M, 1=I, 2=D, 3=N, 4=S, 5=H, 7==, 8=X
        n_match = 0  # M/=/X
        n_ins = 0
        n_del = 0
        n_clip = 0
        n_x = 0
        for op, length in r.cigartuples:
            if op in (0, 7):
                n_match += length
            elif op == 8:
                n_match += length
                n_x += length
            elif op == 1:
                n_ins += length
            elif op == 2:
                n_del += length
            elif op in (4, 5):
                n_clip += length
        cigar_stats = {
            'matched': n_match,
            'mismatch_X': n_x,
            'insertion': n_ins,
            'deletion': n_del,
            'clip': n_clip,
        }
        if r.query_name not in best_aln or n_match > best_aln[r.query_name][0]:
            best_aln[r.query_name] = (n_match, cigar_stats, r)
    bam.close()

    # Log multi-primary
    multi = [q for q, c in qname_aln_count.items() if c > 1]
    if multi:
        log(f"{prefix}[MAP][WARN] {len(multi)} queries had multiple primary alignments")
        for q in multi[:5]:
            log(f"{prefix}  {q}: {qname_aln_count[q]} primary alignments")

    # Pass 2: write aligned FASTA + coverage
    per_arm_cov = {}
    per_arm_stats = {}
    with open(aligned_fa, 'w') as f:
        for qname, (matched, cs, r) in best_aln.items():
            seq = ['-'] * seed_len
            for qpos, rpos in r.get_aligned_pairs():
                if rpos is None:
                    continue
                if not (0 <= rpos < seed_len):
                    continue
                if qpos is None:
                    seq[rpos] = '-'
                else:
                    seq[rpos] = r.query_sequence[qpos].upper()
            f.write(f">{qname}\n{''.join(seq)}\n")
            cov_frac = matched / seed_len if seed_len > 0 else 0
            per_arm_cov[qname] = cov_frac
            per_arm_stats[qname] = cs

    # Arms with no primary alignment
    unmapped = [a for a in query_arms if a not in per_arm_cov]
    for a in unmapped:
        per_arm_cov[a] = 0.0
        per_arm_stats[a] = None
    log(f"{prefix}[MAP] aligned={len(best_aln)}  unmapped={len(unmapped)}/{len(query_arms)}")
    if unmapped:
        log(f"{prefix}[MAP] unmapped arms (first 5): {unmapped[:5]}")

    # Save per-arm coverage with detailed stats
    with open(cov_tsv, 'w') as f:
        f.write("arm\tcoverage\tmatched\tmismatch_X\tinsertion\tdeletion\tclip\n")
        for a in query_arms:
            cov = per_arm_cov[a]
            cs = per_arm_stats[a]
            if cs is None:
                f.write(f"{a}\t0.0000\t0\t0\t0\t0\t0\n")
            else:
                f.write(f"{a}\t{cov:.4f}\t{cs['matched']}\t{cs['mismatch_X']}\t"
                        f"{cs['insertion']}\t{cs['deletion']}\t{cs['clip']}\n")

    return per_arm_cov, per_arm_stats, seed_len


def coverage_stats(per_arm_cov, coverage_threshold, pass_rate_threshold):
    covs = list(per_arm_cov.values())
    if not covs:
        return 0.0, 0.0, False
    mean_cov = float(np.mean(covs))
    n_pass = sum(1 for c in covs if c >= coverage_threshold)
    pass_rate = n_pass / len(covs)
    passed = pass_rate >= pass_rate_threshold
    return mean_cov, pass_rate, passed


def log_per_arm_coverage(per_arm_cov, coverage_threshold, log, prefix="      "):
    pass_arms = [(a, c) for a, c in per_arm_cov.items() if c >= coverage_threshold]
    fail_arms = [(a, c) for a, c in per_arm_cov.items() if c < coverage_threshold]
    log(f"{prefix}[COV] pass={len(pass_arms)}  fail={len(fail_arms)}")
    if fail_arms:
        log(f"{prefix}[COV] failing arms (coverage < {coverage_threshold}):")
        for a, c in sorted(fail_arms, key=lambda x: x[1]):
            log(f"{prefix}  {a}: {c:.4f}")


# ============================================================
# Cleanup
# ============================================================
def cleanup_seed_dir(outdir, log, prefix="      "):
    removed = []
    for fn in ["query.fasta", "aln.bam", "aln.bam.bai"]:
        p = os.path.join(outdir, fn)
        if os.path.exists(p):
            os.remove(p)
            removed.append(fn)
    if removed:
        log(f"{prefix}[CLEANUP] removed: {removed}")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--distance_matrix', required=True)
    parser.add_argument('--arms_fasta', required=True)
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--eps_min', type=float, default=0.0)
    parser.add_argument('--eps_max', type=float, default=0.5)
    parser.add_argument('--eps_step', type=float, default=0.02)
    parser.add_argument('--min_cluster_size', type=int, default=2)
    parser.add_argument('--coverage_threshold', type=float, default=0.5)
    parser.add_argument('--pass_rate', type=float, default=0.7)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--mm2_opts', type=str,
                        default='-ax asm20 -k 15 -r 5000,100000 --secondary=no -L --cs --eqx')
    parser.add_argument('--cleanup', action='store_true',
                        help='remove intermediate query.fasta + aln.bam after each seed')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    log = Logger(os.path.join(args.outdir, "sweep.log"))

    log(f"[INFO] === cluster_mapping_sweep.py START ===")
    log(f"[INFO] outdir: {args.outdir}")
    log(f"[INFO] distance_matrix: {args.distance_matrix}")
    log(f"[INFO] arms_fasta: {args.arms_fasta}")
    log(f"[INFO] eps_min={args.eps_min} eps_max={args.eps_max} eps_step={args.eps_step}")
    log(f"[INFO] min_cluster_size={args.min_cluster_size}")
    log(f"[INFO] coverage_threshold={args.coverage_threshold}  pass_rate={args.pass_rate}")
    log(f"[INFO] threads={args.threads}  mm2_opts={args.mm2_opts}")
    log(f"[INFO] cleanup={args.cleanup}")

    # 1. Load
    arms, dist = load_distance_matrix(args.distance_matrix, log)
    arm_to_idx = {a: i for i, a in enumerate(arms)}
    arms_seqs = load_fasta(args.arms_fasta, log)
    missing = [a for a in arms if a not in arms_seqs]
    if missing:
        sys.exit(f"[FATAL] {len(missing)} arms in distance matrix missing from fasta: {missing[:5]}")

    # 2. Sweep
    eps_values = np.arange(args.eps_min, args.eps_max + 1e-9, args.eps_step)
    eps_values = [round(float(e), 3) for e in eps_values]
    sweep_results = epsilon_sweep(dist, eps_values, args.min_cluster_size, log)

    sweep_tsv = os.path.join(args.outdir, "epsilon_sweep.tsv")
    with open(sweep_tsv, 'w') as f:
        f.write("epsilon\tn_clusters\tn_noise\tsilhouette\tcluster_sizes\n")
        for r in sweep_results:
            sil_str = f"{r['silhouette']:.4f}" if not np.isnan(r['silhouette']) else "NA"
            sizes_str = ','.join(map(str, r['cluster_sizes']))
            f.write(f"{r['epsilon']:.3f}\t{r['n_clusters']}\t{r['n_noise']}\t"
                    f"{sil_str}\t{sizes_str}\n")
    log(f"[INFO] saved sweep: {sweep_tsv}")

    # 3. Pick candidates
    candidates = pick_candidates(sweep_results, log)
    cands_tsv = os.path.join(args.outdir, "candidates.tsv")
    with open(cands_tsv, 'w') as f:
        f.write("dir_name\tepsilon\tn_clusters\tsilhouette\tn_noise\n")
        for r in candidates:
            f.write(f"{candidate_dir_name(r)}\t{r['epsilon']:.3f}\t"
                    f"{r['n_clusters']}\t{r['silhouette']:.4f}\t{r['n_noise']}\n")
    log(f"[INFO] saved candidates: {cands_tsv}")

    summary_rows = []

    # 4. Global mapping
    log(f"\n[INFO] === GLOBAL mapping (all {len(arms)} arms) ===")
    global_dir = os.path.join(args.outdir, "global")
    os.makedirs(global_dir, exist_ok=True)
    global_bed = os.path.join(global_dir, "global_arms.bed")
    write_arms_bed(arms, global_bed, "global")
    log(f"[INFO] saved global BED: {global_bed}")
    global_seeds = pick_seeds(arms, dist, arms_seqs, arm_to_idx, log, prefix="  ")
    if not global_seeds:
        sys.exit("[FATAL] no seeds for global mapping")

    for stype, seed_arm in global_seeds.items():
        log(f"\n[GLOBAL] seed_type={stype}  seed={seed_arm}")
        seed_dir = os.path.join(global_dir, stype)
        per_cov, per_stats, seed_len = map_and_extract(
            seed_arm, arms, arms_seqs, seed_dir, args.mm2_opts, args.threads, log,
            prefix="    ", name_prefix=f"global_{stype}_")
        mean_cov, pass_rate, passed = coverage_stats(
            per_cov, args.coverage_threshold, args.pass_rate)
        log(f"    [RESULT] mean_coverage={mean_cov:.4f}  pass_rate={pass_rate:.4f}  "
            f"passed={passed}  n_arms={len(arms)}  seed_len={seed_len}")
        log_per_arm_coverage(per_cov, args.coverage_threshold, log, prefix="    ")
        summary_rows.append({
            'level': 'global',
            'epsilon': '',
            'K': '',
            'silhouette': '',
            'cluster': '',
            'cluster_size': len(arms),
            'seed_type': stype,
            'seed_arm': seed_arm,
            'seed_len': seed_len,
            'mean_coverage': mean_cov,
            'pass_rate': pass_rate,
            'passed': passed,
        })
        if args.cleanup:
            cleanup_seed_dir(seed_dir, log, prefix="    ")

    # 5. Per-candidate clustering + mapping
    for cand in candidates:
        dname = candidate_dir_name(cand)
        cand_dir = os.path.join(args.outdir, dname)
        os.makedirs(cand_dir, exist_ok=True)
        log(f"\n[INFO] === CANDIDATE {dname} ===")
        log(f"  eps={cand['epsilon']:.3f}  K={cand['n_clusters']}  "
            f"sil={cand['silhouette']:.4f}  noise={cand['n_noise']}")
        log(f"  cluster sizes: {cand['cluster_sizes']}")

        labels = cand['labels']
        lbl_tsv = os.path.join(cand_dir, "cluster_labels.tsv")
        with open(lbl_tsv, 'w') as f:
            f.write("arm\tcluster\n")
            for a, lab in zip(arms, labels):
                f.write(f"{a}\t{lab}\n")

        cluster_arms = defaultdict(list)
        for a, lab in zip(arms, labels):
            if lab >= 0:
                cluster_arms[lab].append(a)

        for cl, members in sorted(cluster_arms.items()):
            n = len(members)
            log(f"\n  [CLUSTER {cl}] n_arms={n}")
            log(f"  [CLUSTER {cl}] members (first 5): {members[:5]}")
            cluster_dir = os.path.join(cand_dir, f"cluster_{cl}")
            os.makedirs(cluster_dir, exist_ok=True)
            cluster_bed = os.path.join(cluster_dir, f"cluster_{cl}_arms.bed")
            write_arms_bed(members, cluster_bed, f"cluster_{cl}")

            seeds = pick_seeds(members, dist, arms_seqs, arm_to_idx, log, prefix="    ")
            if not seeds:
                log(f"  [CLUSTER {cl}] no seeds, skipping")
                continue

            for stype, seed_arm in seeds.items():
                log(f"\n    [CLUSTER {cl}] seed_type={stype}  seed={seed_arm}")
                seed_dir = os.path.join(cluster_dir, stype)
                per_cov, per_stats, seed_len = map_and_extract(
                    seed_arm, members, arms_seqs, seed_dir, args.mm2_opts, args.threads, log,
                    prefix="      ", name_prefix=f"cluster_{cl}_{stype}_")
                mean_cov, pass_rate, passed = coverage_stats(
                    per_cov, args.coverage_threshold, args.pass_rate)
                log(f"      [RESULT] mean_coverage={mean_cov:.4f}  pass_rate={pass_rate:.4f}  "
                    f"passed={passed}  seed_len={seed_len}")
                log_per_arm_coverage(per_cov, args.coverage_threshold, log, prefix="      ")
                summary_rows.append({
                    'level': 'cluster',
                    'epsilon': f"{cand['epsilon']:.3f}",
                    'K': cand['n_clusters'],
                    'silhouette': f"{cand['silhouette']:.4f}",
                    'cluster': cl,
                    'cluster_size': n,
                    'seed_type': stype,
                    'seed_arm': seed_arm,
                    'seed_len': seed_len,
                    'mean_coverage': mean_cov,
                    'pass_rate': pass_rate,
                    'passed': passed,
                })
                if args.cleanup:
                    cleanup_seed_dir(seed_dir, log, prefix="      ")

    # 6. Summary
    sum_tsv = os.path.join(args.outdir, "coverage_summary.tsv")
    with open(sum_tsv, 'w') as f:
        f.write("level\tepsilon\tK\tsilhouette\tcluster\tcluster_size\t"
                "seed_type\tseed_arm\tseed_len\tmean_coverage\tpass_rate\tpassed\n")
        for row in summary_rows:
            f.write(f"{row['level']}\t{row['epsilon']}\t{row['K']}\t{row['silhouette']}\t"
                    f"{row['cluster']}\t{row['cluster_size']}\t{row['seed_type']}\t"
                    f"{row['seed_arm']}\t{row['seed_len']}\t"
                    f"{row['mean_coverage']:.4f}\t{row['pass_rate']:.4f}\t{row['passed']}\n")
    log(f"\n[INFO] saved summary: {sum_tsv}")
    log(f"[INFO] === DONE ===")
    log.close()


if __name__ == '__main__':
    main()
