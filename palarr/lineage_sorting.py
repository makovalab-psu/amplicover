#!/usr/bin/env python3
"""
lineage_pipeline.py
Palindrome arm lineage identification via block decomposition (SibeliaZ + maf2synteny)
+ HDBSCAN clustering on pairwise edit distance of block symbol strings.

Pipeline:
  1. Filter grouped BED: top-level paired arm (arm1/arm2) + unpair, size >= --min_size
  2. bedtools getfasta -> arms.fasta
  2b. Re-map the arms, estimate copy number and tile per-copy (tile_driver.sh) -> remap.tiled.fa,
      copied to arms.fasta. Always runs. With --region it targets that region; without --region
      it targets the whole chromosome of a single-sequence reference FASTA.
  3. SibeliaZ -k <K> -> alignment.maf
  4. maf2synteny -b <B> -> genomes_permutations.txt
  5. Parse permutations -> {arm_name: [signed int list]}
  6. Pairwise symmetric edit distance (RC min) -> normalized distance matrix
  7. HDBSCAN (min_cluster_size=2, precomputed) -> cluster labels
  8. Save distance matrix, cluster labels, histogram, heatmap

Dependencies: bedtools, sibeliaz, maf2synteny, python (numpy, rapidfuzz, hdbscan, matplotlib, scikit-learn)
"""

import argparse
import os
import shutil
import subprocess
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rapidfuzz.distance import Levenshtein
import hdbscan


# ============================================================
# Helpers
# ============================================================
def run_cmd(cmd, desc=""):
    print(f"[CMD] {desc}: {cmd}", flush=True)
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        sys.exit(f"[FATAL] {desc} failed (exit code {result.returncode})")


# ============================================================
# Otsu threshold
# ============================================================
def otsu_threshold(values, step=1000):
    """Compute Otsu's threshold to split values into 2 classes.
    Returns threshold that minimizes within-class variance."""
    vals = np.array(values)
    if len(vals) < 2:
        print(f"[NO_PALARRAY] otsu_threshold: need >=2 values, got {len(vals)}; no pal-array", file=sys.stderr); sys.exit(42)
    if int(vals.min()) == int(vals.max()):
        median_val = int(np.median(vals))
        print(f"[WARN] otsu_threshold: all values identical ({median_val}). "
              f"Returning median.", flush=True)
        return median_val
    best_t, best_var = 0, float('inf')
    for t in range(int(vals.min()), int(vals.max()), step):
        c1 = vals[vals < t]
        c2 = vals[vals >= t]
        if len(c1) == 0 or len(c2) == 0:
            continue
        w1, w2 = len(c1) / len(vals), len(c2) / len(vals)
        var = w1 * c1.var() + w2 * c2.var()
        if var < best_var:
            best_var = var
            best_t = t
    print(f"[OTSU] threshold={best_t}bp, small(<{best_t})={int(np.sum(vals < best_t))}, "
          f"large(>={best_t})={int(np.sum(vals >= best_t))}", flush=True)
    return best_t


def collect_arm_lengths(bed_path):
    """Collect paired arm + unpair lengths for Otsu computation.
    (nest=top check removed: dedup now handles nested pal removal)"""
    lens = []
    with open(bed_path) as fi:
        for line in fi:
            f = line.rstrip('\n').split('\t')
            if len(f) < 4:
                continue
            meta = f[3].split(';')
            name = meta[0]
            is_paired_arm = ('.arm1' in name or '.arm2' in name) and name.startswith('pal')
            is_unpair = '.unpair' in name and name.startswith('pal')
            if not (is_paired_arm or is_unpair):
                continue
            lens.append(int(f[2]) - int(f[1]))
    return lens


# ============================================================
# Step 1: BED filter
# ============================================================
def filter_bed(bed_path, out_bed, min_size):
    print(f"\n[STEP 1] Filtering BED (min_size={min_size}, paired+unpair)", flush=True)
    n_kept = 0
    with open(bed_path) as fi, open(out_bed, 'w') as fo:
        for line in fi:
            f = line.rstrip('\n').split('\t')
            if len(f) < 4:
                continue
            meta = f[3].split(';')
            name = meta[0]

            is_paired_arm = ('.arm1' in name or '.arm2' in name) and name.startswith('pal')
            is_unpair = '.unpair' in name and name.startswith('pal')
            if not (is_paired_arm or is_unpair):
                continue

            length = int(f[2]) - int(f[1])
            if length < min_size:
                continue

            fo.write(f"{f[0]}\t{f[1]}\t{f[2]}\t{name}\n")
            n_kept += 1
    print(f"[STEP 1] Kept {n_kept} arms", flush=True)
    if n_kept < 1:
        print(f"[NO_PALARRAY] Only {n_kept} arm passed filter (need >=1); no palindrome array", file=sys.stderr); sys.exit(42)


# ============================================================
# Step 2: FASTA extract
# ============================================================
def extract_fasta(bed_path, ref_path, out_fasta):
    print(f"\n[STEP 2] Extracting FASTA via bedtools getfasta", flush=True)
    run_cmd(f"bedtools getfasta -fi {ref_path} -bed {bed_path} -name > {out_fasta}",
            "bedtools getfasta")
    n_seqs = 0
    with open(out_fasta) as f:
        for line in f:
            if line.startswith('>'):
                n_seqs += 1
    print(f"[STEP 2] Extracted {n_seqs} sequences", flush=True)


# ============================================================
# Step 3: SibeliaZ
# ============================================================
def run_sibeliaz(arms_fasta, sibeliaz_dir, k, a, f, threads):
    print(f"\n[STEP 3] Running SibeliaZ (k={k})", flush=True)
    if os.path.exists(sibeliaz_dir):
        shutil.rmtree(sibeliaz_dir)
    f_opt = f"-f {f}" if f > 0 else ""
    cmd = f"sibeliaz -k {k} -a {a} {f_opt} -t {threads} -o {sibeliaz_dir} {arms_fasta}"
    run_cmd(cmd, "sibeliaz")
    maf_path = os.path.join(sibeliaz_dir, "alignment.maf")
    if not os.path.exists(maf_path):
        sys.exit(f"[FATAL] SibeliaZ did not produce {maf_path}")
    print(f"[STEP 3] alignment.maf created", flush=True)
    return maf_path


# ============================================================
# Step 4: maf2synteny
# ============================================================
def run_maf2synteny(maf_path, synteny_dir, b):
    print(f"\n[STEP 4] Running maf2synteny (b={b})", flush=True)
    if os.path.exists(synteny_dir):
        shutil.rmtree(synteny_dir)
    cmd = f"maf2synteny -o {synteny_dir} -b {b} {maf_path}"
    run_cmd(cmd, "maf2synteny")
    perm_path = os.path.join(synteny_dir, str(b), "genomes_permutations.txt")
    if not os.path.exists(perm_path):
        sys.exit(f"[FATAL] maf2synteny did not produce {perm_path}")
    print(f"[STEP 4] genomes_permutations.txt created", flush=True)
    return perm_path


# ============================================================
# Step 5: Parse permutations
# ============================================================
def parse_permutations(perm_path):
    print(f"\n[STEP 5] Parsing permutations", flush=True)
    perms = {}
    current = None
    with open(perm_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                current = line[1:].split()[0]
            elif line and current:
                tokens = line.split()
                # last token is '$'
                ints = [int(t) for t in tokens if t != '$']
                perms[current] = ints
                current = None
    print(f"[STEP 5] Parsed {len(perms)} arm permutations", flush=True)
    empty_arms = [a for a, p in perms.items() if len(p) == 0]
    if empty_arms:
        print(f"[WARN] Dropping {len(empty_arms)} arms with empty permutation:", flush=True)
        for a in empty_arms:
            print(f"  - {a}", flush=True)
        for a in empty_arms:
            del perms[a]
    if len(perms) < 2:
        print(f"[NO_PARARRAY] Only {len(perms)} permutation (need >=2); no palindrome array", file=sys.stderr); sys.exit(42)
    return perms


# ============================================================
# Step 6: Pairwise distance matrix
# ============================================================
def rc_perm(perm):
    """Reverse complement: reverse order and flip sign."""
    return [-x for x in reversed(perm)]


def pairwise_distance_matrix(perms):
    print(f"\n[STEP 6] Computing pairwise edit distance matrix (RC min, normalized)", flush=True)
    arms = list(perms.keys())
    n = len(arms)
    dist = np.zeros((n, n), dtype=float)

    for i in range(n):
        a = perms[arms[i]]
        a_str = ' '.join(f"{'+' if x>0 else ''}{x}" for x in a)
        for j in range(i + 1, n):
            b = perms[arms[j]]
            b_rc = rc_perm(b)
            d_fwd = Levenshtein.distance(a, b)
            d_rev = Levenshtein.distance(a, b_rc)
            raw_dist = min(d_fwd, d_rev)
            normalized_dist = raw_dist / max(len(a), len(b))
            dist[i][j] = dist[j][i] = normalized_dist
            chosen = 'fwd' if d_fwd <= d_rev else 'rc'
            b_str = ' '.join(f"{'+' if x>0 else ''}{x}" for x in b)
            b_rc_str = ' '.join(f"{'+' if x>0 else ''}{x}" for x in b_rc)
            print(f"[PAIR] {arms[i]} vs {arms[j]} | "
                  f"d_fwd={d_fwd} d_rev={d_rev} chosen={chosen} "
                  f"raw_dist={raw_dist} normalized_dist={normalized_dist:.4f}", flush=True)
            print(f"  A    : {a_str}", flush=True)
            print(f"  B    : {b_str}", flush=True)
            print(f"  RC(B): {b_rc_str}", flush=True)

    print(f"[STEP 6] Distance matrix: {n}x{n}", flush=True)
    return arms, dist


def save_distance_matrix(arms, dist, out_tsv):
    with open(out_tsv, 'w') as f:
        f.write('arm\t' + '\t'.join(arms) + '\n')
        for i, a in enumerate(arms):
            row = '\t'.join(f"{x:.6f}" for x in dist[i])
            f.write(f"{a}\t{row}\n")
    print(f"[INFO] Saved distance matrix: {out_tsv}", flush=True)


def plot_histogram(dist, out_png):
    n = dist.shape[0]
    upper = dist[np.triu_indices(n, k=1)]
    plt.figure(figsize=(8, 5))
    plt.hist(upper, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('normalized edit distance')
    plt.ylabel('count')
    plt.title(f'Pairwise distance distribution (n_pair={len(upper)})')
    plt.tight_layout()
    plt.savefig(out_png, dpi=100)
    plt.close()
    print(f"[INFO] Saved histogram: {out_png}", flush=True)


def plot_heatmap(arms, dist, labels, out_png):
    # reorder by cluster label
    order = np.argsort(labels)
    dist_ord = dist[order][:, order]
    plt.figure(figsize=(10, 9))
    plt.imshow(dist_ord, cmap='viridis', aspect='auto')
    plt.colorbar(label='normalized edit distance')
    plt.title('Pairwise distance (reordered by cluster)')
    plt.xlabel('arm (reordered)')
    plt.ylabel('arm (reordered)')
    plt.tight_layout()
    plt.savefig(out_png, dpi=100)
    plt.close()
    print(f"[INFO] Saved heatmap: {out_png}", flush=True)


def plot_mds(arms, dist, labels, out_png):
    """2D MDS projection colored by cluster."""
    from sklearn.manifold import MDS
    mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42, n_init=4)
    coords = mds.fit_transform(dist.astype(np.float64))

    plt.figure(figsize=(10, 8))
    unique_labels = sorted(set(labels))
    n_real = len([l for l in unique_labels if l != -1])
    cmap = plt.get_cmap('tab20', max(n_real, 1))

    for cl in unique_labels:
        mask = labels == cl
        if cl == -1:
            plt.scatter(coords[mask, 0], coords[mask, 1],
                        label='noise', alpha=0.5, s=30, c='lightgray',
                        edgecolors='black', linewidth=0.5)
        else:
            plt.scatter(coords[mask, 0], coords[mask, 1],
                        label=f'cluster {cl} (n={int(mask.sum())})',
                        alpha=0.8, s=40, c=[cmap(cl)], edgecolors='black', linewidth=0.3)

    plt.xlabel('MDS-1')
    plt.ylabel('MDS-2')
    plt.title('MDS projection of arm permutations (colored by cluster)')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved MDS plot: {out_png}", flush=True)


# ============================================================
# Step 7: HDBSCAN
# ============================================================
def cluster_hdbscan(dist, min_cluster_size, cluster_selection_epsilon):
    print(f"\n[STEP 7] HDBSCAN (min_cluster_size={min_cluster_size}, "
          f"cluster_selection_epsilon={cluster_selection_epsilon}, metric=precomputed)", flush=True)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric='precomputed',
    )
    labels = clusterer.fit_predict(dist.astype(np.float64))
    n_clusters = len(set(labels) - {-1})
    n_noise = int(np.sum(labels == -1))
    print(f"[STEP 7] Clusters: {n_clusters}, Noise: {n_noise}", flush=True)
    return labels, clusterer.probabilities_, clusterer.cluster_persistence_


def compute_cluster_summary(arms, dist, labels, probabilities, persistence):
    """Per-cluster size, within/between distance, persistence, silhouette."""
    print(f"\n[STEP 7b] Computing cluster summary", flush=True)
    unique_labels = sorted(set(labels) - {-1})

    # Silhouette score (global, excluding noise)
    sil_global = None
    non_noise_mask = labels != -1
    if non_noise_mask.sum() >= 2 and len(unique_labels) >= 2:
        from sklearn.metrics import silhouette_score
        sil_global = silhouette_score(dist[non_noise_mask][:, non_noise_mask],
                                       labels[non_noise_mask], metric='precomputed')
        print(f"[STEP 7b] Global silhouette: {sil_global:.4f}", flush=True)
    else:
        print(f"[STEP 7b] Silhouette not computed (need >=2 clusters, >=2 non-noise points)", flush=True)

    # Per-cluster summary
    summary = []
    for cl in unique_labels:
        mask = labels == cl
        idx = np.where(mask)[0]
        size = len(idx)
        # within-cluster distance (upper triangle)
        if size >= 2:
            within = dist[np.ix_(idx, idx)][np.triu_indices(size, k=1)]
            mean_within = within.mean()
        else:
            mean_within = 0.0
        # between-cluster distance (this cluster vs all other non-noise)
        other_mask = (labels != cl) & (labels != -1)
        other_idx = np.where(other_mask)[0]
        if len(other_idx) > 0:
            between = dist[np.ix_(idx, other_idx)]
            mean_between = between.mean()
        else:
            mean_between = 0.0
        # persistence score for this cluster (HDBSCAN stability)
        persistence_val = float(persistence[cl]) if cl < len(persistence) else 0.0
        summary.append({
            'cluster': cl, 'size': size,
            'mean_within': mean_within, 'mean_between': mean_between,
            'persistence': persistence_val,
        })

    # noise entry
    n_noise = int(np.sum(labels == -1))
    if n_noise > 0:
        summary.append({
            'cluster': -1, 'size': n_noise,
            'mean_within': None, 'mean_between': None, 'persistence': None,
        })

    return summary, sil_global


def save_cluster_summary(summary, sil_global, out_tsv):
    with open(out_tsv, 'w') as f:
        f.write(f"# global_silhouette\t{sil_global if sil_global is not None else 'NA'}\n")
        f.write('cluster\tsize\tmean_within_dist\tmean_between_dist\tpersistence\n')
        for s in summary:
            mw = f"{s['mean_within']:.6f}" if s['mean_within'] is not None else 'NA'
            mb = f"{s['mean_between']:.6f}" if s['mean_between'] is not None else 'NA'
            pr = f"{s['persistence']:.6f}" if s['persistence'] is not None else 'NA'
            f.write(f"{s['cluster']}\t{s['size']}\t{mw}\t{mb}\t{pr}\n")
    print(f"[INFO] Saved cluster summary: {out_tsv}", flush=True)

    # Also print summary to stdout for log
    print(f"\n[CLUSTER SUMMARY]", flush=True)
    print(f"  global_silhouette: {sil_global if sil_global is not None else 'NA'}", flush=True)
    print(f"  {'cluster':>8} {'size':>6} {'mean_within':>12} {'mean_between':>13} {'persistence':>12}", flush=True)
    for s in summary:
        mw = f"{s['mean_within']:.4f}" if s['mean_within'] is not None else 'NA'
        mb = f"{s['mean_between']:.4f}" if s['mean_between'] is not None else 'NA'
        pr = f"{s['persistence']:.4f}" if s['persistence'] is not None else 'NA'
        print(f"  {s['cluster']:>8} {s['size']:>6} {mw:>12} {mb:>13} {pr:>12}", flush=True)


def orient_perms_by_cluster(arms, perms, labels):
    """For each cluster, pick longest-perm arm as reference.
    Orient other arms in cluster to match reference (fwd vs rc, pick smaller distance).
    Noise arms keep fwd orientation.
    Returns dict: arm -> (oriented_perm, orientation_tag)
    """
    cluster_arms = defaultdict(list)
    for a, lab in zip(arms, labels):
        cluster_arms[lab].append(a)

    oriented = {}
    for cl, members in cluster_arms.items():
        if cl == -1:
            # noise: keep fwd
            for a in members:
                oriented[a] = (perms[a], 'fwd')
            continue
        # Reference = longest perm
        ref = max(members, key=lambda a: len(perms[a]))
        ref_perm = perms[ref]
        oriented[ref] = (ref_perm, 'fwd')
        for a in members:
            if a == ref:
                continue
            p = perms[a]
            p_rc = rc_perm(p)
            d_fwd = Levenshtein.distance(ref_perm, p)
            d_rev = Levenshtein.distance(ref_perm, p_rc)
            if d_fwd <= d_rev:
                oriented[a] = (p, 'fwd')
            else:
                oriented[a] = (p_rc, 'rc')
    return oriented


def save_labels(arms, perms, labels, probabilities, out_tsv):
    oriented = orient_perms_by_cluster(arms, perms, labels)
    with open(out_tsv, 'w') as f:
        f.write('arm\tcluster\tprobability\torientation\tperm_length\tpermutation\n')
        for a, lab, p in zip(arms, labels, probabilities):
            op, tag = oriented[a]
            perm_str = ' '.join(f"{'+' if x>0 else ''}{x}" for x in op)
            f.write(f"{a}\t{lab}\t{p:.6f}\t{tag}\t{len(op)}\t{perm_str}\n")
    print(f"[INFO] Saved cluster labels: {out_tsv}", flush=True)


def run_remap(arms_fasta, ref_path, region, outdir, copynum_k, threads, remap_coverage):
    """Re-map Otsu arms to the region and tile per-copy (tile_driver.sh, same dir).
    Returns the tiled per-copy FASTA (arms_remap) to feed SibeliaZ."""
    print(f"\n[STEP 2b] Re-mapping arms + tiling copies (region={region})", flush=True)
    chrom, se = region.rsplit(':', 1)
    start, end = se.split('-')
    driver = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tile_driver.sh")
    cmd = f"bash {driver} remap {ref_path} {chrom} {start} {end} {arms_fasta} {outdir} {copynum_k} {threads} {remap_coverage}"
    print(f"[CMD] remap (tile_driver): {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    if rc == 42:                                        # no significant peak -> not an array; propagate skip
        print("[NO_PALARRAY] remap: no copy-number peak; not an array", file=sys.stderr); sys.exit(42)
    if rc != 0:
        sys.exit(f"[FATAL] remap (tile_driver) failed (exit code {rc})")
    
    remap_fa = os.path.join(outdir, "remap.tiled.fa")
    if not os.path.exists(remap_fa):
        sys.exit(f"[FATAL] remap did not produce {remap_fa}")
    return remap_fa

def full_chromosome_region(ref_path):
    """contig:0-length of the single sequence of the reference FASTA."""
    names = []
    length = 0
    with open(ref_path) as f:
        for line in f:
            if line.startswith('>'):
                names.append(line[1:].split()[0])
            else:
                length += len(line.strip())
    if len(names) != 1:
        sys.exit(f"[FATAL] --region not given and {ref_path} holds {len(names)} sequences; whole-chromosome remap needs exactly one")
    return f"{names[0]}:0-{length}"


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bed', required=True, help='grouped BED file')
    parser.add_argument('--ref', required=True, help='reference FASTA')
    parser.add_argument('--outdir', required=True, help='output directory')
    parser.add_argument('--min_size', type=int, default=0,
                        help='minimum arm size bp. 0=Otsu (auto), >0=manual [default=0]')
    parser.add_argument('--threads', type=int, default=1, help='[default=1]')
    parser.add_argument('--sibeliaz_k', type=int, default=15, help='[default=15]')
    parser.add_argument('--sibeliaz_a', type=int, default=150,
                        help='k-mer abundance filter [default=150]')
    parser.add_argument('--sibeliaz_f', type=int, default=0,
                        help='Bloom filter size (0=SibeliaZ default = input*3) [default=0]')
    parser.add_argument('--maf2synteny_b', type=int, default=500,
                        help='synteny block scale [default=500]')
    parser.add_argument('--hdbscan_min_cluster_size', type=int, default=2, help='[default=2]')
    parser.add_argument('--hdbscan_epsilon', type=float, default=0.25,
                        help='cluster_selection_epsilon: pairs with distance <= epsilon are merged into same cluster. 0=disabled [default=0.25]')
    parser.add_argument('--region', default=None,
                        help='contig:start-end target of arm re-mapping (remap). Remap always runs. With --region it targets this region; without it, the whole chromosome of a single-sequence reference FASTA')
    parser.add_argument('--copynum_k', type=int, default=21, help='copy-number k-mer size [21]')
    parser.add_argument('--remap-coverage', type=float, default=0.80,
                        help='minimum query (arm) coverage of a remap alignment used for tiling [default=0.80]')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    filtered_bed = os.path.join(args.outdir, "arms.bed")
    arms_fasta   = os.path.join(args.outdir, "arms.fasta")
    sibeliaz_dir = os.path.join(args.outdir, "sibeliaz_out")
    synteny_dir  = os.path.join(args.outdir, "synteny_out")
    dist_tsv     = os.path.join(args.outdir, "distance_matrix.tsv")
    labels_tsv   = os.path.join(args.outdir, "cluster_labels.tsv")
    summary_tsv  = os.path.join(args.outdir, "cluster_summary.tsv")
    hist_png     = os.path.join(args.outdir, "distance_histogram.png")
    heat_png     = os.path.join(args.outdir, "distance_heatmap.png")
    mds_png      = os.path.join(args.outdir, "distance_mds.png")

    # Determine min_size: manual or Otsu
    if args.min_size > 0:
        min_size = args.min_size
        print(f"[INFO] Using manual min_size: {min_size}bp", flush=True)
    else:
        print(f"[INFO] min_size=0 -> computing Otsu threshold from paired arm lengths", flush=True)
        paired_lens = collect_arm_lengths(args.bed)
        min_size = otsu_threshold(paired_lens)

    filter_bed(args.bed, filtered_bed, min_size)
    extract_fasta(filtered_bed, args.ref, arms_fasta)
    if args.region:                                    # remap: cluster tiled per-copy, not Otsu arms
        sib_input = run_remap(arms_fasta, args.ref, args.region, args.outdir, args.copynum_k, args.threads, args.remap_coverage)
    else:
        sib_input = run_remap(arms_fasta, args.ref, full_chromosome_region(args.ref), args.outdir, args.copynum_k, args.threads, args.remap_coverage)
    shutil.copy(sib_input, arms_fasta)
    maf_path = run_sibeliaz(sib_input, sibeliaz_dir, args.sibeliaz_k, args.sibeliaz_a, args.sibeliaz_f, args.threads)

    perm_path = run_maf2synteny(maf_path, synteny_dir, args.maf2synteny_b)
    perms = parse_permutations(perm_path)
    arms, dist = pairwise_distance_matrix(perms)
    save_distance_matrix(arms, dist, dist_tsv)
    plot_histogram(dist, hist_png)
    labels, probabilities, persistence = cluster_hdbscan(
        dist, args.hdbscan_min_cluster_size, args.hdbscan_epsilon)
    save_labels(arms, perms, labels, probabilities, labels_tsv)
    summary, sil_global = compute_cluster_summary(arms, dist, labels, probabilities, persistence)
    save_cluster_summary(summary, sil_global, summary_tsv)
    plot_heatmap(arms, dist, labels, heat_png)
    plot_mds(arms, dist, labels, mds_png)

    print(f"\n[DONE] Output in {args.outdir}", flush=True)


if __name__ == '__main__':
    main()
