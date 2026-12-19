#!/usr/bin/env python3
"""
inner_pal_segment.py — Detect inner palindrome circulation via minimap2 self-alignment.

For a given palindrome region, performs self-alignment to find the main anti-diagonal
(palindrome RC signal), computes crossing point with main diagonal (y=x), and splits
the region into cleaned (confirmed arm) and clipped (to be rejoined).

Direction-aware: F = cleaned left, clipped right. R = clipped left, cleaned right.

Usage:
  python3 inner_pal_segment.py \
    --ref genome.fa \
    --region chr:start-end \
    --output out.bed \
    --direction F \
    [--min_cov 0.2] [--chain_tol 10000] [--min_aln 1000] \
    [--workdir self_tmp] [--log_file log.txt]
"""

import argparse
import os
import subprocess
import sys


# ============================================================
# Helpers
# ============================================================
def run_cmd(cmd, desc=""):
    """Run shell command, fail fast."""
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"[FATAL] {desc} failed:\n{result.stderr}")
    return result.stdout


def find_crossing(qs, qe, ts, te):
    """Find y=x crossing of line through (qs,te)->(qe,ts). Returns None if invalid."""
    dx = qe - qs
    dy = ts - te
    if dx == 0:
        return None
    slope = dy / dx
    denom = 1 - slope
    if denom == 0:
        return None
    return (te - slope * qs) / denom


def union_span(intervals):
    """Compute union length of (start, end) intervals."""
    if not intervals:
        return 0
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return sum(e - s for s, e in merged)


def parse_paf(paf_path, min_aln):
    """Parse PAF, collect - strand alignments, dedup (qstart < tstart), pre-filter."""
    alns = []
    with open(paf_path) as f:
        for line in f:
            fields = line.strip().split('\t')
            if fields[4] != '-':
                continue
            qlen = int(fields[1])
            qstart = int(fields[2])
            qend = int(fields[3])
            tstart = int(fields[7])
            tend = int(fields[8])
            aln_len = qend - qstart
            if aln_len < min_aln:
                continue
            if qstart >= tstart:
                continue
            intercept = qstart + tend
            matches = int(fields[9])
            alnlen = int(fields[10])
            alns.append((qstart, qend, tstart, tend, aln_len, qlen, intercept,
                         line.strip(), matches, alnlen))
    return alns


def find_best_crossing(alns, min_cov, chain_tol, log):
    """Find crossing point. Strategy 1: largest single. Strategy 2: chaining fallback."""

    cross = None
    best_lines = []
    best_strategy = None
    best_spanning = 0
    best_identity = 0
    best_aln_cov = 0
    best_nfrags = 0
    best_qend = 0
    best_ts = 0
    best_spacer = 0

    # Per-alignment crossing analysis
    alns_by_len = sorted(alns, key=lambda x: x[4], reverse=True)
    log(f"[CROSSING] Analyzing {len(alns)} alignments for diagonal crossing:")
    for i, a in enumerate(alns_by_len[:10]):
        qs, qe, ts, te, aln_len, qlen = a[0], a[1], a[2], a[3], a[4], a[5]
        spanning = aln_len / qlen
        identity = a[8] / a[9] if a[9] > 0 else 0
        c = find_crossing(qs, qe, ts, te)
        if c is not None:
            c_int = int(c)
            if qs <= c <= qe:
                crosses = "YES(within)"
                gap = 0
            else:
                crosses = "NO(extrapolated)"
                gap = c_int - qe if c_int > qe else qs - c_int
        else:
            c_int = None
            crosses = "UNDEF"
            gap = None
        aln_cov = a[8] / aln_len if aln_len > 0 else 0
        log(f"  [{i}] q={qs}-{qe} t={ts}-{te} aln={aln_len} spanning={spanning:.4f} "
            f"identity={identity:.4f} aln_cov={aln_cov:.4f} cross={c_int} diagonal={crosses} gap={gap}")

    # Strategy 1: largest single alignment
    qs, qe, ts, te, aln_len, qlen, _, raw_line, matches, alnlen = alns_by_len[0]
    if aln_len / qlen >= min_cov:
        c = find_crossing(qs, qe, ts, te)
        if c is not None:
            cross = int(c)
            best_lines = [raw_line]
            best_strategy = "single"
            best_spanning = aln_len / qlen
            best_identity = matches / alnlen if alnlen > 0 else 0
            best_aln_cov = matches / aln_len if aln_len > 0 else 0
            best_nfrags = 1
            best_qend = qe
            best_ts = ts
            best_spacer = ts - qe if ts > qe else 0
            gap = cross - qe if cross > qe else qe - cross
            log(f"[STRATEGY1] PASS: cross={cross} qend={qe} gap_to_cross={gap} "
                f"spanning={best_spanning:.4f} identity={best_identity:.4f}")

    # Strategy 2: chaining fallback
    if cross is None:
        log(f"[STRATEGY1] FAIL -> trying chaining (tol={chain_tol})")
        alns_by_qs = sorted(alns, key=lambda x: x[0])

        chains = []
        for a in alns_by_qs:
            placed = False
            for chain in chains:
                anchor_intercept = chain[0][6]
                if abs(a[6] - anchor_intercept) > chain_tol:
                    continue
                last = chain[-1]
                q_gap = a[0] - last[1]
                t_gap = last[2] - a[3]
                if abs(q_gap) > chain_tol or abs(t_gap) > chain_tol:
                    continue
                chain.append(a)
                placed = True
                break
            if not placed:
                chains.append([a])

        log(f"[CHAINING] {len(alns)} alignments -> {len(chains)} chains")
        for ci, chain in enumerate(chains):
            q_intervals = [(a[0], a[1]) for a in chain]
            t_intervals = [(a[2], a[3]) for a in chain]
            q_ulen = union_span(q_intervals)
            t_ulen = union_span(t_intervals)
            u_len = min(q_ulen, t_ulen)
            ch_qlen = chain[0][5]
            spanning = u_len / ch_qlen
            intercepts = [a[6] for a in chain]
            log(f"  chain[{ci}] n={len(chain)} q_union={q_ulen} t_union={t_ulen} union_span={u_len} spanning={spanning:.4f} "
                f"intercept_range={min(intercepts)}-{max(intercepts)}")
            for j, a in enumerate(chain):
                c_frag = find_crossing(a[0], a[1], a[2], a[3])
                c_str = f"{int(c_frag)}" if c_frag else "None"
                log(f"    [{j}] q={a[0]}-{a[1]} t={a[2]}-{a[3]} aln={a[4]} "
                    f"intercept={a[6]} cross={c_str}")

        best_union_len = 0
        for chain in chains:
            q_intervals = [(a[0], a[1]) for a in chain]
            t_intervals = [(a[2], a[3]) for a in chain]
            q_ulen = union_span(q_intervals)
            t_ulen = union_span(t_intervals)
            u_len = min(q_ulen, t_ulen)
            ch_qlen = chain[0][5]
            if u_len / ch_qlen < min_cov:
                continue

            # Crossing from merged chain endpoints
            mqs = min(a[0] for a in chain)
            mqe = max(a[1] for a in chain)
            mts = min(a[2] for a in chain)
            mte = max(a[3] for a in chain)
            c = find_crossing(mqs, mqe, mts, mte)
            if c is not None:
                log(f"  [CHAIN_CROSS] merged q={mqs}-{mqe} t={mts}-{mte} cross at {int(c)}")

            if c is not None and u_len > best_union_len:
                best_union_len = u_len
                cross = int(c)
                best_lines = [a[7] for a in chain]
                best_strategy = "chain"
                best_spanning = u_len / ch_qlen
                total_matches = sum(a[8] for a in chain)
                total_alnlen = sum(a[9] for a in chain)
                best_identity = total_matches / total_alnlen if total_alnlen > 0 else 0
                total_aln_len = sum(a[4] for a in chain)
                best_aln_cov = total_matches / total_aln_len if total_aln_len > 0 else 0
                best_nfrags = len(chain)
                best_qend = min((abs(a[1] - cross), a[1]) for a in chain)[1]
                best_ts = mts
                best_spacer = mts - mqe if mts > mqe else 0
                log(f"[STRATEGY2] PASS: cross={cross} fragments={best_nfrags} "
                    f"spanning={best_spanning:.4f} identity={best_identity:.4f}")

    return cross, best_qend, best_ts, best_lines, best_strategy, best_spanning, best_identity, best_aln_cov, best_nfrags, best_spacer


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Detect inner palindrome via self-alignment crossing point")
    parser.add_argument("--ref", required=True, help="Indexed reference FASTA")
    parser.add_argument("--region", required=True, help="Region chr:start-end")
    parser.add_argument("--output", required=True, help="Output BED")
    parser.add_argument("--direction", required=True, choices=["F", "R"],
                        help="F: cleaned=left, clipped=right. R: clipped=left, cleaned=right")
    parser.add_argument("--min_cov", type=float, default=0.1,
                        help="Min alignment_length / query_length [%(default)s]")
    parser.add_argument("--chain_tol", type=int, default=2000,
                        help="Anti-diagonal intercept tolerance for chaining [%(default)s]")
    parser.add_argument("--min_aln", type=int, default=1000,
                        help="Min individual alignment length [%(default)s]")
    parser.add_argument("--workdir", type=str, default="self_tmp",
                        help="Working directory for intermediate files [%(default)s]")
    parser.add_argument("--log_file", type=str, default=None,
                        help="Log output file (default: stderr)")
    args = parser.parse_args()

    # Setup logging
    logf = open(args.log_file, "w") if args.log_file else sys.stderr
    def log(msg):
        print(msg, file=logf, flush=True)

    # Validate
    if not os.path.isfile(args.ref + ".fai"):
        sys.exit(f"[FATAL] Index not found: {args.ref}.fai")

    # Parse region
    #chrom, coords = args.region.split(":")
    #reg_start, reg_end = [int(x) for x in coords.split("-")] # 20260517
    chrom, coords = args.region.rsplit(":", 1)
    reg_start, reg_end = [int(x) for x in coords.split("-")]
    reg_name = f"{chrom}_{reg_start}_{reg_end}"
    offset = reg_start

    os.makedirs(args.workdir, exist_ok=True)

    # 1. Extract sequence
    tmp_fa = os.path.join(args.workdir, f"{reg_name}.fa")
    run_cmd(f"samtools faidx {args.ref} '{args.region}' > {tmp_fa}", "samtools faidx")
    reg_len = reg_end - reg_start
    log(f"[INFO] Extracted: {args.region} len={reg_len}bp -> {tmp_fa}")
    log(f"[PARAMS] direction={args.direction} min_cov={args.min_cov} min_aln={args.min_aln} chain_tol={args.chain_tol}")

    # 2. Self-align
    half_len = (reg_end - reg_start) // 2
    r_val = min(5000, half_len)
    tmp_paf = os.path.join(args.workdir, f"{reg_name}.paf")
    run_cmd(f"minimap2 -DP -k15 -w8 -r{r_val},{half_len} -c {tmp_fa} {tmp_fa} > {tmp_paf}",
            "minimap2 self-align")

    # PAF stats
    with open(tmp_paf) as f:
        total_lines = sum(1 for _ in f)
    with open(tmp_paf) as f:
        minus_lines = sum(1 for l in f if l.split('\t')[4] == '-')
    log(f"[INFO] PAF: {total_lines} total, {minus_lines} minus strand -> {tmp_paf}")

    # 3. Parse and find crossing
    alns = parse_paf(tmp_paf, args.min_aln)
    if not alns:
        log(f"[WARN] No - strand alignments >= {args.min_aln}bp (after dedup)")
        with open(args.output, 'w') as out:
            pass
        sys.exit(0)
    log(f"[INFO] After mirror cleaning (qstart<tstart) + min_aln={args.min_aln}bp filter: {len(alns)} alignments")

    # Top candidates
    alns_sorted = sorted(alns, key=lambda x: x[4], reverse=True)
    n_show = min(10, len(alns_sorted))
    log(f"[INFO] Top {n_show} by alignment length:")
    for i in range(n_show):
        a = alns_sorted[i]
        qs, qe, ts, te, aln_len, qlen = a[0], a[1], a[2], a[3], a[4], a[5]
        matches, alnlen = a[8], a[9]
        spanning = aln_len / qlen
        identity = matches / alnlen if alnlen > 0 else 0
        aln_cov = matches / aln_len if aln_len > 0 else 0
        log(f"  [{i}] q={qs}-{qe} t={ts}-{te} aln_len={aln_len} "
            f"spanning={spanning:.4f} identity={identity:.4f} aln_cov={aln_cov:.4f}")

    cross, best_qend, best_ts, best_lines, best_strategy, best_spanning, best_identity, best_aln_cov, best_nfrags, best_spacer = \
        find_best_crossing(alns, args.min_cov, args.chain_tol, log)

    # 4. Output chain PAF
    chain_paf = args.output.replace('.bed', '.chain.paf')
    with open(chain_paf, 'w') as pf:
        for l in best_lines:
            pf.write(l + '\n')
        log(f"[INFO] Chain PAF: {chain_paf} ({len(best_lines)} lines)")

    # 5. Compute cleaned/clipped boundaries
    if cross is None:
        log(f"[WARN] No crossing found (single or chained)")
        with open(args.output, 'w') as out:
            pass
        sys.exit(0)

    qlen = alns[0][5]
    spacer = best_spacer
    cleaned_end = best_ts
    clipped_start = best_ts
    log(f"[INFO] Cut at best_ts={best_ts} cross={cross} best_qend={best_qend} spacer={spacer}")

    stats = f"{best_strategy}\t{best_nfrags}\t{best_spanning:.4f}\t{best_identity:.4f}\t{best_aln_cov:.4f}\t{spacer}"

    with open(args.output, 'w') as out:
        if args.direction == "F":
            genomic_cleaned_end = cleaned_end + offset
            genomic_clipped_start = clipped_start + offset
            reg_end_genomic = reg_end
            out.write(f'{chrom}\t{offset}\t{genomic_cleaned_end}\tcleaned\t{stats}\n')
            out.write(f'{chrom}\t{genomic_clipped_start}\t{reg_end_genomic}\tclipped\t{stats}\n')
            log(f"[INFO] F: cleaned={offset}-{genomic_cleaned_end} "
                f"clipped={genomic_clipped_start}-{reg_end_genomic} "
                f"spacer={genomic_clipped_start-genomic_cleaned_end}")
        else:
            genomic_clipped_end = cleaned_end + offset
            genomic_cleaned_start = clipped_start + offset
            reg_end_genomic = reg_end
            out.write(f'{chrom}\t{offset}\t{genomic_clipped_end}\tclipped\t{stats}\n')
            out.write(f'{chrom}\t{genomic_cleaned_start}\t{reg_end_genomic}\tcleaned\t{stats}\n')
            log(f"[INFO] R: clipped={offset}-{genomic_clipped_end} "
                f"cleaned={genomic_cleaned_start}-{reg_end_genomic} "
                f"spacer={genomic_cleaned_start-genomic_clipped_end}")

    log(f"[INFO] cross={cross} direction={args.direction}")
    log(f"[INFO] Done: {args.output}")

    if args.log_file and logf is not sys.stderr:
        logf.close()


if __name__ == "__main__":
    main()
