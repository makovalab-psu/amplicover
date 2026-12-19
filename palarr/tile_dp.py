#!/usr/bin/env python3
# tile_dp.py — count-constrained tiling of arm placements -> cleaned copy BED + FASTA.
#   candidates = minimap2 arm->region placements filtered by gap-compressed identity and
#   arm(query) coverage; select exactly N non-overlapping copies maximizing matched bp
#   (2D count-DP); emit reference-coord BED and per-copy FASTA (reverse copies revcomp'd
#   to arm orientation) for downstream HDBSCAN sub-lineage clustering.
import argparse
import sys
from bisect import bisect_right

COMP = str.maketrans('ACGTacgt', 'TGCAtgca')

def read_region(path):
    name = None; parts = []
    for ln in open(path):
        if ln.startswith('>'):
            if name is None:
                name = ln[1:].split()[0]
            continue
        parts.append(ln.strip())
    return name, ''.join(parts)   # case preserved

def parse_paf(path, min_id, tau):
    P = []
    for ln in open(path):
        f = ln.rstrip('\n').split('\t')
        qlen = int(f[1]); qs = int(f[2]); qe = int(f[3])
        ts = int(f[7]); te = int(f[8]); nm = int(f[9]); al = int(f[10])
        de = None
        for t in f[12:]:
            if t.startswith('de:f:'):
                de = float(t[5:]); break
        gc = (1 - de) if de is not None else nm / al
        qcov = (qe - qs) / qlen
        if gc >= min_id and qcov >= tau:
            P.append(dict(ts=ts, te=te, nm=nm, gc=gc, arm=f[0], strand=f[4]))
    return P

def count_dp(cands, N, max_overlap, kmax):
    # dp up to kmax (for the elbow curve); backtrack the selection at k=N.
    items = sorted(cands, key=lambda p: p['te'])
    ends = [p['te'] for p in items]; n = len(items)
    K = min(kmax, n)
    dp = [[0] * (K + 1) for _ in range(n + 1)]
    take = [[False] * (K + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        p = items[i-1]; pi = bisect_right(ends, p['ts'] + max_overlap, 0, i - 1)
        for k in range(1, K + 1):
            tk = p['nm'] + dp[pi][k-1]
            if tk > dp[i-1][k]:
                dp[i][k] = tk; take[i][k] = True
            else:
                dp[i][k] = dp[i-1][k]
    curve = [dp[n][k] for k in range(K + 1)]          # matched-bp vs k (elbow)
    sel = []; i = n; k = min(N, K)
    while i > 0 and k > 0:
        if take[i][k]:
            p = items[i-1]; sel.append(p)
            i = bisect_right(ends, p['ts'] + max_overlap, 0, i - 1); k -= 1
        else:
            i -= 1
    return sel[::-1], curve

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paf', required=True)
    ap.add_argument('--region', required=True)          # region.fa (for copy sequences)
    ap.add_argument('-N', type=int, required=True)       # copy count from est_copynum
    ap.add_argument('--min_id', type=float, default=0.80)
    ap.add_argument('--tau', type=float, default=0.80)
    ap.add_argument('--delta', type=int, default=0)      # bounded overlap
    ap.add_argument('--chrom', required=True)            # reference contig
    ap.add_argument('--offset', type=int, required=True) # region BED start on contig
    ap.add_argument('--out_prefix', required=True)
    args = ap.parse_args()

    _, rseq = read_region(args.region)
    cands = parse_paf(args.paf, args.min_id, args.tau)
    kmax = min(len(cands), max(2 * args.N, 150))          # elbow curve range
    sel, curve = count_dp(cands, args.N, args.delta, kmax)
    if not sel:
        print(f"[WARNING] tile_dp: 0 copies placed for {args.chrom}:{args.offset} "
              f"(candidates={len(cands)} N={args.N} min_id={args.min_id} tau={args.tau}); "
              f"expected >=1 from self-hits -- inspect PAF / gates", file=sys.stderr)
    with open(args.out_prefix + '.elbow.tsv', 'w') as e:
        e.write("k\tcoverage_Mb\n")
        for k, v in enumerate(curve):
            e.write(f"{k}\t{v/1e6:.4f}\n")

    bed = open(args.out_prefix + '.tiled.bed', 'w')
    fa = open(args.out_prefix + '.tiled.fa', 'w')
    for p in sorted(sel, key=lambda x: x['ts']):
        gs = p['ts'] + args.offset; ge = p['te'] + args.offset   # actual mapped location
        arm_name = p['arm'].split('::')[0]                # strip original coords -> pal145.unpair
        cid = f"{arm_name}_remap::{args.chrom}:{gs}-{ge}"  # {src}_remap :: mapped contig:start-end
        bed.write(f"{args.chrom}\t{gs}\t{ge}\t{cid}\t{p['gc']:.3f}\t{p['strand']}\tderived_from={p['arm']}\n")
        sub = rseq[p['ts']:p['te']]
        fa.write(f">{cid}\n")                              # arms.fasta convention: name::chrom:s-e
        for x in range(0, len(sub), 80):
            fa.write(sub[x:x+80] + '\n')
    bed.close(); fa.close()
    covered = sum(p['te'] - p['ts'] for p in sel)
    print(f"candidates={len(cands)}  placed={len(sel)}  target_N={args.N}  "
          f"covered={covered/1e6:.2f} Mb  -> {args.out_prefix}.tiled.bed/.fa")

if __name__ == '__main__':
    main()
