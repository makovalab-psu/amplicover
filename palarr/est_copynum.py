#!/usr/bin/env python3
# est_copynum.py — automatic amplicon arm copy-number from arm-unique k-mer multiplicity.
#   region canonical k-mers -> multiplicity of ARM-UNIQUE k-mers (single-copy within an arm,
#   so intra-arm satellite is auto-excluded) -> copy number =
#   highest-m PROMINENT peak within [valley-start, arm-unique support end].
import sys, argparse
from collections import Counter

COMP = str.maketrans('ACGT', 'TGCA')

def kmers_canon(s, k):
    for i in range(len(s) - k + 1):
        km = s[i:i+k]
        if 'N' in km:
            continue
        rc = km.translate(COMP)[::-1]
        yield km if km <= rc else rc

def read_region(path, contig):
    parts = []; grab = (contig is None)
    for ln in open(path):
        if ln.startswith('>'):
            if contig is not None:
                grab = (ln[1:].split()[0] == contig)
            continue
        if grab:
            parts.append(ln.strip())
    return ''.join(parts).upper()

def iter_records(path):
    name = None; seq = []
    for ln in open(path):
        if ln.startswith('>'):
            if name is not None:
                yield ''.join(seq).upper()
            name = ln; seq = []
        else:
            seq.append(ln.strip())
    if name is not None:
        yield ''.join(seq).upper()

def arm_unique_set(arms_path, k):
    arm_max = Counter()
    for seq in iter_records(arms_path):
        c = Counter()
        for km in kmers_canon(seq, k):
            c[km] += 1
        for km, ct in c.items():
            if ct > arm_max[km]:
                arm_max[km] = ct
    return set(km for km, mx in arm_max.items() if mx == 1)

def smooth(x, w=3):
    half = w // 2; out = []
    for i in range(len(x)):
        s = x[max(0, i-half):i+half+1]
        out.append(sum(s) / len(s))
    return out

def valley_start(h):
    # first local minimum after the initial low-copy decline (GenomeScope-style)
    for i in range(1, len(h) - 1):
        if h[i] <= h[i-1] and h[i] < h[i+1]:
            return i
    return 0

def support_end(h, floor):
    last = 0
    for i, v in enumerate(h):
        if v >= floor:
            last = i
    return last

def prominences(h):
    n = len(h); pr = {}
    for i in range(1, n - 1):
        if h[i] > h[i-1] and h[i] >= h[i+1]:
            j = i - 1; lmin = h[i]
            while j >= 0 and h[j] < h[i]:
                lmin = min(lmin, h[j]); j -= 1
            j = i + 1; rmin = h[i]
            while j < n and h[j] < h[i]:
                rmin = min(rmin, h[j]); j += 1
            pr[i] = h[i] - max(lmin, rmin)
    return pr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', required=True); ap.add_argument('--contig', default=None)
    ap.add_argument('--arms', required=True)
    ap.add_argument('-k', type=int, default=21)
    ap.add_argument('--mmax', type=int, default=1000)
    ap.add_argument('--prom_frac', type=float, default=0.10)  # prominence >= frac * window max
    ap.add_argument('--floor_frac', type=float, default=0.01) # support end floor
    ap.add_argument('--out_tsv', default=None)
    ap.add_argument('--out_fig', default=None)     # PNG: k-mer copy-number call
    args = ap.parse_args()

    region = read_region(args.region, args.contig)
    rc = Counter()
    for km in kmers_canon(region, args.k):
        rc[km] += 1
    au = arm_unique_set(args.arms, args.k)
    mult = Counter()
    for km in au:
        m = rc.get(km, 0)
        if 0 < m <= args.mmax:
            mult[m] += 1
    h = [mult.get(m, 0) for m in range(1, args.mmax + 1)]   # h[i] -> m = i+1
    hs = smooth(h, 3)
    start = valley_start(hs)
    wmax = max(hs[start:]) if start < len(hs) else max(hs)
    end = support_end(hs, args.floor_frac * wmax)
    pr = prominences(hs)
    thr = args.prom_frac * wmax
    cand = [(i, hs[i], pr[i]) for i in pr if start <= i <= end and pr[i] >= thr]

    if args.out_tsv:
        with open(args.out_tsv, 'w') as o:
            o.write("m\tarmuniq\n")
            for m in range(1, args.mmax + 1):
                o.write(f"{m}\t{mult.get(m,0)}\n")

    print(f"region len={len(region):,}  arm-unique k-mers={len(au):,}")
    print(f"start_cut(m)={start+1}  end_cut(m)={end+1}  window_max={wmax:.0f}  prom_thr={thr:.0f}")
    if not cand:
        print("no significant peak", file=sys.stderr); sys.exit(42)
    print("prominent peaks (m, height, prominence):")
    for i, ht, p in sorted(cand):
        print(f"  m={i+1:<4d}  h={ht:.0f}  prom={p:.0f}")
    RATIO_MIN = 0.55
    hall = Counter()
    for m in rc.values():
        if 0 < m <= args.mmax: hall[m] += 1
    def band(hc, m): return sum(hc.get(x,0) for x in (m-1, m, m+1))
    survivors = []              
    for i, ht, p in cand:         
        m = i + 1                    
        a = band(hall, m); ratio = band(mult, m)/a if a else 0.0
        print(f"  ratio m={m:<4d}  uniq/all={ratio:.2f}  {'keep' if ratio>=RATIO_MIN else 'BUMP'}")
        if ratio >= RATIO_MIN: survivors.append(m)
    N = max(survivors) if survivors else max(cand, key=lambda t: t[0])[0] + 1 
    print(f"COPY_NUMBER_N\t{N}")

    if args.out_fig:
        import os
        os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.dirname(os.path.abspath(args.out_fig)), '.mplcache'))
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ms = list(range(1, args.mmax + 1))
        ywin = max(h[start:end + 1]) * 1.15
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        ax.plot(ms, h,  color='#c98a3a', lw=0.8, alpha=0.9, label='raw')          # raw frequency
        ax.plot(ms, hs, color='#0f766e', lw=2.0, label='smoothed')          # smoothed
        hallv = [hall.get(m, 0) for m in range(1, args.mmax + 1)]
        ax.plot(ms, hallv, color='#9ca3af', lw=1.0, alpha=0.7, ls=':', label='region all-kmer')
        ax.axvline(start + 1, color='#2f855a', ls='--', lw=1.3)
        ax.axvline(end + 1, color='#9f3d2e', ls='--', lw=1.3)
        ax.text(start + 1, ywin * .97, 'start cut\n(valley)', color='#2f855a', fontsize=8, ha='left', va='top')
        ax.text(end + 1, ywin * .97, 'end cut\n(satellite→)', color='#9f3d2e', fontsize=8, ha='right', va='top')
        pk = [i + 1 for i, _, _ in cand]
        ph = [min(hs[i], ywin * .98) for i, _, _ in cand]
        ax.scatter(pk, ph, s=55, facecolors='none', edgecolors='#a4590a', lw=1.6, zorder=5)
        ax.scatter([N], [min(hs[N - 1], ywin * .98)], s=90, color='#a4590a', zorder=6)
        ax.text(N, ywin * .55, f'N = {N}\n(highest-m peak)', color='#a4590a', fontsize=9, fontweight='bold', ha='left')
        ax.set_xlim(1, end + 15); ax.set_ylim(0, ywin)
        ax.set_xlabel('copy number (arm-unique k-mer multiplicity)')
        ax.set_ylabel('# distinct k-mers')
        ax.set_title('amplicon copy-number call')
        ax.legend(loc='upper center', fontsize=8, frameon=False)
        fig.tight_layout(); fig.savefig(args.out_fig, dpi=120); plt.close(fig)
        print(f"figure -> {args.out_fig}")

if __name__ == '__main__':
    main()
