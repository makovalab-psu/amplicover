#!/usr/bin/env python3
"""
dedup_grouped.py — Remove arm records with >= overlap_threshold genomic overlap in grouped.bed.

Algorithm:
  1. Parse grouped.bed (chrom, start, end, meta col4)
  2. For each pair of arms on same chrom, compute overlap/min_len
  3. If >= threshold, pair is a dedup candidate
  4. For each pair (pairwise sequential): keep longer arm, mark shorter as removed
     (tie: lexicographic name order)
  5. Write kept arms with extended meta:
     - orig_members: [kept_name, removed_name1, ...] (kept is always first)
     - ovlp_min:     [1.0, overlap/min_len for each removed]   (dedup judgment metric)
     - ovlp_max:     [1.0, overlap/max_len for each removed]   (kept-reference metric)

Output format (col4):
  name=<kept>;orig_members=<self,r1,r2>;ovlp_min=<1.0,m1,m2>;ovlp_max=<1.0,M1,M2>;
  nest=<...>;div=<...>;kprop=<...>;eident=<...>

Usage:
  python3 dedup_grouped.py --bed grouped.bed --output grouped_dedup.bed \\
    [--overlap_threshold 0.5] [--log_file dedup.log]
"""

import argparse
import sys
from collections import defaultdict


# ============================================================
# BED I/O
# ============================================================
def parse_meta(meta_str):
    """Parse col4 like 'palX.armY;nest=top;div=normal;kprop=..;eident=..' into dict.
    First token (before ';') is treated as 'name' (no key=value form)."""
    parts = meta_str.split(";")
    result = {"name": parts[0]}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            result[k] = v
    return result


def load_bed(path):
    """Load grouped.bed. Returns list of arm dicts.
    Only pal records (name starts with 'pal') are loaded. amp records are ignored."""
    arms = []
    n_total = 0
    n_skipped = 0
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                continue
            n_total += 1
            chrom = fields[0]
            start = int(fields[1])
            end = int(fields[2])
            meta = parse_meta(fields[3])
            if not meta["name"].startswith("pal"):
                n_skipped += 1
                continue
            arms.append({
                "chrom": chrom,
                "start": start,
                "end": end,
                "length": end - start,
                "name": meta["name"],
                "meta": meta,
            })
    print(f"[INFO] Loaded {len(arms)} pal records (skipped {n_skipped} non-pal out of {n_total} total)",
          file=sys.stderr, flush=True)
    return arms


# ============================================================
# Overlap helpers
# ============================================================
def overlap_bp(a1, a2):
    if a1["chrom"] != a2["chrom"]:
        return 0
    return max(0, min(a1["end"], a2["end"]) - max(a1["start"], a2["start"]))


def overlap_min_frac(a1, a2):
    ov = overlap_bp(a1, a2)
    len_min = min(a1["length"], a2["length"])
    if len_min <= 0:
        return 0.0
    return ov / len_min


def overlap_max_frac(a1, a2):
    ov = overlap_bp(a1, a2)
    len_max = max(a1["length"], a2["length"])
    if len_max <= 0:
        return 0.0
    return ov / len_max


# ============================================================
# Dedup logic
# ============================================================
def collect_dedup_pairs(arms, threshold):
    """Return list of (i, j) pairs where overlap/min_len >= threshold."""
    pairs = []
    n = len(arms)
    for i in range(n):
        for j in range(i + 1, n):
            if arms[i]["chrom"] != arms[j]["chrom"]:
                continue
            frac = overlap_min_frac(arms[i], arms[j])
            if frac >= threshold:
                pairs.append((i, j))
    return pairs


def choose_kept(arm_a, arm_b):
    """Return (kept, removed) by longest; tie -> lexicographic name."""
    if arm_a["length"] > arm_b["length"]:
        return arm_a, arm_b
    if arm_b["length"] > arm_a["length"]:
        return arm_b, arm_a
    # tie: shorter name first lexicographically = kept
    if arm_a["name"] <= arm_b["name"]:
        return arm_a, arm_b
    return arm_b, arm_a


def _init_survivor(arm):
    """Wrap an arm dict as a survivor: attach orig_members tracking (self only)."""
    s = dict(arm)
    s["orig_members"] = [arm["name"]]
    s["ovlp_min_list"] = [1.0]
    s["ovlp_max_list"] = [1.0]
    return s


def _find_first_overlap(survivors, threshold, start_i=0):
    """Sorted coordinate sweep. Find first (i, j) pair where overlap/min_len >= threshold.
    survivors must be sorted by (chrom, start).
    Returns (i, j, om, oM) or None if no such pair."""
    n = len(survivors)
    for i in range(start_i, n):
        for j in range(i + 1, n):
            if survivors[i]["chrom"] != survivors[j]["chrom"]:
                break
            if survivors[j]["start"] >= survivors[i]["end"]:
                break
            om = overlap_min_frac(survivors[i], survivors[j])
            if om >= threshold:
                oM = overlap_max_frac(survivors[i], survivors[j])
                return (i, j, om, oM)
    return None


def dedup(arms, threshold, log):
    """Coordinate-sweep dedup with release-on-reabsorb.

    Algorithm:
      - Sort survivors by (chrom, start).
      - Find first overlapping pair (overlap/min_len >= threshold).
      - Merge: pick longer (tie: lex) as kept.
        * If removed had absorbed members previously -> RELEASE: put those members
          back into survivors as fresh singletons (orig_members reset).
          kept absorbs only `removed` itself.
        * Else normal absorb: kept.orig_members += [removed.name].
      - Resort, restart sweep from leftmost new/changed position.
      - Repeat until no overlap pair remains.

    Returns list of survivor arm dicts with orig_members / ovlp_min_list / ovlp_max_list.
    """
    # Initialize survivors
    survivors = [_init_survivor(a) for a in arms]
    n_initial = len(survivors)

    survivors.sort(key=lambda a: (a["chrom"], a["start"]))

    n_merge = 0
    n_release = 0
    n_skip_transitive = 0  # kept for compatibility with old log format (always 0 now)

    while True:
        hit = _find_first_overlap(survivors, threshold)
        if hit is None:
            break
        i, j, om, oM = hit
        a = survivors[i]
        b = survivors[j]

        kept, removed = choose_kept(a, b)
        removed_had_members = len(removed["orig_members"]) > 1

        if removed_had_members:
            # Release: removed's previously-absorbed members come back as fresh singletons
            released_names = [m for m in removed["orig_members"] if m != removed["name"]]
            released_arms = []
            for m_name in released_names:
                # Find original arm record by name
                orig = next((x for x in arms if x["name"] == m_name), None)
                if orig is None:
                    sys.exit(f"[FATAL] release: cannot find original arm '{m_name}' in input")
                released_arms.append(_init_survivor(orig))

            # kept absorbs only 'removed' itself (not its prior members)
            kept["orig_members"].append(removed["name"])
            kept["ovlp_min_list"].append(round(om, 4))
            kept["ovlp_max_list"].append(round(oM, 4))

            # Remove 'removed' from survivors, add released back
            survivors = [s for s in survivors if s["name"] != removed["name"]]
            survivors.extend(released_arms)
            survivors.sort(key=lambda a: (a["chrom"], a["start"]))

            log(f"[RELEASE] keep={kept['name']} (len={kept['length']}) "
                f"remove={removed['name']} (len={removed['length']}) "
                f"ovlp_min={om:.4f} ovlp_max={oM:.4f} "
                f"released={','.join(released_names)}")
            n_release += 1
        else:
            # Normal absorb
            kept["orig_members"].append(removed["name"])
            kept["ovlp_min_list"].append(round(om, 4))
            kept["ovlp_max_list"].append(round(oM, 4))

            # Remove 'removed' from survivors
            survivors = [s for s in survivors if s["name"] != removed["name"]]

            log(f"[DEDUP] keep={kept['name']} (len={kept['length']}) "
                f"remove={removed['name']} (len={removed['length']}) "
                f"ovlp_min={om:.4f} ovlp_max={oM:.4f}")
            n_merge += 1

    log(f"[INFO] Arms before: {n_initial}  after: {len(survivors)}  "
        f"removed: {n_initial - len(survivors)}  "
        f"(merge={n_merge} release={n_release})")
    return survivors


# ============================================================
# Output
# ============================================================
def write_output(path, kept_arms):
    """Write dedup BED with extended meta."""
    kept_arms_sorted = sorted(kept_arms, key=lambda a: (a["chrom"], a["start"], a["end"]))
    with open(path, "w") as f:
        for arm in kept_arms_sorted:
            meta_parts = [arm["name"]]
            # orig_members, ovlp_min, ovlp_max (same order)
            meta_parts.append(f"orig_members={','.join(arm['orig_members'])}")
            meta_parts.append(f"ovlp_min={','.join(f'{x:.4f}' for x in arm['ovlp_min_list'])}")
            meta_parts.append(f"ovlp_max={','.join(f'{x:.4f}' for x in arm['ovlp_max_list'])}")
            # Preserve existing meta (nest, div, kprop, eident)
            for k in ("nest", "div", "kprop", "eident"):
                if k in arm["meta"]:
                    meta_parts.append(f"{k}={arm['meta'][k]}")
            f.write(f"{arm['chrom']}\t{arm['start']}\t{arm['end']}\t{';'.join(meta_parts)}\n")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Deduplicate grouped.bed by genomic overlap (pairwise sequential)")
    parser.add_argument("--bed", required=True, help="Input grouped.bed")
    parser.add_argument("--output", required=True, help="Output dedup BED")
    parser.add_argument("--overlap_threshold", type=float, default=0.5,
                        help="overlap / min_len threshold [%(default)s]")
    parser.add_argument("--log_file", type=str, default=None,
                        help="Log output file (default: stderr)")
    args = parser.parse_args()

    logf = open(args.log_file, "w") if args.log_file else sys.stderr
    def log(msg):
        print(msg, file=logf, flush=True)

    log(f"[INFO] Input: {args.bed}")
    log(f"[INFO] Output: {args.output}")
    log(f"[INFO] Threshold (overlap/min_len): {args.overlap_threshold}")

    arms = load_bed(args.bed)
    log(f"[INFO] Loaded {len(arms)} arm records")

    kept_arms = dedup(arms, args.overlap_threshold, log)
    write_output(args.output, kept_arms)

    log(f"[DONE] Wrote {args.output}")
    if args.log_file and logf is not sys.stderr:
        logf.close()


if __name__ == "__main__":
    main()
