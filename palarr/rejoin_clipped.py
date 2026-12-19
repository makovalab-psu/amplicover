#!/usr/bin/env python3
"""
rejoin_clipped.py — Merge clipped regions with adjacent palindrome tracks via slope validation.

For each clipped region (from inner_pal_segment.sh), iteratively tests rightward adjacent
pal tracks for slope consistency using k-mer distance signal. Merges if proportion of
positions matching predicted slope exceeds threshold.

Usage:
  python3 rejoin_clipped.py \
    --clipped clipped.bed \
    --pal_tracks pal.bed \
    --signal kmer_dist.bedGraph \
    --output merged.bed \
    --direction F \
    [--slope 2.0] [--slope_tol 1.5] \
    [--min_proportion 0.2] [--check_len 1000] \
    [--extend_ratio 1.2]
"""

import argparse
import os
import subprocess
import sys

import pysam


def load_bed(path):
    """Load BED file. Returns list of (chrom, start, end, label, ...)."""
    records = []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.strip().split("\t")
            if len(fields) < 4:
                continue
            records.append({
                "chrom": fields[0],
                "start": int(fields[1]),
                "end": int(fields[2]),
                "label": fields[3],
                "extra": fields[4:],
            })
    return records

''' 20260517
def ensure_tabix(path):
    """Ensure bgzipped + tabix-indexed version exists. Regenerates if source is newer."""
    gz_path = path + ".gz"
    tbi_path = gz_path + ".tbi"
    src_mtime = os.path.getmtime(path) if os.path.isfile(path) else 0
    gz_mtime = os.path.getmtime(gz_path) if os.path.isfile(gz_path) else 0
    if not os.path.isfile(gz_path) or src_mtime > gz_mtime:
        print(f"[INFO] bgzip: {path} -> {gz_path}", file=sys.stderr)
        with open(gz_path, "wb") as f:
            subprocess.run(["bgzip", "-c", path], stdout=f, check=True)
    tbi_mtime = os.path.getmtime(tbi_path) if os.path.isfile(tbi_path) else 0
    gz_mtime = os.path.getmtime(gz_path)  # refresh after possible rebuild
    if not os.path.isfile(tbi_path) or gz_mtime > tbi_mtime:
        print(f"[INFO] tabix: {gz_path}", file=sys.stderr)
        subprocess.run(["tabix", "-p", "bed", gz_path], check=True)
    return gz_path
'''
'''
def ensure_tabix(path):
    """Always rebuild bgzipped + tabix-indexed version (no cache)."""
    gz_path = path + ".gz"
    tbi_path = gz_path + ".tbi"
    for p in (gz_path, tbi_path):
        if os.path.isfile(p):
            os.remove(p)
    print(f"[INFO] bgzip: {path} -> {gz_path}", file=sys.stderr)
    with open(gz_path, "wb") as f:
        subprocess.run(["bgzip", "-c", path], stdout=f, check=True)
    print(f"[INFO] tabix: {gz_path}", file=sys.stderr)
    subprocess.run(["tabix", "-p", "bed", gz_path], check=True)
    return gz_path
'''

def ensure_tabix(path):
    """Cache bgzipped + tabix-indexed version. Uses tmp+mv to prevent corrupt files."""
    gz_path = path + ".gz"
    tbi_path = gz_path + ".tbi"
    if os.path.isfile(gz_path) and os.path.isfile(tbi_path):
        return gz_path
    tmp_gz = gz_path + ".tmp"
    print(f"[INFO] bgzip: {path} -> {gz_path}", file=sys.stderr)
    with open(tmp_gz, "wb") as f:
        subprocess.run(["bgzip", "-c", path], stdout=f, check=True)
    os.rename(tmp_gz, gz_path)
    print(f"[INFO] tabix: {gz_path}", file=sys.stderr)
    subprocess.run(["tabix", "-p", "bed", gz_path], check=True)
    return gz_path


def load_bedgraph_region(tbx, chrom, start, end, is_R=False, max_pos=0):
    """Fetch bedGraph signal for a region via tabix. Returns list of (pos, dist).
    For R direction: unflip coords for fetch, flip fetched positions."""
    if is_R:
        # Unflip to original genomic coords for tabix
        orig_start = max_pos - end
        orig_end = max_pos - start
        data = []
        try:
            for row in tbx.fetch(chrom, orig_start, orig_end):
                fields = row.split("\t")
                orig_pos = int(fields[1])
                flipped_pos = max_pos - orig_pos
                data.append((flipped_pos, int(float(fields[3]))))
        except ValueError:
            pass
        # Reverse so positions are ascending in flipped space
        data.sort(key=lambda x: x[0])
        return data
    else:
        data = []
        try:
            for row in tbx.fetch(chrom, start, end):
                fields = row.split("\t")
                data.append((int(fields[1]), int(float(fields[3]))))
        except ValueError:
            pass
        return data


def check_slope(signal, ref_pos, ref_dist, slope, slope_tol):
    """Check proportion of positions matching expected slope from reference point.
    
    Same paradigm as kmer_state_machine secondary slope:
    observed_slope = (dist - ref_dist) / (pos - ref_pos)
    Match if |observed_slope - expected_slope| <= slope_tol
    
    Returns proportion of matching positions.
    """
    if not signal:
        return 0.0
    match = 0
    total = 0
    for pos, dist in signal:
        dp = pos - ref_pos
        if dp == 0:
            continue
        observed_slope = (dist - ref_dist) / dp
        total += 1
        if abs(observed_slope - slope) <= slope_tol:
            match += 1
    if total == 0:
        return 0.0
    return match / total


def main():
    parser = argparse.ArgumentParser(
        description="Merge clipped regions with adjacent pal tracks via slope validation")

    parser.add_argument("--clipped", required=True, help="Clipped regions BED (from inner_pal_segment)")
    parser.add_argument("--pal_tracks", required=True, help="Pal tracks BED (from state machine)")
    parser.add_argument("--signal", required=True, help="K-mer distance bedGraph")
    parser.add_argument("--output", required=True, help="Output merged BED")
    parser.add_argument("--direction", required=True, choices=["F", "R"],
                        help="F: search rightward. R: flip coords, search as F, flip back")
    parser.add_argument("--slope", type=float, default=2.0, help="Expected slope [%(default)s]")
    parser.add_argument("--slope_tol", type=float, default=0.5, help="Slope tolerance [%(default)s]")
    parser.add_argument("--min_proportion", type=float, default=0.2,
                        help="Min proportion of positions matching slope [%(default)s]")
    parser.add_argument("--check_len", type=int, default=1000,
                        help="bp to check at adjacent track start [%(default)s]")
    parser.add_argument("--extend_ratio", type=float, default=1.2,
                        help="Max extend range as ratio of cleaned size [%(default)s]")

    args = parser.parse_args()

    # Load inputs
    clipped_records = [r for r in load_bed(args.clipped) if r["label"] == "clipped"]
    cleaned_records = [r for r in load_bed(args.clipped) if r["label"] == "cleaned"]
    pal_tracks = load_bed(args.pal_tracks)

    if not clipped_records:
        print("[WARN] No clipped regions found", file=sys.stderr)
        sys.exit(0)

    # Init tabix
    gz_path = ensure_tabix(args.signal)
    tbx = pysam.TabixFile(gz_path)

    # Sort pal tracks by start
    pal_tracks.sort(key=lambda x: x["start"])

    # R direction: flip all coordinates, run as F, flip back
    is_R = args.direction == "R"
    max_pos = 0
    if is_R:
        # Determine max_pos from all coordinates
        all_coords = ([r["start"] for r in clipped_records] +
                      [r["end"] for r in clipped_records] +
                      [r["start"] for r in cleaned_records] +
                      [r["end"] for r in cleaned_records] +
                      [r["start"] for r in pal_tracks] +
                      [r["end"] for r in pal_tracks])
        max_pos = max(all_coords)
        print(f"[INFO] R direction: flipping coords (max_pos={max_pos})", file=sys.stderr)

        # Flip clipped
        for r in clipped_records:
            old_s, old_e = r["start"], r["end"]
            r["start"] = max_pos - old_e
            r["end"] = max_pos - old_s

        # Flip cleaned
        for r in cleaned_records:
            old_s, old_e = r["start"], r["end"]
            r["start"] = max_pos - old_e
            r["end"] = max_pos - old_s

        # Flip pal tracks
        for r in pal_tracks:
            old_s, old_e = r["start"], r["end"]
            r["start"] = max_pos - old_e
            r["end"] = max_pos - old_s

        # Re-sort after flip
        pal_tracks.sort(key=lambda x: x["start"])

    results = []

    for ci, clipped in enumerate(clipped_records):
        chrom = clipped["chrom"]
        clip_start = clipped["start"]
        clip_end = clipped["end"]

        # Find corresponding cleaned region (file has exactly 1 cleaned + 1 clipped)
        cleaned_end = 0
        cleaned_size = 0
        for cr in cleaned_records:
            if cr["chrom"] == chrom and cr["end"] <= clip_start:
                cleaned_end = cr["end"]
                cleaned_size = cr["end"] - cr["start"]
                break

        max_extend = clip_start + int((clip_end - clip_start) * args.extend_ratio)
        current_end = clip_end
        merged = False
        consumed_coords = []

        print(f"\n[CLIPPED {ci}] chrom={chrom} start={clip_start} end={clip_end} "
              f"clipped_size={clip_end - clip_start} max_extend={max_extend}", file=sys.stderr)

        # List rightward candidates within range
        candidates = [pt for pt in pal_tracks
                       if pt["chrom"] == chrom and pt["end"] > current_end and pt["start"] > clip_start
                       and pt["start"] <= max_extend]
        print(f"  [CANDIDATES] {len(candidates)} rightward pal tracks in range:", file=sys.stderr)
        for j, cand in enumerate(candidates):
            dist_from_clip = cand["start"] - clip_start
            print(f"    [{j}] {cand['start']}-{cand['end']} label={cand['label']} "
                  f"size={cand['end']-cand['start']} dist_from_clip={dist_from_clip}",
                  file=sys.stderr)

        # Reference point: clipped_start, dist = spacer from meta col
        ref_pos = clip_start
        # Spacer stored as last element in extra (from inner_pal_segment)
        try:
            ref_dist = int(clipped["extra"][-1])
        except (IndexError, ValueError):
            ref_dist = 0
        if ref_dist <= 0:
            print(f"[WARN] Invalid spacer from meta: ref_dist={ref_dist}", file=sys.stderr)
            results.append({
                "chrom": chrom, "start": clip_start, "end": clip_end,
                "label": "clipped", "extra": clipped["extra"],
                "consumed": [],
            })
            continue

        print(f"  [REF] pos={ref_pos} dist={ref_dist} (spacer={ref_dist}bp)", file=sys.stderr)
        for j, cand in enumerate(candidates):
            expected_dist = ref_dist + args.slope * (cand["start"] - ref_pos)
            print(f"    candidate[{j}] start={cand['start']} expected_dist={expected_dist:.0f}", file=sys.stderr)

        # Iterative rightward merge
        merge_round = 0
        skipped = set()
        while True:
            # Find nearest pal track extending beyond current_end
            # (allows overlap: track.start < current_end but track.end > current_end)
            next_track = None
            next_idx = None
            for pi, pt in enumerate(pal_tracks):
                if pi in skipped:
                    continue
                if pt["chrom"] != chrom:
                    continue
                if pt["end"] > current_end and pt["start"] > clip_start:
                    next_track = pt
                    next_idx = pi
                    break

            if next_track is None:
                print(f"  [STOP] No more pal tracks rightward", file=sys.stderr)
                break

            if next_track["start"] > max_extend:
                print(f"  [STOP] next_track start={next_track['start']} > max_extend={max_extend}", file=sys.stderr)
                break

            merge_round += 1
            # Check slope at next track's start (check_len bp)
            check_start = next_track["start"]
            check_end = min(next_track["end"], check_start + args.check_len)
            signal = load_bedgraph_region(tbx, chrom, check_start, check_end, is_R, max_pos)

            proportion = check_slope(signal, ref_pos, ref_dist, args.slope, args.slope_tol)

            print(f"  [ROUND {merge_round}] track={check_start}-{next_track['end']} "
                  f"label={next_track['label']} gap={next_track['start']-current_end}bp "
                  f"signal_pts={len(signal)} proportion={proportion:.4f} threshold={args.min_proportion} "
                  f"expected_dist_at_start={ref_dist + args.slope * (check_start - ref_pos):.0f}",
                  file=sys.stderr)

            # Log sample of start-based slope
            n_sample = min(5, len(signal))
            for k in range(n_sample):
                pos, dist = signal[k]
                dp = pos - ref_pos
                if dp == 0:
                    continue
                obs_slope = (dist - ref_dist) / dp
                expected = ref_dist + args.slope * dp
                hit = "OK" if abs(obs_slope - args.slope) <= args.slope_tol else "MISS"
                print(f"    pos={pos} obs_dist={dist} exp_dist={expected:.0f} diff={dist-expected:.0f} "
                      f"obs_slope={obs_slope:.4f} exp_slope={args.slope} tol={args.slope_tol} {hit}",
                      file=sys.stderr)
            if len(signal) > n_sample:
                print(f"    ... ({len(signal) - n_sample} more positions)", file=sys.stderr)

            if proportion >= args.min_proportion:
                consumed_coords.append((next_track["start"], next_track["end"]))
                current_end = next_track["end"]
                merged = True
                print(f"  [MERGE] PASS -> extended to {current_end}", file=sys.stderr)
            else:
                skipped.add(next_idx)
                print(f"  [DROP] FAIL proportion={proportion:.4f} < {args.min_proportion}", file=sys.stderr)
                continue

        if merged:
            results.append({
                "chrom": chrom, "start": clip_start, "end": current_end,
                "label": "merged", "extra": clipped["extra"],
                "consumed": consumed_coords,
            })
            print(f"[RESULT] clipped {clip_start} merged to {current_end}", file=sys.stderr)
        else:
            results.append({
                "chrom": chrom, "start": clip_start, "end": clip_end,
                "label": "clipped", "extra": clipped["extra"],
                "consumed": [],
            })
            print(f"[RESULT] clipped {clip_start} no merge", file=sys.stderr)

    # R direction: flip results back to original coords
    if is_R:
        for r in results:
            old_s, old_e = r["start"], r["end"]
            r["start"] = max_pos - old_e
            r["end"] = max_pos - old_s
            r["consumed"] = [(max_pos - e, max_pos - s) for s, e in r["consumed"]]

    # Write output
    with open(args.output, "w") as out:
        for r in results:
            extra = "\t".join(r["extra"]) if r["extra"] else ""
            consumed_str = ",".join(f"{s}-{e}" for s, e in r["consumed"]) if r["consumed"] else "."
            parts = [r["chrom"], str(r["start"]), str(r["end"]), r["label"]]
            if extra:
                parts.append(extra)
            parts.append(consumed_str)
            out.write("\t".join(parts) + "\n")

    print(f"[INFO] Done: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
