#!/usr/bin/env python3
"""
run_inner_rejoin.py — Wrapper: run inner_pal_segment + rejoin_clipped for all pal tracks.

Pipeline:
  1. Load kmer_state_machine BED → separate pal_F, pal_R, amp_F, amp_R
  2. For each direction (F then R), for each pal track (sorted by start):
     a. inner_pal_segment → cleaned/clipped split
     b. If clipped exists: rejoin_clipped → merge with adjacent same-direction pal tracks
     c. Mark consumed tracks (absorbed by merge)
     d. Relabel → pal_F/pal_R with original label + metadata in col5+
  3. Combine processed pal + original amp → output BED

Output columns:
  col1  chrom
  col2  start
  col3  end
  col4  pal_F / pal_R / amp_F / amp_R
  col5  original_label (original / cleaned / merged / clipped)
  col6  strategy (single / chain / .)
  col7  nfrags (int / .)
  col8  spanning (float / .)
  col9  identity (float / .)
  col10 aln_cov (float / .)
  col11 spacer (int / .)
  col12 consumed_tracks (comma-separated start-end / .)

Usage:
  python3 run_inner_rejoin.py \\
    --bed sm.bed --ref genome.fa \\
    --signal_f F.bedGraph --signal_r R.bedGraph \\
    --output refined.bed \\
    [--workdir inner_rejoin_tmp] [--log_file run.log] \\
    [inner_pal_segment params] [rejoin_clipped params]
"""

import argparse
import os
import subprocess
import sys


# ============================================================
# BED I/O
# ============================================================
def load_sm_bed(path):
    """Load kmer_state_machine BED. Returns list of dicts."""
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
                "state": fields[3],
            })
    return records


def load_result_bed(path):
    """Load inner_pal_segment or rejoin_clipped output BED."""
    records = []
    if not os.path.isfile(path):
        return records
    with open(path) as f:
        for line in f:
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


def write_pal_tracks_bed(path, tracks):
    """Write filtered pal tracks BED for rejoin_clipped --pal_tracks."""
    with open(path, "w") as f:
        for t in tracks:
            f.write(f"{t['chrom']}\t{t['start']}\t{t['end']}\t{t['state']}\n")


# ============================================================
# Subprocess runner
# ============================================================
def run_cmd(cmd, desc, log):
    """Run shell command, capture stdout/stderr, relay to log. Fail fast."""
    log(f"[CMD] {desc}")
    log(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.stdout.strip():
        for line in result.stdout.strip().split("\n"):
            log(f"  [STDOUT] {line}")
    if result.stderr.strip():
        for line in result.stderr.strip().split("\n"):
            log(f"  [STDERR] {line}")
    if result.returncode != 0:
        raise RuntimeError(f"[FATAL] {desc} failed (rc={result.returncode})\n{result.stderr}")
    return result


# ============================================================
# Consumed parsing (from rejoin output last column)
# ============================================================
def parse_consumed_col(extra):
    """Parse consumed tracks from rejoin output's last column.
    extra: list of fields from col5+, last element is consumed string.
    Returns: (extra_without_consumed, list of (start, end) tuples)."""
    if not extra:
        return [], []
    consumed_str = extra[-1]
    meta = extra[:-1]
    if consumed_str == ".":
        return meta, []
    consumed = []
    for token in consumed_str.split(","):
        s, e = token.split("-")
        consumed.append((int(s), int(e)))
    return meta, consumed


# ============================================================
# Output formatting
# ============================================================
EMPTY_META = [".", ".", ".", ".", ".", "."]  # strategy, nfrags, spanning, identity, aln_cov, spacer


def format_output_line(chrom, start, end, state, original_label, extra, consumed_str="."):
    """Format one output BED line."""
    meta = extra if extra else EMPTY_META
    meta_str = "\t".join(meta)
    return f"{chrom}\t{start}\t{end}\t{state}\t{original_label}\t{meta_str}\t{consumed_str}\n"


# ============================================================
# Process one direction
# ============================================================
def process_direction(direction, pal_tracks, signal_path, ref, workdir,
                      inner_params, rejoin_params, script_dir, log, min_pal_len=10000):
    """Process all pal tracks for one direction (F or R).
    Returns list of output record dicts."""
    results = []
    consumed = set()  # (start, end) tuples

    log(f"\n{'='*60}")
    log(f"[DIRECTION] {direction}: {len(pal_tracks)} pal tracks")
    log(f"{'='*60}")

    for ti, track in enumerate(pal_tracks):
        track_key = (track["start"], track["end"])

        # Skip consumed
        if track_key in consumed:
            log(f"\n[SKIP] pal_{direction} [{ti}] {track['chrom']}:{track['start']}-{track['end']} (consumed)")
            continue

        chrom = track["chrom"]
        start = track["start"]
        end = track["end"]

        # Skip too short
        if end - start < min_pal_len:
            log(f"\n[SKIP] pal_{direction} [{ti}] {chrom}:{start}-{end} len={end-start} < min_pal_len={min_pal_len}")
            continue

        region = f"{chrom}:{start}-{end}"
        name = f"{chrom}_{start}_{end}_{direction}"

        log(f"\n[TRACK {ti}] pal_{direction} {region} len={end - start}")

        # === Step A: inner_pal_segment ===
        inner_output = os.path.join(workdir, f"{name}.inner.bed")
        inner_log = os.path.join(workdir, f"{name}.inner.log")
        inner_script = os.path.join(script_dir, "inner_pal_segment.py")

        inner_cmd = (
            f"python3 {inner_script}"
            f" --ref {ref}"
            f" --region {region}"
            f" --output {inner_output}"
            f" --direction {direction}"
            f" --min_cov {inner_params['min_cov']}"
            f" --chain_tol {inner_params['chain_tol']}"
            f" --min_aln {inner_params['min_aln']}"
            f" --workdir {workdir}"
            f" --log_file {inner_log}"
        )

        run_cmd(inner_cmd, f"inner_pal_segment [{ti}] {name}", log)

        # Relay inner log
        if os.path.isfile(inner_log):
            with open(inner_log) as lf:
                for line in lf:
                    log(f"  [INNER] {line.rstrip()}")

        # Read inner result
        inner_records = load_result_bed(inner_output)

        if not inner_records:
            log(f"  [INNER] No crossing found -> keep original track")
            results.append(format_output_line(
                chrom, start, end, f"pal_{direction}", "original", EMPTY_META))
            continue

        cleaned = [r for r in inner_records if r["label"] == "cleaned"]
        clipped = [r for r in inner_records if r["label"] == "clipped"]

        log(f"  [INNER] cleaned={len(cleaned)} clipped={len(clipped)}")
        for r in inner_records:
            log(f"    {r['label']} {r['chrom']}:{r['start']}-{r['end']} extra=[{', '.join(r['extra'])}]")

        # Add cleaned record
        for cr in cleaned:
            results.append(format_output_line(
                cr["chrom"], cr["start"], cr["end"], f"pal_{direction}", "cleaned", cr["extra"]))

        if not clipped:
            log(f"  [INNER] No clipped region -> done")
            continue

        # === Step B: rejoin_clipped ===
        # Compute extend range for pre-filtering (direction-aware)
        clip_start = clipped[0]["start"]
        clip_end = clipped[0]["end"]
        clipped_size = clip_end - clip_start
        if direction == "F":
            max_extend = clip_start + int(clipped_size * rejoin_params["extend_ratio"])
            pal_filtered = [pt for pt in pal_tracks
                            if (pt["start"], pt["end"]) != track_key
                            and (pt["start"], pt["end"]) not in consumed
                            and pt["start"] <= max_extend
                            and pt["end"] > clip_end]
            log(f"  [REJOIN] candidate pal tracks: {len(pal_filtered)} (F, max_extend={max_extend})")
        else:
            min_extend = clip_end - int(clipped_size * rejoin_params["extend_ratio"])
            pal_filtered = [pt for pt in pal_tracks
                            if (pt["start"], pt["end"]) != track_key
                            and (pt["start"], pt["end"]) not in consumed
                            and pt["end"] >= min_extend
                            and pt["start"] < clip_start]
            log(f"  [REJOIN] candidate pal tracks: {len(pal_filtered)} (R, min_extend={min_extend})")
        pal_tracks_bed = os.path.join(workdir, f"{name}.pal_tracks.bed")
        write_pal_tracks_bed(pal_tracks_bed, pal_filtered)
        for pt in pal_filtered:
            log(f"    {pt['chrom']}:{pt['start']}-{pt['end']}")

        rejoin_output = os.path.join(workdir, f"{name}.rejoin.bed")
        rejoin_script = os.path.join(script_dir, "rejoin_clipped.py")

        rejoin_cmd = (
            f"python3 {rejoin_script}"
            f" --clipped {inner_output}"
            f" --pal_tracks {pal_tracks_bed}"
            f" --signal {signal_path}"
            f" --output {rejoin_output}"
            f" --direction {direction}"
            f" --slope {rejoin_params['slope']}"
            f" --slope_tol {rejoin_params['slope_tol']}"
            f" --min_proportion {rejoin_params['min_proportion']}"
            f" --check_len {rejoin_params['check_len']}"
            f" --extend_ratio {rejoin_params['extend_ratio']}"
        )

        run_cmd(rejoin_cmd, f"rejoin_clipped [{ti}] {name}", log)

        # Read rejoin result
        rejoin_records = load_result_bed(rejoin_output)

        if not rejoin_records:
            # rejoin produced nothing (e.g. no clipped in file) -> add original clipped
            log(f"  [REJOIN] No output -> keep clipped as-is")
            for cr in clipped:
                results.append(format_output_line(
                    cr["chrom"], cr["start"], cr["end"], f"pal_{direction}", "clipped", cr["extra"]))
            continue

        for rr in rejoin_records:
            # Parse consumed from rejoin output last column
            meta, consumed_list = parse_consumed_col(rr["extra"])
            if consumed_list:
                for ck in consumed_list:
                    consumed.add(ck)
                    log(f"    [CONSUMED] {chrom}:{ck[0]}-{ck[1]}")

            consumed_str = ",".join(f"{c[0]}-{c[1]}" for c in consumed_list) if consumed_list else "."

            log(f"  [REJOIN] {rr['label']} {rr['chrom']}:{rr['start']}-{rr['end']} consumed={consumed_str}")

            results.append(format_output_line(
                rr["chrom"], rr["start"], rr["end"], f"pal_{direction}",
                rr["label"], meta, consumed_str))

    return results


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Wrapper: inner_pal_segment + rejoin_clipped for all pal tracks")

    # Required
    parser.add_argument("--bed", required=True, help="Input BED from kmer_state_machine")
    parser.add_argument("--ref", required=True, help="Indexed reference FASTA")
    parser.add_argument("--signal_f", required=True, help="F direction bedGraph")
    parser.add_argument("--signal_r", required=True, help="R direction bedGraph")
    parser.add_argument("--output", required=True, help="Output BED")
    parser.add_argument("--workdir", type=str, default="inner_rejoin_tmp",
                        help="Working directory [%(default)s]")
    parser.add_argument("--log_file", type=str, default=None,
                        help="Log output file (default: stderr)")

    # inner_pal_segment params
    parser.add_argument("--min_cov", type=float, default=0.1,
                        help="inner: min alignment/query ratio [%(default)s]")
    parser.add_argument("--chain_tol", type=int, default=2000,
                        help="inner: chaining intercept tolerance [%(default)s]")
    parser.add_argument("--min_aln", type=int, default=1000,
                        help="inner: min alignment length [%(default)s]")

    # rejoin_clipped params
    parser.add_argument("--slope", type=float, default=2.0,
                        help="rejoin: expected slope [%(default)s]")
    parser.add_argument("--slope_tol", type=float, default=0.5,
                        help="rejoin: slope tolerance [%(default)s]")
    parser.add_argument("--min_proportion", type=float, default=0.2,
                        help="rejoin: min slope-match proportion [%(default)s]")
    parser.add_argument("--check_len", type=int, default=1000,
                        help="rejoin: bp to check at track start [%(default)s]")
    parser.add_argument("--extend_ratio", type=float, default=1.2,
                        help="rejoin: max extend as ratio of cleaned size [%(default)s]")
    parser.add_argument("--min_pal_len", type=int, default=10000,
                        help="Skip pal tracks shorter than this [%(default)s]")

    args = parser.parse_args()

    # Setup logging
    logf = open(args.log_file, "w") if args.log_file else sys.stderr
    def log(msg):
        print(msg, file=logf, flush=True)

    # Determine script directory (sibling scripts)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    os.makedirs(args.workdir, exist_ok=True)

    # Load input
    all_tracks = load_sm_bed(args.bed)
    if not all_tracks:
        sys.exit("[FATAL] No tracks loaded")

    pal_f = sorted([t for t in all_tracks if t["state"] == "pal_F"], key=lambda x: x["start"])
    pal_r = sorted([t for t in all_tracks if t["state"] == "pal_R"], key=lambda x: x["start"], reverse=True)
    amp_f = [t for t in all_tracks if t["state"] == "amp_F"]
    amp_r = [t for t in all_tracks if t["state"] == "amp_R"]

    log(f"[INPUT] {args.bed}")
    log(f"  pal_F={len(pal_f)} pal_R={len(pal_r)} amp_F={len(amp_f)} amp_R={len(amp_r)}")
    log(f"  total={len(all_tracks)}")
    for t in all_tracks:
        log(f"  {t['chrom']}:{t['start']}-{t['end']} {t['state']}")

    inner_params = {
        "min_cov": args.min_cov,
        "chain_tol": args.chain_tol,
        "min_aln": args.min_aln,
    }
    rejoin_params = {
        "slope": args.slope,
        "slope_tol": args.slope_tol,
        "min_proportion": args.min_proportion,
        "check_len": args.check_len,
        "extend_ratio": args.extend_ratio,
    }

    # Process F
    results_f = process_direction("F", pal_f, args.signal_f, args.ref, args.workdir,
                                  inner_params, rejoin_params, script_dir, log, args.min_pal_len)

    # Process R
    results_r = process_direction("R", pal_r, args.signal_r, args.ref, args.workdir,
                                  inner_params, rejoin_params, script_dir, log, args.min_pal_len)

    # Amp records (passthrough)
    results_amp = []
    for t in amp_f + amp_r:
        results_amp.append(format_output_line(
            t["chrom"], t["start"], t["end"], t["state"], "original", EMPTY_META))

    # Combine and sort
    all_results = results_f + results_r + results_amp
    # Sort by start coordinate (parse from formatted lines)
    all_results.sort(key=lambda line: int(line.split("\t")[1]))

    # Write output
    with open(args.output, "w") as out:
        for line in all_results:
            out.write(line)

    log(f"\n[DONE] {args.output}: {len(all_results)} records")

    if args.log_file and logf is not sys.stderr:
        logf.close()


if __name__ == "__main__":
    main()
