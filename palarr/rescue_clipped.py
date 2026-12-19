#!/usr/bin/env python3
"""
rescue_clipped.py — Rescue counterpart arms for clipped palindrome tracks.

For each clipped track, uses spacer (from inner_pal_segment) to estimate
counterpart location, checks for existing opposite-direction track overlap,
and if absent, aligns clip to the target window via minimap2. The palindrome                                                           
partner is recovered from the - strand (RC) blocks: query coverage (all -                                                              
blocks) gates real-vs-noise, boundary = bounding span of blocks >= min_block. 

Usage:
  python3 rescue_clipped.py \
    --bed refined.bed \
    --ref genome.fa \
    --output rescued.bed \
    [--min_qcov 0.5] [--min_block 10000] [--overlap_min 0.7] \
    [--rescue_buffer 0.25] \
    [--log_file rescue.log]
"""

import argparse
import os
import subprocess
import sys
import tempfile


# ============================================================
# Helpers
# ============================================================
_COMP = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(seq):
    """Reverse complement."""
    return seq.translate(_COMP)[::-1]


def extract_seq(ref_path, chrom, start, end):
    """Extract sequence from reference FASTA via samtools faidx. 0-based half-open."""
    region = f"{chrom}:{start+1}-{end}"
    result = subprocess.run(f"samtools faidx {ref_path} '{region}'",
                            shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"samtools faidx failed for {region}: {result.stderr.strip()}")
    lines = result.stdout.strip().split("\n")
    return "".join(lines[1:]).upper()


def overlap_bp(s1, e1, s2, e2):
    """Overlap in bp between two intervals."""
    o = min(e1, e2) - max(s1, s2)
    return max(0, o)


# ============================================================
# BED I/O
# ============================================================
def load_refined_bed(path):
    """Load refined.bed. Returns list of dicts."""
    records = []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.strip().split("\t")
            if not fields or fields == [""]:
                continue
            records.append({
                "chrom": fields[0],
                "start": int(fields[1]),
                "end": int(fields[2]),
                "state": fields[3],
                "label": fields[4] if len(fields) > 4 else ".",
                "extra": fields[4:],
                "raw": line.strip(),
            })
    return records


def get_spacer(record):
    """Extract spacer from extra fields (col11 = extra[6]). Returns int or None."""
    try:
        val = record["extra"][6]
        if val == ".":
            return None
        return int(val)
    except (IndexError, ValueError):
        return None


def write_output(path, records, rescued, to_remove):
    """Write sorted output: original records (minus to_remove) + rescued tracks."""
    lines = []
    for r in records:
        if (r["chrom"], r["start"], r["end"]) in to_remove:
            continue
        lines.append((r["start"], r["raw"]))
    for r in rescued:
        line = (f"{r['chrom']}\t{r['start']}\t{r['end']}\t{r['state']}\t"
                f"{r['label']}\t.\t.\t.\t.\t.\t.\t"
                f"rescued_from={r['source']};gcidt={r['gcidt']};qcov={r['qcov']}")
        lines.append((r["start"], line))
    lines.sort(key=lambda x: x[0])
    with open(path, "w") as out:
        for _, line in lines:
            out.write(line + "\n")


# ============================================================
# Rescue logic
# ============================================================
def compute_target_region(clip_start, clip_end, direction, spacer, rescue_buffer):
    """Compute counterpart target region from clipped track coordinates.
    Returns (anchor, target_start, target_end)."""
    clipped_size = clip_end - clip_start
    buffer = int(clipped_size * rescue_buffer)
    if direction == "pal_F":
        anchor = clip_start - spacer
        target_end = anchor + buffer
        target_start = anchor - clipped_size - buffer
        target_end = min(target_end, clip_start)
    else:
        anchor = clip_end + spacer
        target_start = anchor - buffer
        target_end = anchor + clipped_size + buffer
        target_start = max(target_start, clip_end)
    target_start = max(0, target_start)
    return anchor, target_start, target_end


def check_existing_overlap(chrom, target_start, target_end, clipped_size,
                           opposite_tracks, overlap_min):
    """Check if opposite-direction tracks already cover target region.
    Returns best overlap fraction."""
    best_frac = 0
    for ot in opposite_tracks:
        if ot["chrom"] != chrom:
            continue
        ovlp = overlap_bp(target_start, target_end, ot["start"], ot["end"])
        frac = ovlp / clipped_size
        if frac > best_frac:
            best_frac = frac
    return best_frac

def align_rescue(ref_path, chrom, clip_start, clip_end, target_start, target_end, min_block):
    """Align clip to target window via minimap2; recover the - strand (palindrome
    RC) partner. Coverage gate uses ALL - blocks (merged query); boundary uses
    only blocks >= min_block.
    Returns (genomic_start, genomic_end, gcidt, qcov) or None if no - partner."""
    clip_seq = extract_seq(ref_path, chrom, clip_start, clip_end)
    target_seq = extract_seq(ref_path, chrom, target_start, target_end)
    if not clip_seq:
        raise RuntimeError(f"empty clip sequence: {chrom}:{clip_start}-{clip_end}")
    if not target_seq:
        raise RuntimeError(f"empty target sequence: {chrom}:{target_start}-{target_end}")
    clip_len = clip_end - clip_start
    with tempfile.TemporaryDirectory() as td:                                                                                         
        qf = os.path.join(td, "clip.fa")                                                                                              
        tf = os.path.join(td, "win.fa")                                                                                               
        with open(qf, "w") as o:                                                                                                      
            o.write(f">clip\n{clip_seq}\n")                                                                                           
        with open(tf, "w") as o:                                                                                                      
            o.write(f">win\n{target_seq}\n")                                                                                          
        r_val = min(5000, len(target_seq))   # NUM1 must not exceed NUM2 (window len)
        cmd = f"minimap2 -DP -k15 -w8 -r{r_val},{len(target_seq)} -c {tf} {qf}"
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)                                                         
        if res.returncode != 0:                                                                                                       
            raise RuntimeError(f"minimap2 failed: {res.stderr.strip()}")                                                              
        paf = res.stdout   

    # - strand blocks only (palindrome partner = RC) 
    minus = []
    for line in paf.splitlines():
        f = line.split("\t")
        if f[4] != "-":
            continue
        qs, qe, ts, te = int(f[2]), int(f[3]), int(f[7]), int(f[8])
        de = None
        for t in f[12:]:
            if t.startswith("de:f:"):
                de = float(t[5:]); break
        if de is None:
            raise RuntimeError(f"minimap2 PAF line lacks de:f: tag: {line}")
        minus.append((qs, qe, ts, te, 1.0 - de))
    if not minus:
        return None    # no - partner in window: legitimate skip (clip stays clipped)

    # coverage: ALL - blocks, merged query intervals / clip_len (no filter here)                                                      
    def merged(intervals):                                                                                                            
        intervals = sorted(intervals)                                                                                                 
        total = 0                                                                                                                     
        cur_end = -1                                                                                                                  
        for a, b in intervals:                                                                                                        
            if a > cur_end:                                                                                                           
                total += b - a                                                                                                      
                cur_end = b                                                                                                           
            elif b > cur_end:                                                                                                         
                total += b - cur_end                                                                                                  
                cur_end = b                                                                                                           
        return total                                                                                                                  
    aln_bp = sum(m[1] - m[0] for m in minus)                                                                                          
    qcov = merged([(m[0], m[1]) for m in minus]) / clip_len                                                                           
    gcidt = sum(m[4] * (m[1] - m[0]) for m in minus) / aln_bp  
    # boundary: only blocks >= min_block. If none, a small pal is indistinguishable 
    # from a TE / tandem repeat (insufficient info) -> skip (clip stays clipped).
    big = [m for m in minus if (m[1] - m[0]) >= min_block]                                                                            
    if not big:    
        return None
    tstart = min(m[2] for m in big)                                                                                                   
    tend = max(m[3] for m in big)

    return (target_start + tstart, target_start + tend, gcidt, qcov)


def find_dedup_targets(chrom, hit_start, hit_end, opposite_tracks, dedup_overlap):
    """Return set of (chrom, start, end) of opposite tracks whose fraction
    within rescue hit region is >= dedup_overlap. Analyzes each opposite
    track independently."""
    to_remove = set()
    for ot in opposite_tracks:
        if ot["chrom"] != chrom:
            continue
        ot_len = ot["end"] - ot["start"]
        ovlp = overlap_bp(hit_start, hit_end, ot["start"], ot["end"])
        frac_in_rescue = ovlp / ot_len
        if frac_in_rescue >= dedup_overlap:
            to_remove.add((ot["chrom"], ot["start"], ot["end"]))
    return to_remove


def rescue_clipped_tracks(records, ref_path, min_qcov, overlap_min,
                          rescue_buffer, dedup_overlap, min_block, log):
    """Run rescue on all clipped/merged tracks.
    Returns (rescued list, to_remove set)."""
    clipped = [r for r in records if r["label"] in ("clipped", "merged")]
    pal_f = [r for r in records if r["state"] == "pal_F"]
    pal_r = [r for r in records if r["state"] == "pal_R"]

    log(f"[INPUT] total={len(records)} clipped={len(clipped)} pal_F={len(pal_f)} pal_R={len(pal_r)}")

    rescued = []
    to_remove = set()

    for ci, clip in enumerate(clipped):
        spacer = get_spacer(clip)
        if spacer is None:
            raise RuntimeError(f"missing spacer for clipped/merged track: "
                               f"{clip['chrom']}:{clip['start']}-{clip['end']} {clip['state']}")
        if spacer < 0:
            raise RuntimeError(f"negative spacer={spacer} for "
                               f"{clip['chrom']}:{clip['start']}-{clip['end']} {clip['state']}")

        chrom = clip["chrom"]
        clip_start = clip["start"]
        clip_end = clip["end"]
        clipped_size = clip_end - clip_start
        direction = clip["state"]

        log(f"\n[CLIP {ci}] {clip['chrom']}:{clip_start}-{clip_end} {direction} "
            f"size={clipped_size} spacer={spacer}")

        # 1. Compute target region
        anchor, target_start, target_end = compute_target_region(
            clip_start, clip_end, direction, spacer, rescue_buffer)

        opposite_tracks = pal_r if direction == "pal_F" else pal_f
        rescue_state = "pal_R" if direction == "pal_F" else "pal_F"

        log(f"  [TARGET] anchor={anchor} target={target_start}-{target_end}")

        # 2. Check existing overlap
        best_frac = check_existing_overlap(
            chrom, target_start, target_end, clipped_size, opposite_tracks, overlap_min)

        if best_frac >= overlap_min:
            log(f"  [SKIP] existing {rescue_state} overlap={best_frac:.3f} >= {overlap_min}")
            continue

        log(f"  [CHECK] best existing overlap={best_frac:.3f} < {overlap_min} -> align")

        # 3. Align (minimap2, - strand partner)                                                                                       
        hit = align_rescue(ref_path, chrom, clip_start, clip_end,                                                                     
                           target_start, target_end, min_block)                                                                       
        if hit is None:                                                                                                               
            log(f"  [SKIP] no - strand homolog in window")                                                                            
            continue                                                                                                                  
        genomic_hit_start, genomic_hit_end, gcidt, qcov = hit 

        log(f"  [ALIGN] gcidt={gcidt:.4f} qcov={qcov:.4f} "  
            f"genomic={genomic_hit_start}-{genomic_hit_end}")

        if qcov < min_qcov:
            log(f"  [SKIP] qcov={qcov:.4f} < {min_qcov}")
            continue

        log(f"  [RESCUE] {rescue_state} {chrom}:{genomic_hit_start}-{genomic_hit_end} "
            f"gcidt={gcidt:.4f} qcov={qcov:.4f}")

        rescued.append({
            "chrom": chrom,
            "start": genomic_hit_start,
            "end": genomic_hit_end,
            "state": rescue_state,
            "label": "rescued",
            "gcidt": f"{gcidt:.4f}",
            "qcov": f"{qcov:.4f}",
            "source": f"{clip_start}-{clip_end}",
        })

        # 4. Dedup: find existing opposite tracks mostly within rescue hit
        dedup_here = find_dedup_targets(
            chrom, genomic_hit_start, genomic_hit_end, opposite_tracks, dedup_overlap)
        for key in dedup_here:
            if key not in to_remove:
                log(f"  [DEDUP] remove {rescue_state} {key[0]}:{key[1]}-{key[2]}")
                to_remove.add(key)

    log(f"\n[SUMMARY] clipped={len(clipped)} rescued={len(rescued)} removed={len(to_remove)}")
    return rescued, to_remove


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Rescue counterpart arms for clipped palindrome tracks")
    parser.add_argument("--bed", required=True, help="Refined BED (from run_inner_rejoin)")
    parser.add_argument("--ref", required=True, help="Indexed reference FASTA")
    parser.add_argument("--output", required=True, help="Output BED (refined + rescued)")
    parser.add_argument("--min_qcov", type=float, default=0.5,                                                                        
            help="Min query coverage (- strand) for rescue [%(default)s]")                                                
    parser.add_argument("--min_block", type=int, default=10000,                                                                       
            help="Min - strand block size (bp) for boundary [%(default)s]")
    parser.add_argument("--overlap_min", type=float, default=0.7,
                        help="Min overlap fraction of existing opposite track to skip rescue [%(default)s]")
    parser.add_argument("--dedup_overlap", type=float, default=0.5,
                        help="Remove existing opposite track if this fraction of it lies within rescue hit [%(default)s]")
    parser.add_argument("--rescue_buffer", type=float, default=0.25,
                        help="Buffer as fraction of clipped size [%(default)s]")
    parser.add_argument("--log_file", type=str, default=None,
                        help="Log output file (default: stderr)")
    args = parser.parse_args()

    # Setup logging
    logf = open(args.log_file, "w") if args.log_file else sys.stderr
    def log(msg):
        print(msg, file=logf, flush=True)

    # Load
    records = load_refined_bed(args.bed)
    if not records:
        sys.exit("[FATAL] No records loaded")

    # Rescue
    rescued, to_remove = rescue_clipped_tracks(
        records, args.ref, args.min_qcov, args.overlap_min,
        args.rescue_buffer, args.dedup_overlap, args.min_block, log)

    # Write sorted output
    write_output(args.output, records, rescued, to_remove)

    log(f"[DONE] {args.output}: {len(records)} original - {len(to_remove)} removed + {len(rescued)} rescued")

    if args.log_file and logf is not sys.stderr:
        logf.close()


if __name__ == "__main__":
    main()
