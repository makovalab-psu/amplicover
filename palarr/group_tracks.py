#!/usr/bin/env python3
"""
group_tracks.py — Group F/R palindrome and amplicon tracks into pairs/chains.

Uses k-mer distance (counterpart = pos - dist) to pair F/R tracks.
Outputs grouped BED and BEDPE.

Requires: numpy

Usage:
  python group_tracks.py \
    --bed sm_test.bed \
    --signal_f F.bedGraph \
    --signal_r R.bedGraph \
    --output grouped.bed \
    --output_bedpe grouped.bedpe \
    [--pal_overlap_min 0.5] \
    [--region chr:start-end]
"""

import argparse
import os
import re
import subprocess
import sys
import numpy as np
import edlib


def load_bed(path):
    """Load BED with state column (col4).
    Returns: [{"chrom": "chrY", "start": 100, "end": 500, "state": "pal_F"}, ...]
    Note: "divergence" key added later in main ("normal" or "erosed")."""
    tracks = []
    with open(path) as f:
        for line in f:
            fields = line.strip().split("\t")
            if len(fields) < 4:
                continue
            tracks.append({
                "chrom": fields[0],
                "start": int(fields[1]),
                "end": int(fields[2]),
                "state": fields[3],
            })
    return tracks


def load_bedgraph_arrays(path, chrom, start, end):
    """Load bedGraph for a region.
    Returns: (starts, dists) as numpy int64 arrays.
    starts: np.array([23000000, 23000001, ...])
    dists:  np.array([50000, 50002, ...])"""
    ss = []
    ds = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or line.startswith("track"):
                continue
            fields = line.strip().split("\t")
            if len(fields) < 4:
                continue
            c = fields[0]
            s = int(fields[1])
            if c != chrom:
                continue
            if s < start or s >= end:
                continue
            ss.append(s)
            ds.append(int(float(fields[3])))
    return np.array(ss, dtype=np.int64), np.array(ds, dtype=np.int64)


def extract_seq(ref_path, chrom, start, end):
    """Extract sequence from reference FASTA via samtools faidx."""
    region = f"{chrom}:{start+1}-{end}"
    result = subprocess.run(f"samtools faidx {ref_path} '{region}'",
                            shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"samtools faidx failed for {region}: {result.stderr.strip()}")
    lines = result.stdout.strip().split("\n")
    return "".join(lines[1:]).upper()


_COMP = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(seq):
    """Reverse complement."""
    return seq.translate(_COMP)[::-1]


def parse_edlib_cigar(cigar):
    """Parse edlib extended cigar, return (matches, mismatches, ins, dels)."""
    matches = 0
    mismatches = 0
    ins = 0
    dels = 0
    for m in re.finditer(r'(\d+)([=XID])', cigar):
        n = int(m.group(1))
        op = m.group(2)
        if op == '=':
            matches += n
        elif op == 'X':
            mismatches += n
        elif op == 'I':
            ins += n
        elif op == 'D':
            dels += n
    return matches, mismatches, ins, dels


def compute_edlib_div(seq1, seq2):
    """Compute divergence via edlib NW. Tries both orientations, returns best.
    Returns (divergence, identity, orientation)."""
    if not seq1 or not seq2:
        raise RuntimeError(f"Empty sequence: seq1={len(seq1) if seq1 else None} seq2={len(seq2) if seq2 else None}")

    # Forward
    r_fwd = edlib.align(seq1, seq2, mode="NW", task="path")
    if r_fwd["editDistance"] < 0:
        raise RuntimeError(f"edlib forward align failed: editDistance={r_fwd['editDistance']}")
    m_f, mm_f, i_f, d_f = parse_edlib_cigar(r_fwd["cigar"])
    aln_len_f = m_f + mm_f + i_f + d_f
    ident_f = m_f / aln_len_f if aln_len_f > 0 else 0

    # Revcomp
    r_rc = edlib.align(seq1, revcomp(seq2), mode="NW", task="path")
    if r_rc["editDistance"] < 0:
        raise RuntimeError(f"edlib revcomp align failed: editDistance={r_rc['editDistance']}")
    m_r, mm_r, i_r, d_r = parse_edlib_cigar(r_rc["cigar"])
    aln_len_r = m_r + mm_r + i_r + d_r
    ident_r = m_r / aln_len_r if aln_len_r > 0 else 0

    if ident_r >= ident_f:
        div = 1.0 - ident_r
        return div, ident_r, "revcomp"
    else:
        div = 1.0 - ident_f
        return div, ident_f, "forward"


def counterpart_range(track, starts_arr, dists_arr, direction=-1, log=None):
    """Calculate counterpart range from track start/end (single hop).
    track: {"start": 100, "end": 500, ...}
    starts_arr, dists_arr: numpy int64 arrays (from load_bedgraph_arrays)
    direction: -1 (F, pos-dist) or +1 (R, pos+dist)
    log: callable
    Returns: (cp_start, cp_end) tuple or None."""
    _log = log if log else lambda m: None
    s = track["start"]
    e = track["end"] - 1
    mask = (starts_arr >= s) & (starts_arr <= e) & (dists_arr != 0)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        _log(f"[CP_RANGE] track {s}-{e} -> None (no valid dist)")
        return None
    first = idx[0]
    last = idx[-1]
    cp_s = int(starts_arr[first]) + direction * int(dists_arr[first])
    cp_e = int(starts_arr[last]) + direction * int(dists_arr[last])
    result = (min(cp_s, cp_e), max(cp_s, cp_e))
    _log(f"[CP_RANGE] track {s}-{e} -> counterpart {result[0]}-{result[1]}")
    return result


def hop_reaches_target(pos, direction, starts_arr, dists_arr, base, target_start, target_end, log=None):
    """Multi-hop: follow pos -> pos+dist -> pos+dist+dist... until target reached or passed.
    pos: int (starting genomic position)
    direction: -1 or +1
    starts_arr, dists_arr: numpy int64 arrays (full loaded region)
    base: int (starts_arr[0], for index calculation: idx = pos - base)
    target_start, target_end: int
    log: callable
    Returns: True if any hop lands in target range."""
    _log = log if log else lambda m: None
    current = pos
    hop_n = 0
    while True:
        idx = current - base
        if idx < 0 or idx >= len(dists_arr):
            _log(f"[HOP] pos={pos} hop={hop_n} current={current} -> OUT OF BOUNDS")
            return False
        d = int(dists_arr[idx])
        if d == 0:
            _log(f"[HOP] pos={pos} hop={hop_n} current={current} dist=0 -> STOP")
            return False
        prev = current
        current = current + direction * d
        hop_n += 1
        if target_start <= current < target_end:
            _log(f"[HOP] pos={pos} hop={hop_n} {prev}->{current} dist={d} -> HIT target {target_start}-{target_end}")
            return True
        if direction == -1 and current < target_start:
            _log(f"[HOP] pos={pos} hop={hop_n} {prev}->{current} dist={d} -> PASSED target (left)")
            return False
        if direction == +1 and current >= target_end:
            _log(f"[HOP] pos={pos} hop={hop_n} {prev}->{current} dist={d} -> PASSED target (right)")
            return False
        _log(f"[HOP] pos={pos} hop={hop_n} {prev}->{current} dist={d} -> CONTINUE")


def kmer_overlap_ratio(track, starts_arr, dists_arr, target_start, target_end, direction, log=None):
    """K-mer level overlap: proportion of pos where counterpart falls in target.
    Single hop first (vectorized), then multi-hop for misses.
    track: {"start": 100, "end": 500, ...}
    starts_arr, dists_arr: numpy int64 arrays
    target_start, target_end: int (counterpart track's coordinates)
    direction: -1 (F→R, pos-dist) or +1 (R→F, pos+dist)
    log: callable
    Returns: float 0.0~1.0"""
    _log = log if log else lambda m: None
    mask = (starts_arr >= track["start"]) & (starts_arr < track["end"]) & (dists_arr != 0)
    s = starts_arr[mask]
    d = dists_arr[mask]
    cp = s + direction * d
    hit_mask = (cp >= target_start) & (cp < target_end)
    single_hit = int(np.sum(hit_mask))
    # Multi-hop for missed positions
    base = int(starts_arr[0])
    miss_indices = np.where(~hit_mask)[0]
    multi_hit = 0
    for mi in miss_indices:
        if hop_reaches_target(int(s[mi]), direction, starts_arr, dists_arr, base, target_start, target_end, log=_log):
            multi_hit += 1
    inside = single_hit + multi_hit
    span = track["end"] - track["start"]
    if span == 0:
        return 0.0
    ratio = inside / span
    if multi_hit > 0:
        _log(f"[KMER_HOP] track {track['start']}-{track['end']} -> target {target_start}-{target_end} "
             f"single={single_hit} multi={multi_hit} total={inside} span={span} ratio={ratio:.3f}")
    return ratio


def overlap_bp(s1, e1, s2, e2):
    """Overlap in bp between two intervals."""
    o = min(e1, e2) - max(s1, s2)
    return max(0, o)


def overlap_proportion(s1, e1, s2, e2):
    """min(overlap/len1, overlap/len2) — penalizes size mismatch."""
    o = overlap_bp(s1, e1, s2, e2)
    len1 = e1 - s1
    len2 = e2 - s2
    if len1 <= 0 or len2 <= 0:
        return 0.0
    return min(o / len1, o / len2)


def find_best_overlap(cp_range, candidates, divergence=None, used=None, log=None):
    """Find candidate with highest overlap proportion to cp_range.
    cp_range: (cp_start, cp_end) or None
    candidates: [{"start": 100, "end": 500, "divergence": "normal", ...}, ...]
    divergence: str or None (filter by matching divergence)
    used: set or None (skip indices in this set)
    log: callable
    Returns: (index, proportion) or (None, 0)."""
    _log = log if log else lambda m: None
    if cp_range is None:
        return None, 0
    cp_s, cp_e = cp_range
    best_idx = None
    best_prop = 0
    skipped_used = 0
    skipped_div = 0
    for i, t in enumerate(candidates):
        if used and i in used:
            skipped_used += 1
            continue
        if divergence and t.get("divergence") != divergence:
            skipped_div += 1
            continue
        prop = overlap_proportion(cp_s, cp_e, t["start"], t["end"])
        if prop > best_prop:
            best_prop = prop
            best_idx = i
    if best_idx is not None:
        _log(f"[BEST_OVL] cp={cp_s}-{cp_e} -> best=[{best_idx}] {candidates[best_idx]['start']}-{candidates[best_idx]['end']} "
             f"prop={best_prop:.3f} div={divergence} (skip_used={skipped_used} skip_div={skipped_div})")
    else:
        _log(f"[BEST_OVL] cp={cp_s}-{cp_e} -> None (skip_used={skipped_used} skip_div={skipped_div})")
    return best_idx, best_prop


def pair_pal_tracks(pal_f, pal_r, starts_f, dists_f, starts_r, dists_r, overlap_min, overlap_min_erosed, chrom, ref_path=None, log=None):
    """Pair F and R palindrome tracks + build records.
    Only pairs same divergence type. Normal uses overlap_min, erosed uses overlap_min_erosed.
    If ref_path provided, compute edlib divergence for each pair.
    Returns: (records, bedpe)"""
    _log = log if log else lambda m: None
    used_f = set()
    used_r = set()
    pairs = []

    for fi, ft in enumerate(pal_f):
        if fi in used_f:
            continue
        # Step 1: candidate (F counterpart → R track, same divergence, unused)
        cp_f = counterpart_range(ft, starts_f, dists_f, direction=-1, log=_log)
        ri, prop_f = find_best_overlap(cp_f, pal_r, divergence=ft["divergence"], used=used_r, log=_log)
        if ri is None:
            _log(f"[PAL_PAIR] F[{fi}] {ft['start']}-{ft['end']} cp={cp_f} -> no candidate")
            continue

        rt = pal_r[ri]

        # Reciprocal candidate (R counterpart → F track, same divergence, unused)
        cp_r = counterpart_range(rt, starts_r, dists_r, direction=+1, log=_log)
        fi_check, prop_r = find_best_overlap(cp_r, pal_f, divergence=rt["divergence"], used=used_f, log=_log)
        if fi_check != fi:
            _log(f"[PAL_PAIR] F[{fi}] {ft['start']}-{ft['end']} <-> R[{ri}] {rt['start']}-{rt['end']} "
                f"reciprocal FAIL (fi_check={fi_check} != {fi})")
            continue

        # Step 2: k-mer reciprocal check (threshold depends on divergence)
        threshold = overlap_min_erosed if ft["divergence"] == "erosed" else overlap_min
        kmer_f = kmer_overlap_ratio(ft, starts_f, dists_f, rt["start"], rt["end"], direction=-1, log=_log)
        kmer_r = kmer_overlap_ratio(rt, starts_r, dists_r, ft["start"], ft["end"], direction=+1, log=_log)
        if kmer_f < threshold or kmer_r < threshold:
            _log(f"[PAL_PAIR] F[{fi}] {ft['start']}-{ft['end']} <-> R[{ri}] {rt['start']}-{rt['end']} "
                f"kmer FAIL (kmer_f={kmer_f:.3f} kmer_r={kmer_r:.3f} threshold={threshold} div={ft['divergence']})")
            continue

        _log(f"[PAL_PAIR] F[{fi}] {ft['start']}-{ft['end']} <-> R[{ri}] {rt['start']}-{rt['end']} "
            f"PAIRED (kmer_f={kmer_f:.3f} kmer_r={kmer_r:.3f} div={ft['divergence']})")
        pairs.append((ft, rt, kmer_f, kmer_r))
        used_f.add(fi)
        used_r.add(ri)

    # Compute edlib identity for paired tracks
    pair_idents = []
    if ref_path and pairs:
        n_pairs = len(pairs)
        for pi, (ft, rt, kf, kr) in enumerate(pairs):
            seq_f = extract_seq(ref_path, chrom, ft["start"], ft["end"])
            seq_r = extract_seq(ref_path, chrom, rt["start"], rt["end"])
            div, ident, orient = compute_edlib_div(seq_f, seq_r)
            pair_idents.append(ident)
            _log(f"[EDLIB] pair {pi+1}/{n_pairs}: {ft['start']}-{ft['end']} vs {rt['start']}-{rt['end']} "
                 f"ident={ident:.4f} div={div:.4f} orient={orient}")
            print(f"[EDLIB] {pi+1}/{n_pairs} done", flush=True)
    else:
        pair_idents = [None] * len(pairs)

    # Build records + bedpe
    records = []
    bedpe = []
    for pi, (ft, rt, kf, kr) in enumerate(pairs, 1):
        name = f"pal{pi}"
        ident = pair_idents[pi - 1]
        ident_str = f"{ident:.4f}" if ident is not None else "."
        records.append({"chrom": chrom, "start": rt["start"], "end": rt["end"],
                         "name": f"{name}.arm1", "parent": "top", "divergence": rt["divergence"],
                         "kprop": f"{kr:.2f}", "eident": ident_str})
        records.append({"chrom": chrom, "start": ft["start"], "end": ft["end"],
                         "name": f"{name}.arm2", "parent": "top", "divergence": ft["divergence"],
                         "kprop": f"{kf:.2f}", "eident": ident_str})
        bedpe.append([chrom, ft["start"], ft["end"], chrom, rt["start"], rt["end"],
                      name, f"{kf:.2f},{kr:.2f}", "+", "+"])

    # Unpaired (continue numbering from paired pals)
    unpair_idx = len(pairs)
    for fi, ft in enumerate(pal_f):
        if fi not in used_f:
            unpair_idx += 1
            records.append({"chrom": chrom, "start": ft["start"], "end": ft["end"],
                             "name": f"pal{unpair_idx}.unpair", "parent": "top", "divergence": ft["divergence"],
                             "kprop": ".", "eident": "."})
    for ri, rt in enumerate(pal_r):
        if ri not in used_r:
            unpair_idx += 1
            records.append({"chrom": chrom, "start": rt["start"], "end": rt["end"],
                             "name": f"pal{unpair_idx}.unpair", "parent": "top", "divergence": rt["divergence"],
                             "kprop": ".", "eident": "."})
    return records, bedpe


def chain_amp_tracks(amp_tracks, starts_arr, dists_arr, starts_arr_rev, dists_arr_rev, overlap_min, direction, chrom, prefix, start_idx=0, log=None):
    """Chain amplicon tracks via counterpart overlap + reciprocal kmer check + build records.
    amp_tracks: [{"start": 1000, "end": 1500, ...}, ...]
    starts_arr, dists_arr: numpy int64 arrays (own signal)
    starts_arr_rev, dists_arr_rev: numpy int64 arrays (reverse signal for reciprocal check)
    direction: -1 (F amps) or +1 (R amps)
    chrom: str, prefix: str (e.g. "amp"), start_idx: int (numbering offset)
    log: callable
    Returns: (records, bedpe)
      records: [{"chrom": "chrY", "start": 1000, "end": 1500, "name": "amp1.unit1", "parent": "top", "divergence": "normal"}, ...]
      bedpe: [[chrom, s1, e1, chrom, s2, e2, name, score, strand1, strand2], ...]"""
    _log = log if log else lambda m: None
    n = len(amp_tracks)
    visited = set()
    chains = []

    for i in range(n):
        if i in visited:
            continue
        chain = [i]
        link_kmers = []
        visited.add(i)
        current = i
        _log(f"[AMP_CHAIN] Start chain from [{i}] {amp_tracks[i]['start']}-{amp_tracks[i]['end']}")

        while True:
            t = amp_tracks[current]
            # Step 1: coordinate candidate (best overlap, no threshold)
            cp = counterpart_range(t, starts_arr, dists_arr, direction=direction, log=_log)
            if cp is None:
                _log(f"[AMP_CHAIN]   [{current}] counterpart=None -> chain end")
                break
            best_idx = None
            best_prop = 0
            for j in range(n):
                if j in visited:
                    continue
                prop = overlap_proportion(cp[0], cp[1],
                                          amp_tracks[j]["start"], amp_tracks[j]["end"])
                if prop > best_prop:
                    best_prop = prop
                    best_idx = j
            if best_idx is None:
                _log(f"[AMP_CHAIN]   [{current}] cp={cp} -> no unvisited candidate -> chain end")
                break
            # Step 2: reciprocal kmer check (own signal fwd, reverse signal rev)
            kmer_fwd = kmer_overlap_ratio(t, starts_arr, dists_arr,
                                          amp_tracks[best_idx]["start"],
                                          amp_tracks[best_idx]["end"], direction, log=_log)
            kmer_rev = kmer_overlap_ratio(amp_tracks[best_idx], starts_arr_rev, dists_arr_rev,
                                          t["start"], t["end"], -direction, log=_log)
            if kmer_fwd < overlap_min or kmer_rev < overlap_min:
                _log(f"[AMP_CHAIN]   [{current}] -> [{best_idx}] kmer FAIL "
                     f"(fwd={kmer_fwd:.3f} rev={kmer_rev:.3f} min={overlap_min}) -> chain end")
                break
            _log(f"[AMP_CHAIN]   [{current}] -> [{best_idx}] {amp_tracks[best_idx]['start']}-{amp_tracks[best_idx]['end']} "
                 f"LINKED (fwd={kmer_fwd:.3f} rev={kmer_rev:.3f})")
            chain.append(best_idx)
            link_kmers.append((kmer_fwd, kmer_rev))
            visited.add(best_idx)
            current = best_idx

        chains.append((chain, link_kmers))

    # Build records + bedpe
    records = []
    bedpe = []
    for ci, (chain, link_kmers) in enumerate(chains, 1):
        name = f"{prefix}{start_idx + ci}"
        n_units = len(chain)
        for ui in range(n_units):
            # kprop_l: from previous link (link_kmers[ui-1] reverse)
            # kprop_r: to next link (link_kmers[ui] forward)
            kprop_l = f"{link_kmers[ui-1][1]:.2f}" if ui > 0 else "."
            kprop_r = f"{link_kmers[ui][0]:.2f}" if ui < len(link_kmers) else "."
            t = amp_tracks[chain[ui]]
            records.append({"chrom": chrom, "start": t["start"], "end": t["end"],
                             "name": f"{name}.unit{ui+1}", "parent": "top", "divergence": t["divergence"],
                             "kprop": f"{kprop_l},{kprop_r}"})
        # BEDPE: adjacent pairs
        for j in range(len(link_kmers)):
            t1 = amp_tracks[chain[j]]
            t2 = amp_tracks[chain[j + 1]]
            kf, kr = link_kmers[j]
            bedpe.append([chrom, t1["start"], t1["end"], chrom, t2["start"], t2["end"],
                          f"{name}.{j+1}-{j+2}", f"{kf:.2f},{kr:.2f}", "+", "+"])

    return records, bedpe


def is_contained(small, big, threshold):
    """overlap / small_len >= threshold."""
    o = overlap_bp(small["start"], small["end"], big["start"], big["end"])
    return o / (small["end"] - small["start"]) >= threshold


def assign_nested(records, contain_frac=0.9, log=None):
    """Assign parent to records contained within larger records.
    Pair-aware: for paired pals, both arms must be contained to nest.
    contain_frac: overlap / small_len threshold (default 0.9)
    """
    _log = log if log else lambda m: None

    # 1. Group pal records by pair name
    pal_pairs = {}
    for r in records:
        name = r["name"]
        if ".arm1" in name or ".arm2" in name:
            pair_name = name.split(".arm")[0]
            arm_key = "arm1" if ".arm1" in name else "arm2"
            if pair_name not in pal_pairs:
                pal_pairs[pair_name] = {}
            pal_pairs[pair_name][arm_key] = r
    paired_pals = {k: v for k, v in pal_pairs.items() if len(v) == 2}

    # Sort by arm length sum descending
    sorted_pairs = sorted(paired_pals.keys(),
        key=lambda k: (paired_pals[k]["arm1"]["end"] - paired_pals[k]["arm1"]["start"]) +
                       (paired_pals[k]["arm2"]["end"] - paired_pals[k]["arm2"]["start"]),
        reverse=True)

    # 2. Pair vs pair containment
    done = set()
    dup_names = set()
    for i, pa_name in enumerate(sorted_pairs):
        if pa_name in done:
            continue
        pa = paired_pals[pa_name]
        for j in range(i + 1, len(sorted_pairs)):
            pb_name = sorted_pairs[j]
            if pb_name in done:
                continue
            pb = paired_pals[pb_name]

            pb_arm1_in = None
            pb_arm2_in = None
            for ak in ("arm1", "arm2"):
                if pb_arm1_in is None and is_contained(pb["arm1"], pa[ak], contain_frac):
                    pb_arm1_in = ak
                if pb_arm2_in is None and is_contained(pb["arm2"], pa[ak], contain_frac):
                    pb_arm2_in = ak

            if pb_arm1_in is not None and pb_arm2_in is not None:
                if pb_arm1_in == pb_arm2_in:
                    _log(f"[NESTED] {pb_name} both arms in {pa_name}.{pb_arm1_in} -> nested")
                else:
                    _log(f"[DUP] {pb_name} arms in {pa_name}.{pb_arm1_in} and {pa_name}.{pb_arm2_in}")
                    dup_names.add(pb["arm1"]["name"])
                    dup_names.add(pb["arm2"]["name"])
                pb["arm1"]["parent"] = pa[pb_arm1_in]["name"]
                pb["arm2"]["parent"] = pa[pb_arm2_in]["name"]
                done.add(pb_name)
            elif pb_arm1_in is not None or pb_arm2_in is not None:
                _log(f"[SKIP] {pb_name} one arm contained, other free -> stays top")

    # 3. Non-pal records: individual containment (original logic)
    by_span = sorted(range(len(records)), key=lambda i: records[i]["end"] - records[i]["start"], reverse=True)
    for i in range(len(by_span)):
        idx = by_span[i]
        r = records[idx]
        if r["parent"] != "top":
            continue
        if ".arm1" in r["name"] or ".arm2" in r["name"]:
            continue
        for j in range(i):
            pidx = by_span[j]
            p = records[pidx]
            if p["name"] in dup_names:
                continue
            if is_contained(r, p, contain_frac) and pidx != idx:
                _log(f"[NESTED] {r['name']} {r['start']}-{r['end']} -> parent={p['name']} {p['start']}-{p['end']}")
                r["parent"] = p["name"]
                break

    # Remove dup records
    if dup_names:
        records[:] = [r for r in records if r["name"] not in dup_names]
        _log(f"[DUP] Removed {len(dup_names)} records")


def write_bed(path, records):
    """Write grouped BED: chrom start end name;nest=X;div=Y;kprop=Z;eident=W
    records: [{"chrom": "chrY", "start": 100, "end": 500, "name": "pal1.arm1",
               "parent": "top", "divergence": "normal", "kprop": "0.85", "eident": "0.9877"}, ...]"""
    records.sort(key=lambda x: (x["start"], x["end"]))
    with open(path, "w") as f:
        for r in records:
            eident = r.get("eident", ".")
            f.write(f"{r['chrom']}\t{r['start']}\t{r['end']}\t"
                    f"{r['name']};nest={r['parent']};div={r['divergence']};kprop={r['kprop']};eident={eident}\n")


def write_bedpe(path, bedpe_records):
    """Write BEDPE.
    bedpe_records: [[chrom, s1, e1, chrom, s2, e2, name, score, strand1, strand2], ...]"""
    with open(path, "w") as f:
        for r in bedpe_records:
            f.write("\t".join(str(x) for x in r) + "\n")


def dedup_relaxed(strict_tracks, relaxed_tracks, dedup_overlap, log=None):
    """Remove relaxed pal tracks that overlap strict pal of same direction.
    Condition: overlap / len_strict >= dedup_overlap -> relaxed is duplicate, cut.
    strict_tracks: [{"chrom": "chrY", "start": 100, "end": 500, "state": "pal_F"}, ...]
    relaxed_tracks: same format
    dedup_overlap: float (e.g. 0.8)
    log: callable
    Returns: list of relaxed pal tracks that passed dedup."""
    _log = log if log else lambda m: None
    relaxed_pal = [t for t in relaxed_tracks if "pal" in t["state"]]
    strict_pal_f = [t for t in strict_tracks if t["state"] == "pal_F"]
    strict_pal_r = [t for t in strict_tracks if t["state"] == "pal_R"]

    kept = []
    for rt in relaxed_pal:
        strict_same_dir = strict_pal_f if rt["state"] == "pal_F" else strict_pal_r
        is_dup = False
        for st in strict_same_dir:
            o = overlap_bp(st["start"], st["end"], rt["start"], rt["end"])
            len_strict = st["end"] - st["start"]
            if len_strict > 0 and o / len_strict >= dedup_overlap:
                _log(f"[DEDUP] relaxed {rt['state']} {rt['start']}-{rt['end']} "
                     f"DUP of strict {st['start']}-{st['end']} (ovlp/strict={o/len_strict:.3f})")
                is_dup = True
                break
        if not is_dup:
            _log(f"[DEDUP] relaxed {rt['state']} {rt['start']}-{rt['end']} KEPT")
            kept.append(rt)

    return kept


def main():
    parser = argparse.ArgumentParser(description="Group F/R tracks into palindrome/amplicon units")
    parser.add_argument("--bed", required=True, help="Input BED from kmer_state_machine (strict)")
    parser.add_argument("--bed_relaxed", default=None, help="Input BED from relaxed run (optional)")
    parser.add_argument("--signal_f", required=True, help="F bedGraph")
    parser.add_argument("--signal_r", required=True, help="R bedGraph")
    parser.add_argument("--output", required=True, help="Output grouped BED")
    parser.add_argument("--output_bedpe", required=True, help="Output BEDPE")
    parser.add_argument("--pal_overlap_min", type=float, default=0.5, help="Min kmer overlap for normal pal [%(default)s]")
    parser.add_argument("--pal_overlap_min_erosed", type=float, default=0.3, help="Min kmer overlap for erosed pal [%(default)s]")
    parser.add_argument("--amp_overlap_min", type=float, default=0.3, help="Min kmer overlap for amp chaining [%(default)s]")
    parser.add_argument("--dedup_overlap", type=float, default=0.8, help="Overlap to dedup relaxed vs strict [%(default)s]")
    parser.add_argument("--nest_contain_frac", type=float, default=0.9, help="Containment fraction for nested assignment [%(default)s]")
    parser.add_argument("--ref", type=str, default=None, help="Reference FASTA for edlib divergence (optional)")
    parser.add_argument("--region", type=str, default=None, help="Region filter chr:start-end")
    parser.add_argument("--log_file", type=str, default=None, help="Log output file (default: stderr)")
    args = parser.parse_args()

    # Setup logging
    import sys as _sys
    logf = open(args.log_file, "w") if args.log_file else _sys.stderr
    def log(msg):
        print(msg, file=logf, flush=True)

    # Load strict tracks
    all_tracks = load_bed(args.bed)
    if not all_tracks:
        sys.exit("[FATAL] No tracks loaded")
    chrom = all_tracks[0]["chrom"]
    for t in all_tracks:
        t["divergence"] = "normal"

    # Region filter
    if args.region:
        #rc, rse = args.region.split(":")
        #rs, re_ = rse.replace(",", "").split("-") # 20260517
        rc, rse = args.region.rsplit(":", 1)
        rs, re_ = rse.replace(",", "").split("-")
        rs, re_ = int(rs), int(re_)
        all_tracks = [t for t in all_tracks if t["chrom"] == rc and t["start"] >= rs and t["end"] <= re_]

    # Merge relaxed if provided
    if args.bed_relaxed:
        relaxed_tracks = load_bed(args.bed_relaxed)
        if args.region:
            relaxed_tracks = [t for t in relaxed_tracks if t["chrom"] == rc and t["start"] >= rs and t["end"] <= re_]

        kept_relaxed = dedup_relaxed(all_tracks, relaxed_tracks, args.dedup_overlap, log=log)
        for t in kept_relaxed:
            t["divergence"] = "erosed"
        print(f"[INFO] Relaxed pal: {len([t for t in relaxed_tracks if 'pal' in t['state']])} -> kept {len(kept_relaxed)} after dedup", flush=True)
        all_tracks.extend(kept_relaxed)

    # Separate by type
    pal_f = [t for t in all_tracks if t["state"] == "pal_F"]
    pal_r = [t for t in all_tracks if t["state"] == "pal_R"]
    amp_f = [t for t in all_tracks if t["state"] == "amp_F"]
    amp_r = [t for t in all_tracks if t["state"] == "amp_R"]

    print(f"[INFO] pal_F={len(pal_f)} pal_R={len(pal_r)} amp_F={len(amp_f)} amp_R={len(amp_r)}", flush=True)

    # Load bedGraph dist values
    # Determine load bounds from tracks (avoid reading entire bedGraph)
    all_starts = [t["start"] for t in all_tracks]
    all_ends = [t["end"] for t in all_tracks]
    load_start = min(all_starts) if all_starts else 0
    load_end = max(all_ends) if all_ends else 0

    print("[INFO] Loading F bedGraph...", flush=True)
    starts_f, dists_f = load_bedgraph_arrays(args.signal_f, chrom, load_start, load_end)
    print(f"[INFO] F positions loaded: {len(starts_f)}", flush=True)

    print("[INFO] Loading R bedGraph...", flush=True)
    starts_r, dists_r = load_bedgraph_arrays(args.signal_r, chrom, load_start, load_end)
    print(f"[INFO] R positions loaded: {len(starts_r)}", flush=True)

    # Pair palindromes
    print("[INFO] Pairing palindromes...", flush=True)
    pal_records, pal_bedpe = pair_pal_tracks(pal_f, pal_r, starts_f, dists_f, starts_r, dists_r, args.pal_overlap_min, args.pal_overlap_min_erosed, chrom, ref_path=args.ref, log=log)
    print(f"[INFO] Pal records: {len(pal_records)}", flush=True)

    # Chain amplicons (sequential numbering across F and R)
    print("[INFO] Chaining F amplicons...", flush=True)
    amp_f_records, amp_f_bedpe = chain_amp_tracks(amp_f, starts_f, dists_f, starts_r, dists_r, args.amp_overlap_min, direction=-1, chrom=chrom, prefix="amp", start_idx=0, log=log)
    # Count F chains for R numbering offset
    f_chain_count = len(set(r["name"].split(".")[0] for r in amp_f_records)) if amp_f_records else 0
    print(f"[INFO] F amp records: {len(amp_f_records)}", flush=True)

    print("[INFO] Chaining R amplicons...", flush=True)
    amp_r_records, amp_r_bedpe = chain_amp_tracks(amp_r, starts_r, dists_r, starts_f, dists_f, args.amp_overlap_min, direction=+1, chrom=chrom, prefix="amp", start_idx=f_chain_count, log=log)
    print(f"[INFO] R amp records: {len(amp_r_records)}", flush=True)

    # Merge all
    records = pal_records + amp_f_records + amp_r_records
    bedpe = pal_bedpe + amp_f_bedpe + amp_r_bedpe

    # Nested assignment
    print("[INFO] Assigning nested relationships...", flush=True)
    assign_nested(records, contain_frac=args.nest_contain_frac, log=log)

    # Write outputs
    print(f"[INFO] Writing {args.output}", flush=True)
    write_bed(args.output, records)

    print(f"[INFO] Writing {args.output_bedpe}", flush=True)
    write_bedpe(args.output_bedpe, bedpe)

    print(f"[INFO] Records: {len(records)} BEDPE: {len(bedpe)}", flush=True)
    print("[DONE]", flush=True)

    if args.log_file and logf is not _sys.stderr:
        logf.close()


if __name__ == "__main__":
    main()
