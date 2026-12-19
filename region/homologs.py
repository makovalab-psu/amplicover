#!/usr/bin/env python3
"""
homologs.py — PAR and other homologous regions of the amplicover target chromosome (-t,
the one being annotated), from minimap2 alignments to the comparison chromosome (-q) and from
the Homologous segments of the k-mer segmentation.

minimap2 reports, for every part of its query sequence, the best place in its reference.
The chromosome being annotated is therefore given to minimap2 as its query, and all intervals
here are on that chromosome: 'q_' fields are PAF query columns (amplicover target chromosome)
and 't_' fields are PAF target columns (amplicover comparison chromosome).
All intervals are 0-based and half-open.

Agreed rule (codex_ws/amplicover_paper/review_20261203/CLAUDE_SECOND_PATCH_INSTRUCTIONS.md, and for
valid k-mer starts and GAP codex_ws/amplicover_paper/docs/CLAUDE_GAP_PATCH_INSTRUCTIONS_20261214.md):

  1. Alignment records. Every PAF record that is not tp:A:S or tp:A:i. A record qualifies when
     its query span and its target span are each >= 10,000 bp (exactly 10,000 passes).
     Alignment identity is recorded and is not a filter here.
  2. Raw classification of one interval [a, b) with k-mer length k, from the unsmoothed
     per-position k-mer counts (own count: count in the target of the k-mer starting at each
     target position; partner count: count in the comparison chromosome of that k-mer):
         N = b - a - k + 1          (k-mer starts a .. b - k)
         valid start: own count > 0. Own count 0 is a k-mer that could not be measured.
         N_valid = number of valid starts
         q = (number of valid starts with partner count > 0) / N_valid
         t = (number of valid starts with own count == 1) / N_valid
         y = sqrt(t)
     GMM model: HOMOLOGOUS when a*q + b*y >= c (homologous line), else AMPLICONIC when
     y < slope*q + boundary intercept, else ANCESTRAL. Without a model, the constants:
     HOMOLOGOUS when q >= qprop threshold, else AMPLICONIC when t < tmult1 threshold, else
     ANCESTRAL. One aggregate point per interval. No window votes.
     The counts are read in 1-Mb tiles: the tiles holding the needed starts are loaded once,
     adjacent tiles in one sequential read, and every interval is counted in memory.
  3. Every qualifying alignment record is classified by rule 2 on its query interval, before
     any chaining. HOMOLOGOUS records are kept. A record with N_valid = 0 is reported in a
     warning, is not classified and is not a chaining candidate.
  4. Homologous segments: the PAR and TRANSPOSED rows of the k-mer segmentation BED. Both
     labels are provisional there and mean a Homologous segment, nothing more.
  5. Chains. Kept alignments and Homologous segments of one chromosome are sorted by start
     and joined while the gap to the furthest end so far is <= the chaining gap (100,000 bp).
     One chromosome only, no collinearity. Chaining is by distance only, so a chain may join
     intervals across a GAP.
  6. Provisional chain boundaries: first start and last end of its alignments when it has any,
     else of its segments. A chain is kept when that span is >= the minimum chain span
     (100,000 bp, exactly that length passes). Rejected chains are not revived later.
  7. Segment extensions of a kept chain with alignments. When its segments start before its
     alignments, [segment start, alignment start) is classified by rule 2 and the chain start
     moves out to the segment start only when the class is HOMOLOGOUS. The same on the right
     with [alignment end, segment end). The two ends are decided separately. An extension
     shorter than k is not assessed and the alignment boundary stays. A chain never shrinks.
     An extension stops at the first GAP met going outward from the alignment boundary: only
     the contiguous part between the alignment boundary and that GAP is classified, and a
     segment endpoint beyond the GAP is not reached.
  8. PAR or HOMOLOGOUS, per chromosome. Density windows: non-overlapping windows of 5,000
     k-mer start positions, anchored at multiples of 5,000 on the chromosome, recomputed from
     the raw counts. Only windows entirely inside a kept chain. Window values: shared fraction
     = (starts with partner count > 0) / 5,000, single-copy fraction = (starts with own count
     == 1) / 5,000. The denominator is the window size, as in the sliding-window tracks, and
     not the N of rule 2. Every chain, the reference included, uses this window size. It is
     separate from the window size of the plot table, which is not read here.
     A density window with any invalid k-mer start (own count 0) is omitted.
     For every kept chain, the shared fractions of its density windows that are Homologous by
     the window rule. One 1D Gaussian mixture per chain, K = 1 .. 6, lowest BIC. The chain with the
     highest mean of those values is the reference and is PAR. Another chain is PAR when the
     overlap of its mixture density with the reference density, integral of min(f, g),
     is > 0.05, else HOMOLOGOUS. A chain without enough windows for any mixture is reported
     as unsupported, is never PAR and is written as HOMOLOGOUS.
  9. Final class BED. Inside a chain the class is the chain label. Outside the chains the
     ANCESTRAL and AMPLICONIC rows of the k-mer segmentation stay. A Homologous segment piece
     left outside the chains takes the raw class of the rejected extension it lies in, or
     else is ANCESTRAL or AMPLICONIC by the ancestral / ampliconic rule on its own raw
     fractions (GMM model: also AMPLICONIC when tmult1 < 0.10). A piece shorter than k is
     joined to the class of the row next to it, never to a GAP row: next to a GAP row it takes
     the class of its other neighbour. Adjacent rows of one class are merged.
 10. GAP. The GAP rows of the k-mer segmentation BED are the GAP mask: sequence that no
     complete valid sliding window covers. They are kept as they are in the final class BED,
     and the part of a chain that lies on a GAP is written as GAP, not as the chain label.
"""

import argparse
import math
import sys
from decimal import Decimal

import numpy as np
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

from region_classifier import load_gmm_model, remerge, write_output

MIN_SPAN = 10000
# Raw k-mer count tracks are read in tiles of this many positions. An I/O unit only.
RAW_TILE_BP = 1000000
RAW_SEEK_STOP_BYTES = 16384
RAW_READ_BUFFER_BYTES = 4 * 1024 * 1024
UINT32_MAX = 4294967295
# Labels of the Homologous segments in the k-mer segmentation BED. Both are provisional.
HOMOLOGOUS_SEGMENT_LABELS = ("PAR", "TRANSPOSED")
# GMM rule, leftover pieces only: a piece with tmult1 below this is AMPLICONIC whatever its qprop.
# The fitted ancestral / ampliconic line falls towards zero as qprop approaches 1, where it was
# never fitted, so shared multi-copy repeats (telomere) would otherwise be called ANCESTRAL.
LEFTOVER_AMPLICONIC_TMULT1 = 0.10
# Chain density mixtures (rule 8). Numerical settings of the agreed experiment.
DENSITY_MAX_COMPONENTS = 6
DENSITY_GMM_SETTINGS = dict(n_init=5, random_state=42, reg_covar=1e-6, max_iter=1000, tol=1e-5)
# Numerical feasibility only, carried over from the experiment: a K-component mixture is tried
# when the chain has at least this many windows per component. Not a biological filter.
DENSITY_MIN_WINDOWS_PER_COMPONENT = 3
# A chain is PAR when its density overlap with the reference chain is above this.
PAR_OVERLAP_CUTOFF = 0.05
# Overlap integral: bin masses of untruncated Gaussian mixtures on [-0.5, 1.5].
OVERLAP_RANGE = (-0.5, 1.5)
OVERLAP_GLOBAL_EDGES = 20001
OVERLAP_LOCAL_EDGES = 501
OVERLAP_KNOT_SD_MULTIPLES = np.array([-12, -8, -4, -2, -1, 0, 1, 2, 4, 8, 12])


def read_filtered_paf(paf_path, min_aln_identity):
    """Read a PAF and keep the alignments that pass the filter.

    Kept: tp not S or i, gap-compressed identity (1 - de) * 100 >= min_aln_identity (percent,
    exact comparison), query span and target span each >= MIN_SPAN.
    Returns the kept alignments (dicts with the 1-based PAF row number) and the kept lines.
    """
    kept = []
    kept_lines = []
    n_rows = 0
    with open(paf_path) as f:
        for row_number, line in enumerate(f, start=1):
            n_rows += 1
            cols = line.rstrip("\n").split("\t")
            tags = {}
            for tag in cols[12:]:
                tag_name, _, tag_value = tag.split(":", 2)
                tags[tag_name] = tag_value
            q_start, q_end, t_start, t_end = int(cols[2]), int(cols[3]), int(cols[7]), int(cols[8])
            if tags["tp"] in ("S", "i"):
                continue
            aln_de = Decimal(tags["de"])
            if (1 - aln_de) * 100 < min_aln_identity:
                continue
            if q_end - q_start < MIN_SPAN or t_end - t_start < MIN_SPAN:
                continue
            kept.append(dict(row=row_number, q_name=cols[0], q_start=q_start, q_end=q_end,
                             strand=cols[4], t_name=cols[5], t_start=t_start, t_end=t_end, de=aln_de))
            kept_lines.append(line)
    print(f"PAF rows: {n_rows}, kept after filter: {len(kept)}")
    return kept, kept_lines


def read_alignment_records(paf_path):
    """Read every PAF record that is not tp:A:S or tp:A:i (rule 1).

    Returns the records and the PAF lines of the qualifying ones. A record is a dict with the
    1-based PAF row number, the query and target intervals, the gap-compressed identity
    (1 - de) * 100 as a Decimal (recorded, not a filter) and passes_span, which is True when
    the query span and the target span are each >= MIN_SPAN.
    """
    records = []
    qualifying_lines = []
    n_rows = 0
    with open(paf_path) as f:
        for row_number, line in enumerate(f, start=1):
            n_rows += 1
            cols = line.rstrip("\n").split("\t")
            tags = {}
            for tag in cols[12:]:
                tag_name, _, tag_value = tag.split(":", 2)
                tags[tag_name] = tag_value
            if tags["tp"] in ("S", "i"):
                continue
            q_start, q_end, t_start, t_end = int(cols[2]), int(cols[3]), int(cols[7]), int(cols[8])
            passes_span = q_end - q_start >= MIN_SPAN and t_end - t_start >= MIN_SPAN
            records.append(dict(id=f"aln{row_number}", row=row_number, q_name=cols[0], q_start=q_start, q_end=q_end,
                                strand=cols[4], t_name=cols[5], t_start=t_start, t_end=t_end,
                                identity_pct=(1 - Decimal(tags["de"])) * 100, passes_span=passes_span))
            if passes_span:
                qualifying_lines.append(line)
    print(f"PAF rows: {n_rows}, primary records: {len(records)}, qualifying (both spans >= {MIN_SPAN} bp): {len(qualifying_lines)}")
    return records, qualifying_lines


class RawCountTracks:
    """Unsmoothed per-position k-mer counts of one chromosome, held in memory by 1-Mb tiles.

    own_dump:     count in the target of the k-mer starting at each target position.
    partner_dump: count in the comparison chromosome of the k-mer starting at each target position.
    Both files are dense and sorted: one row (chr, position, position + 1, count) per position.
    Tiles are an I/O unit. Interval coordinates are never rounded to them.
    The files hold one chromosome. A request for a second chromosome name stops the run.
    """

    def __init__(self, own_dump, partner_dump):
        self.dump_paths = {"own": own_dump, "partner": partner_dump}
        self.n_positions = self._last_row_end(own_dump)
        partner_n_positions = self._last_row_end(partner_dump)
        if partner_n_positions != self.n_positions:
            raise RuntimeError(f"The two dump files end at different positions: {self.n_positions} and {partner_n_positions}")
        self.chrom = None   # chromosome of the loaded tiles, set by the first load
        self.tiles = {}   # tile index -> {"own": uint32 array, "partner": uint32 array}

    @staticmethod
    def _last_row_end(dump_path):
        with open(dump_path, "rb") as f:
            f.seek(0, 2)
            file_size = f.tell()
            f.seek(max(0, file_size - 4096))
            return int(f.read().splitlines()[-1].split()[2])

    @staticmethod
    def _seek_to_position(handle, position, file_size):
        """Leave the handle at a row start at or before the row of this position (byte bisection)."""
        low, high = 0, file_size
        while high - low > RAW_SEEK_STOP_BYTES:
            middle = (low + high) // 2
            handle.seek(middle)
            handle.readline()
            row_offset = handle.tell()
            row = handle.readline()
            if not row:
                high = middle
            elif int(row.split()[1]) < position:
                low = row_offset
            else:
                high = middle
        handle.seek(low)

    def _read_range(self, dump_path, chrom, range_start, range_end):
        """Counts of positions range_start .. range_end - 1 as one uint32 array."""

        def row_counts(handle):
            expected_position = range_start
            for line in handle:
                fields = line.split()
                position = int(fields[1])
                if position < range_start:
                    continue
                if position >= range_end:
                    break
                if fields[0].decode() != chrom or position != expected_position or int(fields[2]) != position + 1:
                    raise RuntimeError(f"Unexpected row in {dump_path} at position {expected_position} of {chrom}: {line!r}")
                count = int(fields[3])
                if count < 0 or count > UINT32_MAX:
                    raise RuntimeError(f"Count out of the uint32 range in {dump_path}: {line!r}")
                expected_position += 1
                yield count

        with open(dump_path, "rb", buffering=RAW_READ_BUFFER_BYTES) as handle:
            handle.seek(0, 2)
            file_size = handle.tell()
            self._seek_to_position(handle, range_start, file_size)
            counts = np.fromiter(row_counts(handle), dtype=np.uint32)
        if counts.size != range_end - range_start:
            raise RuntimeError(f"{dump_path}: read {counts.size} positions of {chrom}:{range_start}-{range_end}")
        return counts

    def load(self, chrom, start_ranges):
        """Load the tiles holding the k-mer starts of every (first start, end of starts) range."""
        if self.chrom is None:
            self.chrom = chrom
        if chrom != self.chrom:
            raise RuntimeError(f"Raw counts were loaded for {self.chrom} and are now requested for {chrom}. "
                               f"The dump files hold one chromosome.")
        needed_tiles = set()
        for first_start, starts_end in start_ranges:
            if first_start < 0 or starts_end > self.n_positions or first_start >= starts_end:
                raise RuntimeError(f"k-mer starts {chrom}:{first_start}-{starts_end} are outside the dump tracks "
                                   f"(0-{self.n_positions})")
            needed_tiles.update(range(first_start // RAW_TILE_BP, (starts_end - 1) // RAW_TILE_BP + 1))
        new_tiles = sorted(needed_tiles - set(self.tiles))
        # Adjacent tiles are read in one sequential pass.
        read_ranges = []
        for tile_index in new_tiles:
            tile_start = tile_index * RAW_TILE_BP
            tile_end = min(tile_start + RAW_TILE_BP, self.n_positions)
            if read_ranges and read_ranges[-1][1] == tile_start:
                read_ranges[-1][1] = tile_end
            else:
                read_ranges.append([tile_start, tile_end])
        for range_start, range_end in read_ranges:
            range_counts = {track: self._read_range(dump_path, chrom, range_start, range_end)
                            for track, dump_path in self.dump_paths.items()}
            for tile_start in range(range_start, range_end, RAW_TILE_BP):
                tile_end = min(tile_start + RAW_TILE_BP, range_end)
                self.tiles[tile_start // RAW_TILE_BP] = {
                    track: counts[tile_start - range_start:tile_end - range_start]
                    for track, counts in range_counts.items()}
        if new_tiles:
            print(f"  raw counts: loaded {len(new_tiles)} tile(s) of {RAW_TILE_BP} positions in {len(read_ranges)} read(s), "
                  f"{len(self.tiles)} tile(s) in memory")

    def count_starts(self, first_start, starts_end):
        """(valid, shared, single-copy) counts over the k-mer starts first_start .. starts_end - 1.

        A start is valid when its own count is > 0. Validity is decided from the own count,
        before the shared and single-copy indicators. Shared: valid and partner count > 0.
        Single-copy: own count == 1.
        """
        valid_count = 0
        shared_count = 0
        single_copy_count = 0
        for tile_index in range(first_start // RAW_TILE_BP, (starts_end - 1) // RAW_TILE_BP + 1):
            tile_start = tile_index * RAW_TILE_BP
            slice_start = max(first_start, tile_start) - tile_start
            slice_end = min(starts_end, tile_start + RAW_TILE_BP) - tile_start
            tile = self.tiles[tile_index]
            is_valid = tile["own"][slice_start:slice_end] > 0
            valid_count += int(np.count_nonzero(is_valid))
            shared_count += int(np.count_nonzero(is_valid & (tile["partner"][slice_start:slice_end] > 0)))
            single_copy_count += int(np.count_nonzero(tile["own"][slice_start:slice_end] == 1))
        return valid_count, shared_count, single_copy_count


def raw_fractions(tracks, chrom, intervals, kmer_size):
    """Rule 2 features of every interval (start, end): N, N_valid, the two counts, q and t.

    N = end - start - kmer_size + 1 k-mer starts lie entirely inside the interval.
    N_valid of them are valid (own count > 0) and the two fractions have N_valid as denominator.
    With N_valid = 0 the two fractions are None: nothing was measured in the interval.
    The tiles are loaded first, then every interval is counted separately in memory.
    """
    start_ranges = [(start, end - kmer_size + 1) for start, end in intervals]
    tracks.load(chrom, start_ranges)
    features = []
    for first_start, starts_end in start_ranges:
        n_kmers = starts_end - first_start
        n_valid_kmers, shared_count, single_copy_count = tracks.count_starts(first_start, starts_end)
        if n_valid_kmers == 0:
            shared_fraction = None
            single_copy_fraction = None
        else:
            shared_fraction = shared_count / n_valid_kmers
            single_copy_fraction = single_copy_count / n_valid_kmers
        features.append(dict(n_kmers=n_kmers, n_valid_kmers=n_valid_kmers,
                             shared_count=shared_count, single_copy_count=single_copy_count,
                             shared_fraction=shared_fraction, single_copy_fraction=single_copy_fraction))
    return features


def classify_raw(shared_fraction, single_copy_fraction, qprop_thresh, tmult1_thresh, gmm_model):
    """Rule 2 class of one aggregate point, and its score against the homologous rule.

    GMM model: score = a*q + b*sqrt(t) - c. Constants: score = q - qprop threshold.
    HOMOLOGOUS when the score is >= 0.
    """
    if gmm_model is None:
        line_score = shared_fraction - qprop_thresh
        is_homologous = shared_fraction >= qprop_thresh
        is_ampliconic = single_copy_fraction < tmult1_thresh
    else:
        sqrt_single_copy = math.sqrt(single_copy_fraction)
        line_value = (float(gmm_model["homologous_line_a"]) * shared_fraction
                      + float(gmm_model["homologous_line_b"]) * sqrt_single_copy)
        line_score = line_value - float(gmm_model["homologous_line_c"])
        is_homologous = line_value >= float(gmm_model["homologous_line_c"])
        is_ampliconic = sqrt_single_copy < float(gmm_model["slope"]) * shared_fraction + float(gmm_model["boundary_intercept"])
    if is_homologous:
        return "HOMOLOGOUS", line_score
    if is_ampliconic:
        return "AMPLICONIC", line_score
    return "ANCESTRAL", line_score


def classify_alignments(records, tracks, kmer_size, qprop_thresh, tmult1_thresh, gmm_model):
    """Rule 3: raw class of every qualifying alignment record, on its query interval.

    A record without any valid k-mer start is reported in a warning and gets no raw class,
    which keeps it out of the chaining candidates. The run continues.
    """
    qualifying_by_chrom = {}
    for record in records:
        if record["passes_span"]:
            qualifying_by_chrom.setdefault(record["q_name"], []).append(record)
    for chrom, chrom_records in qualifying_by_chrom.items():
        features = raw_fractions(tracks, chrom,
                                 [(record["q_start"], record["q_end"]) for record in chrom_records], kmer_size)
        for record, record_features in zip(chrom_records, features):
            record.update(record_features)
            if record["n_valid_kmers"] == 0:
                print(f"WARNING: alignment {record['id']} ({chrom}:{record['q_start']}-{record['q_end']}) has no valid k-mer start. "
                      f"It is not classified and is not a chaining candidate.", file=sys.stderr)
                continue
            record["raw_class"], record["line_score"] = classify_raw(
                record["shared_fraction"], record["single_copy_fraction"], qprop_thresh, tmult1_thresh, gmm_model)
    n_homologous = sum(record.get("raw_class") == "HOMOLOGOUS" for record in records)
    print(f"Qualifying alignments classified from raw counts: {sum(record['passes_span'] for record in records)}, "
          f"HOMOLOGOUS: {n_homologous}")


def read_gap_intervals(class_bed):
    """Rule 10: the GAP mask, the GAP rows of the k-mer segmentation BED as (chr, start, end)."""
    gap_intervals = []
    with open(class_bed) as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if cols[3] == "GAP":
                gap_intervals.append((cols[0], int(cols[1]), int(cols[2])))
    print(f"GAP intervals in the k-mer segmentation: {len(gap_intervals)}, "
          f"{sum(end - start for _, start, end in gap_intervals)} bp")
    return gap_intervals


def read_homologous_segments(class_bed):
    """Rule 4: the Homologous segments of the k-mer segmentation BED, numbered in file order."""
    segments = []
    with open(class_bed) as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if cols[3] in HOMOLOGOUS_SEGMENT_LABELS:
                segments.append(dict(id=f"seg{len(segments) + 1}", chrom=cols[0], start=int(cols[1]), end=int(cols[2])))
    print(f"Homologous segments in the k-mer segmentation: {len(segments)}")
    return segments


def chain_homologous_intervals(records, segments, chain_gap, min_chain_span):
    """Rules 5 and 6: chains of kept alignments and Homologous segments, and the span filter.

    Returns the chains in order of chromosome and start. Each chain is a dict with its members,
    the alignment extrema and the segment extrema (None when it has none), the provisional
    boundaries and passes_span.
    """
    items_by_chrom = {}
    for record in records:
        if record.get("raw_class") == "HOMOLOGOUS":
            items_by_chrom.setdefault(record["q_name"], []).append(
                dict(id=record["id"], kind="alignment", start=record["q_start"], end=record["q_end"]))
    for segment in segments:
        items_by_chrom.setdefault(segment["chrom"], []).append(
            dict(id=segment["id"], kind="segment", start=segment["start"], end=segment["end"]))

    chains = []
    for chrom in sorted(items_by_chrom):
        groups = []
        furthest_end = None
        for item in sorted(items_by_chrom[chrom], key=lambda item: (item["start"], item["end"], item["id"])):
            if furthest_end is None or item["start"] > furthest_end + chain_gap:
                groups.append([])
                furthest_end = item["end"]
            groups[-1].append(item)
            furthest_end = max(furthest_end, item["end"])
        for group in groups:
            alignment_items = [item for item in group if item["kind"] == "alignment"]
            segment_items = [item for item in group if item["kind"] == "segment"]
            chain = dict(chain=len(chains) + 1, chrom=chrom, members=[item["id"] for item in group],
                         n_alignments=len(alignment_items), n_segments=len(segment_items),
                         alignment_start=None, alignment_end=None, segment_start=None, segment_end=None)
            if alignment_items:
                chain["alignment_start"] = min(item["start"] for item in alignment_items)
                chain["alignment_end"] = max(item["end"] for item in alignment_items)
            if segment_items:
                chain["segment_start"] = min(item["start"] for item in segment_items)
                chain["segment_end"] = max(item["end"] for item in segment_items)
            boundary_source = "alignment" if alignment_items else "segment"
            chain["boundary_source"] = boundary_source
            chain["provisional_start"] = chain[f"{boundary_source}_start"]
            chain["provisional_end"] = chain[f"{boundary_source}_end"]
            chain["passes_span"] = chain["provisional_end"] - chain["provisional_start"] >= min_chain_span
            chains.append(chain)
    for record in records:
        record["chain"] = None
    record_by_id = {record["id"]: record for record in records}
    for chain in chains:
        for member_id in chain["members"]:
            if member_id in record_by_id:
                record_by_id[member_id]["chain"] = chain["chain"]
    print(f"Chains: {len(chains)}, kept by the span filter (>= {min_chain_span} bp): {sum(chain['passes_span'] for chain in chains)}")
    return chains


def restore_segment_extensions(chains, tracks, kmer_size, qprop_thresh, tmult1_thresh, gmm_model, gap_intervals):
    """Rule 7: final boundaries of every kept chain.

    Adds final_start, final_end and, for each side, an extension record: the interval tested,
    its raw features and class, and the decision (restored, alignment_boundary_kept, not_assessed
    for an extension shorter than the k-mer, or none when the segments do not reach further out).
    A proposed extension stops at the first GAP met going outward from the alignment boundary.
    The interval tested is the contiguous part between the alignment boundary and that GAP,
    and it is the proposed extension when no GAP lies in it.
    """
    for chain in chains:
        if not chain["passes_span"]:
            continue
        chain["final_start"] = chain["provisional_start"]
        chain["final_end"] = chain["provisional_end"]
        chain["left_extension"] = dict(decision="none")
        chain["right_extension"] = dict(decision="none")
        if chain["boundary_source"] != "alignment" or chain["n_segments"] == 0:
            continue
        candidate_extensions = []
        if chain["segment_start"] < chain["alignment_start"]:
            candidate_extensions.append(("left_extension", chain["segment_start"], chain["alignment_start"]))
        if chain["segment_end"] > chain["alignment_end"]:
            candidate_extensions.append(("right_extension", chain["alignment_end"], chain["segment_end"]))
        for side, proposed_start, proposed_end in candidate_extensions:
            extension_start = proposed_start
            extension_end = proposed_end
            gaps_in_extension = [(gap_start, gap_end) for gap_chrom, gap_start, gap_end in gap_intervals
                                 if gap_chrom == chain["chrom"] and gap_start < proposed_end and gap_end > proposed_start]
            if gaps_in_extension:
                if side == "left_extension":
                    extension_start = min(proposed_end, max(gap_end for _, gap_end in gaps_in_extension))
                else:
                    extension_end = max(proposed_start, min(gap_start for gap_start, _ in gaps_in_extension))
                print(f"  chain {chain['chain']} {side.replace('_', ' ')} proposed {chain['chrom']}:{proposed_start}-{proposed_end} "
                      f"stops at the first GAP: {chain['chrom']}:{extension_start}-{extension_end}")
            extension = dict(start=extension_start, end=extension_end)
            if extension_end - extension_start < kmer_size:
                extension["decision"] = "not_assessed"
            else:
                extension.update(raw_fractions(tracks, chain["chrom"], [(extension_start, extension_end)], kmer_size)[0])
                extension["raw_class"], extension["line_score"] = classify_raw(
                    extension["shared_fraction"], extension["single_copy_fraction"], qprop_thresh, tmult1_thresh, gmm_model)
                if extension["raw_class"] == "HOMOLOGOUS":
                    extension["decision"] = "restored"
                    if side == "left_extension":
                        chain["final_start"] = extension_start
                    else:
                        chain["final_end"] = extension_end
                else:
                    extension["decision"] = "alignment_boundary_kept"
            chain[side] = extension
            print(f"  chain {chain['chain']} {side.replace('_', ' ')} {chain['chrom']}:{extension_start}-{extension_end} "
                  f"({extension_end - extension_start} bp): "
                  + (f"q={extension['shared_fraction']:.6f}, t={extension['single_copy_fraction']:.6f}, {extension['raw_class']} -> "
                     if "raw_class" in extension else "")
                  + extension["decision"])


def load_windows(windows_tsv):
    """Read chr, start, qprop, tmult1 from the windowed plot table (no header)."""
    windows = []
    with open(windows_tsv) as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            windows.append((cols[0], int(cols[1]), float(cols[3]), float(cols[4])))
    return windows


def classify_windows(windows, qprop_thresh, tmult1_thresh, gmm_model):
    """Class of every window with the rule in effect. No fit.

    GMM rule (model from estimate_gmm.py), x = qprop, y = sqrt(tmult1): homologous when
    homologous_line_a*x + homologous_line_b*y >= homologous_line_c; otherwise ampliconic when
    y < slope*x + boundary_intercept; otherwise ancestral.
    Constant rule: homologous when qprop >= qprop_thresh; otherwise ampliconic when
    tmult1 < tmult1_thresh; otherwise ancestral.
    """
    window_classes = []
    for _, _, qprop, tmult1 in windows:
        if gmm_model is None:
            is_homologous = qprop >= qprop_thresh
            is_ampliconic = tmult1 < tmult1_thresh
        else:
            sqrt_tmult1 = math.sqrt(tmult1)
            is_homologous = (float(gmm_model["homologous_line_a"]) * qprop
                             + float(gmm_model["homologous_line_b"]) * sqrt_tmult1
                             >= float(gmm_model["homologous_line_c"]))
            is_ampliconic = sqrt_tmult1 < float(gmm_model["slope"]) * qprop + float(gmm_model["boundary_intercept"])
        if is_homologous:
            window_classes.append("homologous")
        elif is_ampliconic:
            window_classes.append("ampliconic")
        else:
            window_classes.append("ancestral")
    return window_classes


def density_windows(chains, tracks, density_window_size):
    """Rule 8: the density windows of the kept chains, from the raw counts.

    Window starts are the multiples of density_window_size with
    window start >= chain start and window start + density_window_size <= chain end
    (and <= the number of k-mer start positions of the chromosome).
    A window aggregates density_window_size consecutive k-mer start positions and its two
    fractions have that denominator.
    A window with any invalid k-mer start (own count 0) is omitted.
    Returns windows as (chr, start, shared fraction, single-copy fraction), the layout of load_windows.
    """
    kept_chains = [chain for chain in chains if chain["passes_span"]]
    windows = []
    n_omitted_windows = 0
    for chrom in sorted({chain["chrom"] for chain in kept_chains}):
        window_starts = set()
        for chain in kept_chains:
            if chain["chrom"] != chrom:
                continue
            first_window_start = (chain["final_start"] + density_window_size - 1) // density_window_size * density_window_size
            last_window_end = min(chain["final_end"], tracks.n_positions)
            window_starts.update(range(first_window_start, last_window_end - density_window_size + 1, density_window_size))
        window_starts = sorted(window_starts)
        tracks.load(chrom, [(window_start, window_start + density_window_size) for window_start in window_starts])
        for window_start in window_starts:
            n_valid_kmers, shared_count, single_copy_count = tracks.count_starts(window_start, window_start + density_window_size)
            if n_valid_kmers < density_window_size:
                n_omitted_windows += 1
                continue
            windows.append((chrom, window_start, shared_count / density_window_size, single_copy_count / density_window_size))
    print(f"Density windows of {density_window_size} k-mer starts inside the kept chains: {len(windows)} "
          f"({n_omitted_windows} omitted for an invalid k-mer start)")
    return windows


# Fit each chain independently, then compare complete mixture densities.
# The earlier pooled-window experiment could assign several Gaussian
# components to one biological PAR. Comparing individual components with
# the highest-mean component misclassified the Cattle Y PAR under the
# tested 5% overlap rule. The adopted method therefore compares whole-chain
# distributions, retaining every fitted component and its mixture weight.
#
# The reference PAR is the fitted chain with the highest empirical mean
# shared fraction. Its complete mixture density is the reference, not its
# highest-mean Gaussian component. This design choice does not establish
# that every pooled-model classifier would fail.
def fit_chain_densities(chains, windows, window_classes, window_size):
    """Rule 8, first part: the shared-fraction mixture of every kept chain.

    Observations: qprop of the windows that are Homologous by the window rule and satisfy
    window start >= chain start and window start + window size <= chain end.
    Mixtures with K = 1 .. DENSITY_MAX_COMPONENTS are fitted, as far as the chain has
    DENSITY_MIN_WINDOWS_PER_COMPONENT windows per component, and the lowest BIC is selected.
    A chain with no feasible K gets density None.
    """
    for chain in chains:
        if not chain["passes_span"]:
            continue
        shared_values = np.array([qprop for (window_chr, window_start, qprop, _), window_class in zip(windows, window_classes)
                                  if window_class == "homologous" and window_chr == chain["chrom"]
                                  and window_start >= chain["final_start"] and window_start + window_size <= chain["final_end"]])
        chain["n_density_windows"] = len(shared_values)
        chain["mean_shared"] = float(shared_values.mean()) if len(shared_values) else None
        chain["candidate_bic"] = {}
        chain["density"] = None
        largest_k = min(DENSITY_MAX_COMPONENTS, len(shared_values) // DENSITY_MIN_WINDOWS_PER_COMPONENT)
        for n_components in range(1, largest_k + 1):
            fitted = GaussianMixture(n_components=n_components, **DENSITY_GMM_SETTINGS).fit(shared_values.reshape(-1, 1))
            if not fitted.converged_:
                raise RuntimeError(f"Chain {chain['chain']}: the {n_components}-component mixture did not converge")
            candidate_bic = float(fitted.bic(shared_values.reshape(-1, 1)))
            chain["candidate_bic"][n_components] = candidate_bic
            if chain["density"] is None or candidate_bic < chain["density"]["bic"]:
                chain["density"] = dict(n_components=n_components, bic=candidate_bic,
                                        weights=fitted.weights_.tolist(), means=fitted.means_[:, 0].tolist(),
                                        sds=np.sqrt(fitted.covariances_[:, 0, 0]).tolist())


def mixture_bin_mass(density, bin_starts, bin_ends):
    """Probability mass of an untruncated Gaussian mixture in every bin [bin start, bin end]."""
    bin_starts = np.asarray(bin_starts)[:, None]
    bin_ends = np.asarray(bin_ends)[:, None]
    means = np.array(density["means"])
    sds = np.array(density["sds"])
    # The survival function is used right of a component mean, the CDF left of it, so that
    # neither tail is lost to cancellation.
    component_mass = np.where(bin_starts > means,
                              norm.sf(bin_starts, means, sds) - norm.sf(bin_ends, means, sds),
                              norm.cdf(bin_ends, means, sds) - norm.cdf(bin_starts, means, sds))
    return np.maximum(component_mass @ np.array(density["weights"]), 0)


def mixture_overlap(density_a, density_b):
    """Overlap of two mixture densities, integral of min(f, g), from bin masses.

    Bin edges: a regular grid over OVERLAP_RANGE plus, between every pair of neighbouring knots,
    a fine local grid. Knots are 0, 1 and every component mean +/- the multiples of its SD in
    OVERLAP_KNOT_SD_MULTIPLES, clipped to [0, 1]. Narrow components are resolved by the local grids.
    """
    if density_a == density_b:
        return 1.0
    knots = [0.0, 1.0]
    for density in (density_a, density_b):
        knots.extend((np.array(density["means"]) + OVERLAP_KNOT_SD_MULTIPLES[:, None] * np.array(density["sds"])).ravel())
    knots = np.unique(np.clip(knots, 0, 1))
    local_edges = np.concatenate([np.linspace(left_knot, right_knot, OVERLAP_LOCAL_EDGES)
                                  for left_knot, right_knot in zip(knots[:-1], knots[1:])])
    edges = np.unique(np.r_[np.linspace(OVERLAP_RANGE[0], OVERLAP_RANGE[1], OVERLAP_GLOBAL_EDGES), local_edges])
    mass_a = mixture_bin_mass(density_a, edges[:-1], edges[1:])
    mass_b = mixture_bin_mass(density_b, edges[:-1], edges[1:])
    return float(np.minimum(mass_a, mass_b).sum())


def label_chains(chains):
    """Rule 8, second part: PAR or HOMOLOGOUS for every kept chain, per chromosome.

    Reference chain: highest mean of the shared values used for its mixture. It is PAR.
    Other chains: PAR when the overlap with the reference mixture is > PAR_OVERLAP_CUTOFF.
    A chain without a mixture is unsupported: it is HOMOLOGOUS, never PAR, and label_basis says so.
    """
    for chrom in sorted({chain["chrom"] for chain in chains}):
        kept_chains = [chain for chain in chains if chain["chrom"] == chrom and chain["passes_span"]]
        supported_chains = [chain for chain in kept_chains if chain["density"] is not None]
        reference_chain = max(supported_chains, key=lambda chain: chain["mean_shared"]) if supported_chains else None
        for chain in kept_chains:
            chain["reference_chain"] = reference_chain["chain"] if reference_chain is not None else None
            chain["overlap"] = None
            if chain["density"] is None:
                chain["label"] = "HOMOLOGOUS"
                chain["label_basis"] = "unsupported_no_mixture"
            elif chain is reference_chain:
                chain["label"] = "PAR"
                chain["label_basis"] = "reference_chain"
                chain["overlap"] = 1.0
            else:
                chain["overlap"] = mixture_overlap(chain["density"], reference_chain["density"])
                chain["label"] = "PAR" if chain["overlap"] > PAR_OVERLAP_CUTOFF else "HOMOLOGOUS"
                chain["label_basis"] = "overlap_with_reference"
    return sorted((chain["chrom"], chain["final_start"], chain["final_end"], chain["label"])
                  for chain in chains if chain["passes_span"])


def subtract_gap_intervals(annotation, gap_intervals):
    """Rule 10: the chain intervals without their GAP parts, each piece with the chain label."""
    pieces = []
    for chrom, start, end, label in annotation:
        remaining = [(start, end)]
        for gap_chrom, gap_start, gap_end in gap_intervals:
            if gap_chrom != chrom:
                continue
            next_remaining = []
            for piece_start, piece_end in remaining:
                if gap_end <= piece_start or gap_start >= piece_end:
                    next_remaining.append((piece_start, piece_end))
                    continue
                if piece_start < gap_start:
                    next_remaining.append((piece_start, gap_start))
                if gap_end < piece_end:
                    next_remaining.append((gap_end, piece_end))
            remaining = next_remaining
        pieces.extend((chrom, piece_start, piece_end, label) for piece_start, piece_end in remaining)
    return sorted(pieces)


def split_class_bed(class_bed, annotation):
    """Cut the minimap2 intervals out of the k-mer segmentation.

    Returns the ANCESTRAL / AMPLICONIC / GAP rows left outside the intervals and, separately,
    the pieces of k-mer PAR / TRANSPOSED segments left outside the intervals.
    The intervals come without their GAP parts (subtract_gap_intervals), so GAP rows stay whole.
    """
    kept_rows = []
    leftover_pieces = []
    with open(class_bed) as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            pieces = [(int(cols[1]), int(cols[2]))]
            for chrom, start, end, _ in annotation:
                if chrom != cols[0]:
                    continue
                remaining = []
                for piece_start, piece_end in pieces:
                    if end <= piece_start or start >= piece_end:
                        remaining.append((piece_start, piece_end))
                        continue
                    if piece_start < start:
                        remaining.append((piece_start, start))
                    if end < piece_end:
                        remaining.append((end, piece_end))
                pieces = remaining
            for piece_start, piece_end in pieces:
                if cols[3] in ("PAR", "TRANSPOSED"):
                    leftover_pieces.append([cols[0], piece_start, piece_end])
                else:
                    kept_rows.append([cols[0], piece_start, piece_end, cols[3]])
    return kept_rows, leftover_pieces


def classify_leftover_pieces(pieces, chains, tracks, kmer_size, tmult1_thresh, gmm_model):
    """Rule 9: ANCESTRAL or AMPLICONIC for every Homologous segment piece left outside the chains.

    A piece inside a segment extension that was assessed and not restored takes the raw class of
    that extension. Any other piece is decided on its own raw fractions (k-mers entirely inside it):
    constants: tmult1 < tmult1_thresh -> AMPLICONIC, else ANCESTRAL.
    GMM model: sqrt(tmult1) < slope * qprop + boundary_intercept, or
    tmult1 < LEFTOVER_AMPLICONIC_TMULT1 -> AMPLICONIC, else ANCESTRAL.
    Returns one record per piece: chr, start, end, class, source, qprop, tmult1.
    """
    rejected_extensions = [(chain["chrom"], extension["start"], extension["end"], extension["raw_class"])
                           for chain in chains if chain["passes_span"]
                           for extension in (chain["left_extension"], chain["right_extension"])
                           if extension["decision"] == "alignment_boundary_kept"]
    pieces_by_chrom = {}
    for piece in pieces:
        pieces_by_chrom.setdefault(piece[0], []).append(piece)
    piece_records = []
    for chrom, chrom_pieces in pieces_by_chrom.items():
        features = raw_fractions(tracks, chrom, [(start, end) for _, start, end in chrom_pieces], kmer_size)
        for (_, piece_start, piece_end), piece_features in zip(chrom_pieces, features):
            piece_qprop = piece_features["shared_fraction"]
            piece_tmult1 = piece_features["single_copy_fraction"]
            containing_extensions = [raw_class for extension_chrom, extension_start, extension_end, raw_class in rejected_extensions
                                     if extension_chrom == chrom and extension_start <= piece_start and piece_end <= extension_end]
            if containing_extensions:
                label = containing_extensions[0]
                source = "rejected_extension"
            else:
                if gmm_model is None:
                    is_ampliconic = piece_tmult1 < tmult1_thresh
                else:
                    below_line = (math.sqrt(piece_tmult1)
                                  < float(gmm_model["slope"]) * piece_qprop + float(gmm_model["boundary_intercept"]))
                    is_ampliconic = below_line or piece_tmult1 < LEFTOVER_AMPLICONIC_TMULT1
                label = "AMPLICONIC" if is_ampliconic else "ANCESTRAL"
                source = "own_raw_fractions"
            piece_records.append(dict(chrom=chrom, start=piece_start, end=piece_end, label=label, source=source,
                                      n_kmers=piece_features["n_kmers"], qprop=piece_qprop, tmult1=piece_tmult1))
            print(f"  leftover {chrom}:{piece_start}-{piece_end} ({piece_end - piece_start} bp, {piece_features['n_kmers']} k-mers): "
                  f"qprop={piece_qprop:.4f}, tmult1={piece_tmult1:.4f} -> {label} ({source})")
    return piece_records


def assemble_class_rows(kept_rows, leftover_rows, short_pieces, annotation):
    """Final class rows covering the chromosome.

    kept_rows and leftover_rows carry their class. annotation rows are the minimap2 intervals.
    A short piece (shorter than the k-mer) takes the class of the row next to it: the left
    neighbour when that is not a minimap2 interval, else the right neighbour when that is not
    a minimap2 interval, else the left neighbour (the right one at a chromosome start).
    A GAP row is not a neighbour for this rule: class - short piece - GAP gives class, and
    GAP - short piece - class gives class. The GAP row keeps its coordinates.
    """
    rows = ([row + ["segment"] for row in kept_rows] + [row + ["segment"] for row in leftover_rows]
            + [[chrom, start, end, None, "short"] for chrom, start, end in short_pieces]
            + [[chrom, start, end, label, "interval"] for chrom, start, end, label in annotation])
    chrom_order = {}
    for row in sorted(rows, key=lambda r: r[1]):
        if row[4] != "interval":
            chrom_order.setdefault(row[0], len(chrom_order))
    # A chromosome covered entirely by minimap2 intervals has no other row. It is ordered after
    # the chromosomes above, which keep the order they had.
    for row in sorted(rows, key=lambda r: r[1]):
        chrom_order.setdefault(row[0], len(chrom_order))
    rows.sort(key=lambda r: (chrom_order[r[0]], r[1]))
    for left, right in zip(rows, rows[1:]):
        if left[0] == right[0] and left[2] != right[1]:
            raise RuntimeError(f"Class rows are not contiguous at {left[0]}:{left[2]} / {right[1]}")
    for row_index, row in enumerate(rows):
        if row[4] != "short":
            continue
        left = rows[row_index - 1] if row_index > 0 and rows[row_index - 1][0] == row[0] else None
        right = rows[row_index + 1] if row_index + 1 < len(rows) and rows[row_index + 1][0] == row[0] else None
        if left is not None and left[3] == "GAP":
            left = None
        if right is not None and right[3] == "GAP":
            right = None
        if left is not None and left[4] != "interval":
            row[3] = left[3]
        elif right is not None and right[4] == "segment":
            row[3] = right[3]
        elif left is not None:
            row[3] = left[3]
        else:
            row[3] = right[3]
        print(f"  short piece {row[0]}:{row[1]}-{row[2]} ({row[2] - row[1]} bp) joined to its neighbour -> {row[3]}")
    return remerge(rows)


def table_value(value):
    """Text of one table cell: NA for None, repr for floats (exact round trip), str otherwise."""
    if value is None:
        return "NA"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_alignment_table(table_path, records):
    columns = ["id", "row", "q_name", "q_start", "q_end", "strand", "t_name", "t_start", "t_end", "identity_pct",
               "passes_span", "n_kmers", "n_valid_kmers", "shared_count", "single_copy_count", "shared_fraction", "single_copy_fraction",
               "line_score", "raw_class", "chain"]
    header = ["alignment", "input_PAF_row", "query_chromosome", "query_start", "query_end", "strand",
              "target_chromosome", "target_start", "target_end", "identity_pct",
              "passes_span_filter", "n_kmers", "n_valid_kmers", "shared_count", "single_copy_count", "shared_fraction", "single_copy_fraction",
              "homologous_rule_score", "raw_class", "chain"]
    with open(table_path, "w") as f:
        f.write("\t".join(header) + "\n")
        for record in records:
            cells = [record.get(column) for column in columns]
            cells[columns.index("passes_span")] = "yes" if record["passes_span"] else "no"
            f.write("\t".join(table_value(cell) for cell in cells) + "\n")


def write_chain_table(table_path, chains):
    header = ["chain", "chromosome", "n_alignments", "n_segments", "members",
              "alignment_start", "alignment_end", "segment_start", "segment_end",
              "provisional_start", "provisional_end", "provisional_span", "passes_span_filter"]
    for side in ("left", "right"):
        header += [f"{side}_extension_start", f"{side}_extension_end", f"{side}_extension_n_kmers",
                   f"{side}_extension_shared_count", f"{side}_extension_single_copy_count",
                   f"{side}_extension_shared_fraction", f"{side}_extension_single_copy_fraction",
                   f"{side}_extension_homologous_rule_score",
                   f"{side}_extension_raw_class", f"{side}_extension_decision"]
    header += ["final_start", "final_end", "n_density_windows", "mean_shared"]
    header += [f"bic_K{n_components}" for n_components in range(1, DENSITY_MAX_COMPONENTS + 1)]
    header += ["selected_K", "mixture_weights", "mixture_means", "mixture_sds",
               "reference_chain", "overlap_with_reference", "label", "label_basis"]
    with open(table_path, "w") as f:
        f.write("\t".join(header) + "\n")
        for chain in chains:
            cells = [chain["chain"], chain["chrom"], chain["n_alignments"], chain["n_segments"], ",".join(chain["members"]),
                     chain["alignment_start"], chain["alignment_end"], chain["segment_start"], chain["segment_end"],
                     chain["provisional_start"], chain["provisional_end"],
                     chain["provisional_end"] - chain["provisional_start"], "yes" if chain["passes_span"] else "no"]
            if not chain["passes_span"]:
                cells += [None] * (len(header) - len(cells) - 2) + ["REJECTED_SPAN", "span_filter"]
            else:
                for side in ("left_extension", "right_extension"):
                    extension = chain[side]
                    cells += [extension.get("start"), extension.get("end"), extension.get("n_kmers"),
                              extension.get("shared_count"), extension.get("single_copy_count"),
                              extension.get("shared_fraction"), extension.get("single_copy_fraction"),
                              extension.get("line_score"),
                              extension.get("raw_class"), extension["decision"]]
                cells += [chain["final_start"], chain["final_end"], chain["n_density_windows"], chain["mean_shared"]]
                cells += [chain["candidate_bic"].get(n_components) for n_components in range(1, DENSITY_MAX_COMPONENTS + 1)]
                density = chain["density"]
                if density is None:
                    cells += [None, None, None, None]
                else:
                    cells += [density["n_components"]] + [",".join(repr(value) for value in density[key])
                                                         for key in ("weights", "means", "sds")]
                cells += [chain["reference_chain"], chain["overlap"], chain["label"], chain["label_basis"]]
            f.write("\t".join(table_value(cell) for cell in cells) + "\n")


def write_leftover_table(table_path, piece_records):
    with open(table_path, "w") as f:
        f.write("chr\tstart\tend\tn_kmers\tqprop\ttmult1\tclass\tsource\n")
        for piece in piece_records:
            f.write(f"{piece['chrom']}\t{piece['start']}\t{piece['end']}\t{piece['n_kmers']}\t{piece['qprop']!r}\t{piece['tmult1']!r}"
                    f"\t{piece['label']}\t{piece['source']}\n")


def main():
    parser = argparse.ArgumentParser(description="PAR and other homologous regions from minimap2 alignments and k-mer segments")
    parser.add_argument("--paf", required=True, help="minimap2 PAF from: minimap2 <amplicover query.fasta> <amplicover target.fasta>")
    parser.add_argument("--alignment-command", required=True, help="The minimap2 command that wrote the PAF, recorded in the provenance table")
    parser.add_argument("--windows", required=True,
                        help="Windowed plot table of the target chromosome, the input of the model fit. Recorded in the provenance table, not read")
    parser.add_argument("--window-size", type=int, required=True,
                        help="Sliding window size of the plot table (bp). Recorded in the provenance table")
    parser.add_argument("--density-window-size", type=int, default=5000,
                        help="Window of the final per-chain density fit, in k-mer start positions, recomputed from the raw counts "
                             "(default: 5000). Separate from --window-size")
    parser.add_argument("--output-prefix", required=True,
                        help="Prefix of .filtered.paf, .alignments.tsv, .chains.tsv, .bed, .leftover.tsv and .provenance.tsv")
    parser.add_argument("--class-bed", required=True, help="k-mer segmentation BED written by region_classifier.py")
    parser.add_argument("--output-bed", required=True, help="Final class BED")
    parser.add_argument("--query-target-dump", required=True, help="Unsmoothed dump bedGraph: count in the query of the k-mer starting at each target position")
    parser.add_argument("--target-target-dump", required=True, help="Unsmoothed dump bedGraph: count in the target of the k-mer starting at each target position")
    parser.add_argument("--kmer", type=int, required=True, help="K-mer size of the dump files")
    parser.add_argument("--qprop-thresh", type=float, required=True, help="Homologous threshold of the constant rule")
    parser.add_argument("--tmult1-thresh", type=float, required=True, help="Ampliconic threshold of the constant rule")
    parser.add_argument("--gmm-model", required=False, default=None,
                        help="GMM model TSV from estimate_gmm.py. When given, the raw classes, the window classes and the leftover pieces follow its fitted lines")
    parser.add_argument("--chain-gap", type=int, default=100000,
                        help="Maximum gap between Homologous alignments and segments joined into one chain, bp (default: 100000)")
    parser.add_argument("--min-interval-length", type=int, default=100000,
                        help="Minimum span of a chain, bp (default: 100000)")
    args = parser.parse_args()

    gmm_model = None
    if args.gmm_model is not None:
        gmm_model = load_gmm_model(args.gmm_model)
    print(f"Minimum alignment span (query and target): {MIN_SPAN} bp")
    print(f"Maximum chaining gap: {args.chain_gap} bp")
    print(f"Minimum chain span: {args.min_interval_length} bp")
    print(f"Density windows: {args.density_window_size} k-mer starts, from the raw counts")
    print(f"PAR when the density overlap with the reference chain is > {PAR_OVERLAP_CUTOFF}")
    if gmm_model is None:
        print(f"Class rule: constants (qprop >= {args.qprop_thresh}, tmult1 < {args.tmult1_thresh})")
    else:
        print(f"Class rule: fitted lines from {args.gmm_model}")

    # One pair of raw count tracks. The dump files hold the target chromosome.
    raw_tracks = RawCountTracks(args.target_target_dump, args.query_target_dump)

    records, qualifying_lines = read_alignment_records(args.paf)
    classify_alignments(records, raw_tracks, args.kmer, args.qprop_thresh, args.tmult1_thresh, gmm_model)
    segments = read_homologous_segments(args.class_bed)
    gap_intervals = read_gap_intervals(args.class_bed)
    chains = chain_homologous_intervals(records, segments, args.chain_gap, args.min_interval_length)
    restore_segment_extensions(chains, raw_tracks, args.kmer, args.qprop_thresh, args.tmult1_thresh, gmm_model, gap_intervals)

    chain_windows = density_windows(chains, raw_tracks, args.density_window_size)
    chain_window_classes = classify_windows(chain_windows, args.qprop_thresh, args.tmult1_thresh, gmm_model)
    fit_chain_densities(chains, chain_windows, chain_window_classes, args.density_window_size)
    annotation = label_chains(chains)

    for chain in chains:
        if not chain["passes_span"]:
            print(f"  chain {chain['chain']}: {chain['chrom']}:{chain['provisional_start']}-{chain['provisional_end']} "
                  f"({chain['provisional_end'] - chain['provisional_start']} bp, {chain['n_alignments']} alignment(s), "
                  f"{chain['n_segments']} segment(s)) rejected by the span filter")
            continue
        density_text = ("no mixture" if chain["density"] is None
                        else f"K={chain['density']['n_components']}, mean shared={chain['mean_shared']:.6f}")
        overlap_text = "NA" if chain["overlap"] is None else f"{chain['overlap']:.6f}"
        print(f"  chain {chain['chain']}: {chain['chrom']}:{chain['final_start']}-{chain['final_end']} "
              f"({chain['final_end'] - chain['final_start']} bp, {chain['n_alignments']} alignment(s), {chain['n_segments']} segment(s)), "
              f"{chain['n_density_windows']} window(s), {density_text}, reference chain {chain['reference_chain']}, "
              f"overlap={overlap_text} -> {chain['label']} ({chain['label_basis']})")
        if chain["label_basis"] == "unsupported_no_mixture":
            print(f"WARNING: chain {chain['chain']} ({chain['chrom']}:{chain['final_start']}-{chain['final_end']}) has "
                  f"{chain['n_density_windows']} Homologous window(s) entirely inside it, too few for a mixture. "
                  f"It is written as HOMOLOGOUS and was not compared with the reference chain.", file=sys.stderr)

    # The GAP mask overrides the chain label: the class rows use the chain intervals without their GAP parts.
    class_annotation = subtract_gap_intervals(annotation, gap_intervals)
    kept_rows, leftover_pieces = split_class_bed(args.class_bed, class_annotation)
    short_pieces = [piece for piece in leftover_pieces if piece[2] - piece[1] < args.kmer]
    measured_pieces = [piece for piece in leftover_pieces if piece[2] - piece[1] >= args.kmer]
    piece_records = classify_leftover_pieces(measured_pieces, chains, raw_tracks, args.kmer, args.tmult1_thresh, gmm_model)
    leftover_rows = [[piece["chrom"], piece["start"], piece["end"], piece["label"]] for piece in piece_records]

    with open(args.output_prefix + ".filtered.paf", "w") as f:
        f.writelines(qualifying_lines)
    write_alignment_table(args.output_prefix + ".alignments.tsv", records)
    write_chain_table(args.output_prefix + ".chains.tsv", chains)
    write_leftover_table(args.output_prefix + ".leftover.tsv", piece_records)
    with open(args.output_prefix + ".bed", "w") as f:
        for chrom, start, end, label in annotation:
            f.write(f"{chrom}\t{start}\t{end}\t{label}\n")
    with open(args.output_prefix + ".provenance.tsv", "w") as f:
        for key, value in [("alignment_command", args.alignment_command), ("paf", args.paf),
                           ("windows", args.windows), ("window_size", args.window_size),
                           ("density_window_size", args.density_window_size),
                           ("class_bed", args.class_bed), ("own_count_dump", args.target_target_dump),
                           ("partner_count_dump", args.query_target_dump), ("kmer", args.kmer),
                           ("gmm_model", args.gmm_model if args.gmm_model is not None else "none"),
                           ("qprop_thresh", args.qprop_thresh), ("tmult1_thresh", args.tmult1_thresh),
                           ("min_alignment_span", MIN_SPAN), ("chain_gap", args.chain_gap),
                           ("min_chain_span", args.min_interval_length),
                           ("density_max_components", DENSITY_MAX_COMPONENTS),
                           ("density_min_windows_per_component", DENSITY_MIN_WINDOWS_PER_COMPONENT),
                           ("density_gmm_settings", ", ".join(f"{name}={value}" for name, value in DENSITY_GMM_SETTINGS.items())),
                           ("par_overlap_cutoff", PAR_OVERLAP_CUTOFF),
                           ("overlap_range", f"{OVERLAP_RANGE[0]},{OVERLAP_RANGE[1]}"),
                           ("overlap_global_edges", OVERLAP_GLOBAL_EDGES), ("overlap_local_edges", OVERLAP_LOCAL_EDGES),
                           ("leftover_ampliconic_tmult1", LEFTOVER_AMPLICONIC_TMULT1 if gmm_model is not None else "not used")]:
            f.write(f"{key}\t{value}\n")
    print(f"Outputs written with prefix {args.output_prefix}")

    write_output(assemble_class_rows(kept_rows, leftover_rows, short_pieces, class_annotation), args.output_bed)


if __name__ == "__main__":
    main()
