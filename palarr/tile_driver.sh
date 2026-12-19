#!/bin/bash
# tile_driver.sh — one region: slice -> minimap -> auto copy-number -> tiling DP -> QC figure
# usage: tile_driver.sh <prefix> <Y_fasta> <contig> <start> <end> <arms.fasta> [outdir] [k] [threads] [remap query coverage]
set -euo pipefail

PREFIX="$1"; YFA="$2"; CTG="$3"; START="$4"; END="$5"; ARMS="$6"; OUT="${7:-.}"; K="${8:-21}"; THREADS="${9:-8}"

PYDIR="$(cd "$(dirname "$0")" && pwd)"   # this script's dir (co-located est_copynum/tile_dp)
MIN_ID=0.80; TAU="${10:-0.80}"; DELTA=0
MM2_OPTS="-c -x asm20 -k 15 -r 5000,100000 --secondary=yes -N 500 -p 0.1"

YFA=$(realpath "$YFA")
ARMS=$(realpath "$ARMS")
mkdir -p "$OUT"; cd "$OUT"

# 1. region slice (python; softmask/case preserved; faidx unreliable on these fastas)
python3 - "$YFA" "$CTG" "$START" "$END" "${PREFIX}.region.fa" <<'PY'
import sys
fa, ctg, s, e, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
parts = []; grab = False
for ln in open(fa):
    if ln.startswith('>'): grab = (ln[1:].split()[0] == ctg); continue
    if grab: parts.append(ln.strip())
sub = ''.join(parts)[s:e]
with open(out, 'w') as o:
    o.write(f">{ctg}_{s}_{e}\n")
    for i in range(0, len(sub), 80): o.write(sub[i:i+80] + "\n")
PY

# 2. minimap2 arms -> region
minimap2 $MM2_OPTS -t "$THREADS" "${PREFIX}.region.fa" "$ARMS" > "${PREFIX}.paf" 2> "${PREFIX}.mm2.log"

# 3. automatic copy number (arm-unique k-mer peak) + call figure
#    est_copynum exits 42 on "no significant peak" = not a tandem array (e.g. a lone pair) -> skip-code 42
EST=$(python3 "$PYDIR/est_copynum.py" -k $K --region "${PREFIX}.region.fa" --arms "$ARMS" --out_fig "${PREFIX}.copynum.png") && rc=0 || rc=$?
if [ "$rc" -eq 0 ]; then
      echo "$EST"
      N=$(echo "$EST" | awk '$1=="COPY_NUMBER_N"{print $2}')
elif [ "$rc" -eq 42 ]; then
      echo "[NO_PALARRAY] est_copynum: no significant peak -> not a tandem array; skip region"
      exit 42
else  
      echo "[FATAL] est_copynum failed (exit $rc)" >&2
      exit "$rc"
fi


# 4. tiling DP (count = N) -> reference BED + per-copy FASTA
python3 "$PYDIR/tile_dp.py" --paf "${PREFIX}.paf" --region "${PREFIX}.region.fa" -N "$N" \
    --min_id $MIN_ID --tau $TAU --delta $DELTA --chrom "$CTG" --offset "$START" \
    --out_prefix "$PREFIX"

# 0-copy fallback: tiling produced nothing -> keep original arms so sibeliaz continues
[ -s "${PREFIX}.tiled.fa" ] || { echo "[FALLBACK] 0 copies tiled -> using original arms ($ARMS)"; cp "$ARMS" "${PREFIX}.tiled.fa"; }

echo "DONE $PREFIX  (N=$N):  ${PREFIX}.tiled.bed / .tiled.fa / .copynum.png"
