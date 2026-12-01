#!/bin/bash
# Profile one all-reduce backend at one size with rocprofv3, then summarize.
#
#   ./run_rocprof.sh BACKEND SIZE_BYTES [ITERS]
#
# BACKEND is a name from `python3 rocprof_worker.py --list`.
# Environment: NPROC (8), WARMUPS (20), SYNC_EVERY (10), OUT (rocprof_out/BACKEND_SIZE[_graph]),
#              GRAPH (0), INGRAPH_CALLS (10), DISTINCT_INPUTS (1),
#              PRE_KERNEL (one kernel before each all-reduce, see rocprof_worker.py --help),
#              KERNEL_REGEX (passed to the summary).
# Exit codes: 0 done, 3 the backend declined the size (no results), else a failure.
set -u

BACKEND=${1:?usage: run_rocprof.sh BACKEND SIZE_BYTES [ITERS]}
SIZE=${2:?usage: run_rocprof.sh BACKEND SIZE_BYTES [ITERS]}
ITERS=${3:-100}
NPROC=${NPROC:-8}
WARMUPS=${WARMUPS:-20}
SYNC_EVERY=${SYNC_EVERY:-10}
GRAPH=${GRAPH:-0}
INGRAPH_CALLS=${INGRAPH_CALLS:-10}
DISTINCT_INPUTS=${DISTINCT_INPUTS:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
if [[ "$GRAPH" == 1 ]]; then
  OUT=${OUT:-rocprof_out/${BACKEND}_${SIZE}_graph}
else
  OUT=${OUT:-rocprof_out/${BACKEND}_${SIZE}}
fi

rm -rf "$OUT"
mkdir -p "$OUT"

# One process per GPU, all under the profiler: rocprofv3 writes one
# *kernel_trace.csv per process. csv is for the summary, pftrace for Perfetto.
rocprofv3 --kernel-trace --output-format csv pftrace --output-directory "$OUT" -- \
  torchrun --nproc_per_node="$NPROC" "$HERE/rocprof_worker.py" \
    --backend "$BACKEND" --size "$SIZE" -n "$ITERS" \
    --warmups "$WARMUPS" --sync-every "$SYNC_EVERY" --out-dir "$OUT" \
    --graph "$GRAPH" --ingraph-calls "$INGRAPH_CALLS" --distinct-inputs "$DISTINCT_INPUTS" \
    ${PRE_KERNEL:+--pre-kernel "$PRE_KERNEL"} \
  2>&1 | tee "$OUT/worker.log"
status=${PIPESTATUS[0]}

if [[ -f "$OUT/declined.txt" ]]; then
  echo "declined, no results: $(cat "$OUT/declined.txt")"
  exit 3
fi
if (( status != 0 )); then
  echo "failed with exit code $status, see $OUT/worker.log" >&2
  exit "$status"
fi

python3 "$HERE/summarize_rocprof.py" "$OUT" ${KERNEL_REGEX:+--kernel-regex "$KERNEL_REGEX"} \
  --per-call "$OUT/per_call.csv"
echo "Perfetto: open the *.pftrace files under $OUT at https://ui.perfetto.dev"
