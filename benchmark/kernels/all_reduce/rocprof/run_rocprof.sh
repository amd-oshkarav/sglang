#!/bin/bash
# Profile one all-reduce backend at one size with rocprofv3, then summarize.
#
#   ./run_rocprof.sh BACKEND SIZE_BYTES [ITERS]
#
# BACKEND is a name from `python3 rocprof_worker.py --list`.
# Environment: NPROC (8), WARMUPS (20), SYNC_EVERY (10), OUT (rocprof_out/BACKEND_SIZE),
#              KERNEL_REGEX (passed to the summary).
# Exit codes: 0 done, 3 the backend declined the size (no results), else a failure.
set -u

BACKEND=${1:?usage: run_rocprof.sh BACKEND SIZE_BYTES [ITERS]}
SIZE=${2:?usage: run_rocprof.sh BACKEND SIZE_BYTES [ITERS]}
ITERS=${3:-100}
NPROC=${NPROC:-8}
WARMUPS=${WARMUPS:-20}
SYNC_EVERY=${SYNC_EVERY:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-rocprof_out/${BACKEND}_${SIZE}}

rm -rf "$OUT"
mkdir -p "$OUT"

# One process per GPU, all under the profiler: rocprofv3 writes one
# *kernel_trace.csv per process. csv is for the summary, pftrace for Perfetto.
rocprofv3 --kernel-trace --output-format csv pftrace --output-directory "$OUT" -- \
  torchrun --nproc_per_node="$NPROC" "$HERE/rocprof_worker.py" \
    --backend "$BACKEND" --size "$SIZE" -n "$ITERS" \
    --warmups "$WARMUPS" --sync-every "$SYNC_EVERY" --out-dir "$OUT" \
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
