#!/bin/bash
# Profile one scenario at one size with rocprofv3, then summarize.
#
#   ./run_rocprof.sh SCENARIO_JSON SIZE_BYTES [ITERS]
#
# SCENARIO_JSON names the collective, the kernels around it and how often it runs
# in one sequence; see the top of rocprof_worker.py. ITERS is the number of timed
# sequences.
# Environment: NPROC (8), WARMUPS (20), SYNC_EVERY (10),
#              OUT (the output directory; default OUT_ROOT/SCENARIONAME_SIZE[_graph][_noprof]_TIMESTAMP,
#              SCENARIONAME is the file name of the scenario without .json),
#              OUT_ROOT (default /workspace/collectives if /workspace exists, else rocprof_out;
#              in the container /workspace is the home directory, so results outlive the node),
#              GRAPH (0), DISTINCT_INPUTS (1),
#              KERNEL_REGEX (passed to the summary),
#              PROFILER (1; 0 runs the same torchrun without rocprofv3, to compare the
#              wall-clock line of the worker with and without the profiler).
# Exit codes: 0 done, 3 the backend declined the size (no results), else a failure.
set -u

SCENARIO=${1:?usage: run_rocprof.sh SCENARIO_JSON SIZE_BYTES [ITERS]}
SIZE=${2:?usage: run_rocprof.sh SCENARIO_JSON SIZE_BYTES [ITERS]}
ITERS=${3:-100}
NPROC=${NPROC:-8}
WARMUPS=${WARMUPS:-20}
SYNC_EVERY=${SYNC_EVERY:-10}
GRAPH=${GRAPH:-0}
DISTINCT_INPUTS=${DISTINCT_INPUTS:-1}
PROFILER=${PROFILER:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
SUFFIX=""
[[ "$GRAPH" == 1 ]] && SUFFIX="_graph"
[[ "$PROFILER" != 1 ]] && SUFFIX="${SUFFIX}_noprof"
if [[ -z "${OUT_ROOT:-}" ]]; then
  if [[ -d /workspace ]]; then OUT_ROOT=/workspace/collectives; else OUT_ROOT=rocprof_out; fi
fi
# A time stamp in the name, so a rerun never deletes an earlier result.
NAME=$(basename "$SCENARIO" .json)
OUT=${OUT:-$OUT_ROOT/${NAME}_${SIZE}${SUFFIX}_$(date +%Y%m%d_%H%M%S)}

rm -rf "$OUT"
mkdir -p "$OUT"
echo "results: $OUT"

# One process per GPU, all under the profiler: rocprofv3 writes one
# *kernel_trace.csv per process. csv is for the summary, pftrace for Perfetto.
PROF=()
if [[ "$PROFILER" == 1 ]]; then
  PROF=(rocprofv3 --kernel-trace --output-format csv pftrace --output-directory "$OUT" --)
fi
"${PROF[@]}" \
  torchrun --nproc_per_node="$NPROC" "$HERE/rocprof_worker.py" \
    --scenario "$SCENARIO" --size "$SIZE" -n "$ITERS" \
    --warmups "$WARMUPS" --sync-every "$SYNC_EVERY" --out-dir "$OUT" \
    --graph "$GRAPH" --distinct-inputs "$DISTINCT_INPUTS" \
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

if [[ "$PROFILER" != 1 ]]; then
  echo "no profiler: the wall-clock line above and $OUT/wallclock.json are the result"
  exit 0
fi

python3 "$HERE/summarize_rocprof.py" "$OUT" ${KERNEL_REGEX:+--kernel-regex "$KERNEL_REGEX"} \
  --per-call "$OUT/per_call.csv"
echo "Perfetto: open the *.pftrace files under $OUT at https://ui.perfetto.dev"
