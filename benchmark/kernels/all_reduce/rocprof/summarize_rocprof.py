"""Summarize the rocprofv3 kernel traces of one rocprof_worker.py run.

    python3 summarize_rocprof.py OUT_DIR
    python3 summarize_rocprof.py OUT_DIR --list-kernels

OUT_DIR holds one ``*kernel_trace.csv`` per process (one per rank) and the
``run.json`` the worker wrote. The i-th all-reduce call of every rank is one
logical all-reduce. A sequence of the scenario holds n_iter all-reduce calls, and
every call of the timed sequence (or replay, in graph mode) counts, so one run
gives n_iter timed calls per rank. For each call, over the ranks:

  slowest_us         the longest kernel time of any rank. A rank that arrived
                     early waits for the others inside its kernel, so this
                     includes the wait.
  last_start_to_end  the latest end of any rank minus the latest start of any
                     rank: the time from the moment every rank is in the kernel
                     to the moment the last rank is done. The two can come from
                     different ranks.
  start_spread_us    the last start minus the first start: how far apart the
                     ranks arrived.

The first call after each barrier is dropped, because it absorbs the release
skew of the barrier, which is not arrival skew of the workload. The worker
makes a barrier every --sync-every sequences (replays in graph mode), and only
the first call of that block counts as first. Use --keep-barrier-calls to keep it.

Each is reported as the median over the timed calls. Timestamps of different
processes are assumed comparable, which holds on one node if rocprofv3 uses one
clock for all of them. Not checked.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter

# The kernel names of each collective, which is named by its full class name.
# Seen in traces: quickreduce::allreduce_... for QuickAllReduce and
# cross_device_reduce_2stage for SGLang's CustomAllreduce. The AITER CustomAllreduce
# is assumed to name its kernels like SGLang's (not verified). CustomAllReduceV2
# has no pattern yet, its kernel names were not seen, so it takes the fallback.
# A pattern as short as "reduce" would also match the mock at::native::reduce_kernel
# of a scenario, so pass --kernel-regex for a collective without a pattern.
# PyNccl's names do not always say "reduce".
DEFAULT_REGEX = {
    "sglang.srt.distributed.device_communicators.quick_all_reduce.QuickAllReduce": r"(?i)quickreduce",
    "sglang.srt.distributed.device_communicators.custom_all_reduce.CustomAllreduce": r"(?i)cross_device_reduce",
    "aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce": r"(?i)cross_device_reduce",
    "sglang.srt.distributed.device_communicators.pynccl.PyNcclCommunicator": r"(?i)nccl",
}
FALLBACK_REGEX = r"(?i)reduce"


def _column(header, *names):
    lowered = {h.strip().lower(): h for h in header}
    for name in names:
        if name in lowered:
            return lowered[name]
    sys.exit(f"no column among {names} in {header}")


def read_trace(path):
    """(kernel name, start ns, end ns) of every kernel in one trace file."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []
        name = _column(reader.fieldnames, "kernel_name", "name")
        start = _column(reader.fieldnames, "start_timestamp", "start")
        end = _column(reader.fieldnames, "end_timestamp", "end")
        return [(row[name], int(row[start]), int(row[end])) for row in reader]


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir")
    parser.add_argument("--list-kernels", action="store_true", help="List the kernels in the traces and exit.")
    parser.add_argument("--kernel-regex", help="Kernels that belong to the all-reduce. Default depends on the collective.")
    parser.add_argument("--ranks", type=int, help="Traces expected with the kernels. Default: world_size of run.json.")
    parser.add_argument("--warmups", type=int, help="Default: run.json.")
    parser.add_argument("--timed-sequences", type=int, help="Default: run.json.")
    parser.add_argument("--n-iter", type=int, help="All-reduce calls per sequence. Default: run.json.")
    parser.add_argument("--sync-every", type=int, help="Barrier interval of the worker, in sequences. Default: run.json.")
    parser.add_argument(
        "--keep-barrier-calls",
        action="store_true",
        help="Keep the first call after each barrier. By default it is dropped.",
    )
    parser.add_argument("--per-call", metavar="CSV", help="Write one row per timed call here.")
    return parser


def main() -> None:
    args = create_parser().parse_args()
    paths = sorted(glob.glob(os.path.join(args.out_dir, "**", "*kernel_trace.csv"), recursive=True))
    if not paths:
        sys.exit(f"no *kernel_trace.csv under {args.out_dir}")
    traces = {path: read_trace(path) for path in paths}

    if args.list_kernels:
        seen = Counter()
        total_ns = Counter()
        for rows in traces.values():
            for name, start, end in rows:
                seen[name] += 1
                total_ns[name] += end - start
        print(f"{'count':>8}  {'mean_us':>10}  kernel")
        for name, count in seen.most_common():
            print(f"{count:>8}  {total_ns[name] / count / 1000:>10.2f}  {name}")
        return

    run = {}
    run_path = os.path.join(args.out_dir, "run.json")
    if os.path.exists(run_path):
        with open(run_path) as f:
            run = json.load(f)
    warmups = args.warmups if args.warmups is not None else run.get("warmups")
    iters = args.timed_sequences if args.timed_sequences is not None else run.get("timed_sequences")
    ranks = args.ranks or run.get("world_size")
    if warmups is None or iters is None or not ranks:
        sys.exit("need run.json, or --warmups, --timed-sequences and --ranks")
    sync_every = args.sync_every or run.get("sync_every")
    if sync_every is None and not args.keep_barrier_calls:
        sys.exit("need run.json or --sync-every to find the calls after a barrier, or --keep-barrier-calls")
    regex = re.compile(args.kernel_regex or DEFAULT_REGEX.get(run.get("collective"), FALLBACK_REGEX))

    # One list of (start, end) per rank, in the order the kernels ran.
    per_rank = []
    for path, rows in traces.items():
        hits = sorted((s, e) for name, s, e in rows if regex.search(name))
        if hits:
            per_rank.append((path, hits))
    if len(per_rank) != ranks:
        sys.exit(
            f"{len(per_rank)} traces have kernels matching {regex.pattern!r}, expected {ranks}. "
            "See --list-kernels and --kernel-regex."
        )

    # run.json of the older worker has "graph": 0 or 1 instead of "mode".
    graph = run.get("mode") == "graph" or bool(run.get("graph", 0))
    n_iter = args.n_iter or run.get("n_iter", 1)
    # Graph mode: eager warm-up sequences, then warm-up replays, then timed replays.
    skipped = (warmups + warmups if graph else warmups) * n_iter
    timed = iters * n_iter
    calls = skipped + timed
    counts = {path: len(hits) for path, hits in per_rank}
    if any(n % calls for n in counts.values()) or len(set(counts.values())) != 1:
        sys.exit(
            f"the matching kernels per rank are {sorted(counts.values())}, which is not "
            f"a whole number per call for {calls} calls on every rank. "
            "See --list-kernels and --kernel-regex. In graph mode, check that "
            "rocprofv3 traces the replayed kernels."
        )
    per_call = counts[per_rank[0][0]] // calls

    rows = []
    dropped = 0
    # The first call after a barrier is the first call of every block.
    block = None if args.keep_barrier_calls else sync_every * n_iter
    for call in range(skipped, calls):
        if block and (call - skipped) % block == 0:
            dropped += 1
            continue
        spans = []
        for _, hits in per_rank:
            part = hits[call * per_call : (call + 1) * per_call]
            spans.append((part[0][0], max(end for _, end in part)))
        starts = [s for s, _ in spans]
        ends = [e for _, e in spans]
        rows.append(
            {
                "call": call - skipped,
                "slowest_us": max(e - s for s, e in spans) / 1000,
                "last_start_to_end_us": (max(ends) - max(starts)) / 1000,
                "start_spread_us": (max(starts) - min(starts)) / 1000,
            }
        )

    if not rows:
        sys.exit("every timed call is the first one after a barrier; use --keep-barrier-calls")

    if args.per_call:
        with open(args.per_call, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    mode = "graph" if graph else "eager"
    print(
        f"collective={run.get('collective', '?')} size={run.get('size', '?')}B ranks={ranks} "
        f"mode={mode} n_iter={n_iter} timed calls={timed} (after {skipped} warm-up), "
        f"{len(rows)} used after dropping {dropped} first-after-barrier calls, "
        f"kernels per call={per_call}"
    )
    print(f"{'microseconds':<22}{'median':>10}{'mean':>10}{'min':>10}{'max':>10}")
    for key in ("slowest_us", "last_start_to_end_us", "start_spread_us"):
        values = [r[key] for r in rows]
        print(
            f"{key:<22}{statistics.median(values):>10.2f}{statistics.fmean(values):>10.2f}"
            f"{min(values):>10.2f}{max(values):>10.2f}"
        )


if __name__ == "__main__":
    main()
