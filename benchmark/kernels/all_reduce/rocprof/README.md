# All-reduce kernel times from rocprofv3

A pilot. One backend at one size is run under `rocprofv3 --kernel-trace`, and the kernel times are read from the trace, so there are no CUDA events, no launch gaps and no spin kernels in the measurement.

| file | what it does |
|---|---|
| `rocprof_worker.py` | One process per GPU. Calls one backend at one size in a loop. `--list` prints the backends. If the backend declines the size, no rank loops, `declined.txt` is written and the exit code is 3. |
| `run_rocprof.sh` | `rocprofv3 ... -- torchrun rocprof_worker.py`, then the summary. Writes CSV for the summary and pftrace for Perfetto. |
| `summarize_rocprof.py` | Reads the per-rank `*kernel_trace.csv`. For each call it takes the slowest rank, and reports the median over the calls. `--list-kernels` shows what ran. |

```bash
python3 rocprof_worker.py --list
./run_rocprof.sh sglang_custom 65536 200          # 8 GPUs, 200 timed calls
GRAPH=1 INGRAPH_CALLS=10 ./run_rocprof.sh sglang_custom 65536 50   # 50 replays of 10 captured calls
NPROC=4 KERNEL_REGEX='cross_device_reduce' ./run_rocprof.sh aiter_custom 1048576
python3 summarize_rocprof.py /workspace/collectives/sglang_custom_65536_<timestamp> --list-kernels
```

Open the `*.pftrace` files under the output directory in <https://ui.perfetto.dev>.

The output directory is `OUT_ROOT/BACKEND_SIZE[_graph][_noprof]_TIMESTAMP` and is printed as `results: ...` when the run starts. `OUT_ROOT` is `/workspace/collectives` when `/workspace` exists (in the debug container it is the home directory, so the results stay on the host after the node is gone) and `rocprof_out` otherwise. The time stamp means a rerun never deletes an earlier result. `OUT=...` sets the directory yourself, and then it is deleted first.

## What the summary reports, per timed call, as a median

- `slowest_us`: the longest kernel time of any rank. An early rank waits for the others inside its kernel, so this includes the wait.
- `last_start_to_end_us`: the latest end of any rank minus the latest start of any rank, so without the wait. The two can come from different ranks.
- `start_spread_us`: how far apart the ranks started the kernel.

The first call after each barrier (every `--sync-every` calls) is dropped, because it absorbs the release skew of the barrier. `--keep-barrier-calls` keeps it. The summary line says how many calls were used and dropped.

## Not verified yet

- That `rocprofv3` follows the `torchrun` workers and writes one CSV per process, and that `--output-format csv pftrace` is accepted together.
- The CSV column names. The reader looks for `Kernel_Name`, `Start_Timestamp` and `End_Timestamp` and says what it found if they differ.
- That kernel timestamps of different processes are on one clock.
- The kernel names. The default pattern is `reduce` (`nccl` for `pynccl`). Use `--list-kernels` and `--kernel-regex` when a backend's kernels do not match, or when it launches several kernels per call.
- The communicator constructors on this branch, and AITER's, were read but not run.

- In graph mode, that rocprofv3 traces the kernels a graph replay launches. If it does not, the summary stops with a count mismatch.

## Graph mode

`--graph 1` (`GRAPH=1`) warms up eagerly, captures one graph of `--ingraph-calls` all-reduces back to back inside the communicator's capture context, and replays it. Each captured call reads its own input tensor (`--distinct-inputs 1`, the default), as each layer of a decode graph has its own activations. Every replayed call is one timed call in the summary.

## Late rank (`--delay-us`, eager mode only)

`--delay-us D --delay-seed S` makes one rank late on each eager call. In each block of `world_size` calls every rank is late once, in an order that the seed shuffles. Every rank builds the same schedule, and every backend with the same seed sees the same sequence. The late rank first runs a `torch.cuda._sleep` for D µs on its stream, then the all-reduce. Warm-ups count too. `late_ranks.txt` holds the drawn rank of each call, in order: warm-up calls first.

- The sleep kernel is in the trace. The default kernel pattern does not match it, so the summary does not count it. Check with `--list-kernels` once the name is known.
- The sleep is calibrated per GPU at start-up. The count per microsecond is not verified yet.
- Graph mode is refused: a graph replays one fixed choice of late rank.
- Not verified: that `torch.cuda._sleep` exists in the ROCm build, and that the trace records the sleep as a kernel.

## Wall clock, with and without the profiler

The worker also times the timed calls on the host and prints one line, and writes `wallclock.json`:

- `dispatch`: host time of one call (one replay in graph mode).
- `wall per all-reduce`: wall time per all-reduce of a block of `--sync-every` calls, up to the GPU sync. The barrier between blocks is not in it.

With `--pre-kernel`, both include the pre-kernel. These numbers do not depend on rocprofv3, so the same run with and without the profiler shows what the profiler costs:

```bash
./run_rocprof.sh sglang_custom 65536 200               # with rocprofv3
PROFILER=0 ./run_rocprof.sh sglang_custom 65536 200    # same torchrun, no profiler, directory name has _noprof
```

Context kernels before the all-reduce are the next step.

## TODO

- Driver script, after the earlier tasks are cleaned up: loop over backends and sizes, interleave the backends and repeat each one, and catch exit code 3 (the backend declined the size).
