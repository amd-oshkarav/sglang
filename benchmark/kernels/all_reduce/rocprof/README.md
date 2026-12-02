# All-reduce kernel times from rocprofv3

A pilot. One scenario at one size is run under `rocprofv3 --kernel-trace`, and the kernel times are read from the trace, so there are no CUDA events, no launch gaps and no spin kernels in the measurement. A scenario is one all-reduce, with kernels before it and between its repeats (see below).

| file | what it does |
|---|---|
| `rocprof_worker.py` | One process per GPU. Runs the sequence of a `scenario.json` at one size in a loop. `--list` prints the collectives and the kernels. If the collective declines the size, no rank loops, `declined.txt` is written and the exit code is 3. |
| `scenario.json` | An example scenario. |
| `run_rocprof.sh` | `rocprofv3 ... -- torchrun rocprof_worker.py`, then the summary. Writes CSV for the summary and pftrace for Perfetto. |
| `summarize_rocprof.py` | Reads the per-rank `*kernel_trace.csv`. For each call it takes the slowest rank, and reports the median over the calls. `--list-kernels` shows what ran. |

```bash
python3 rocprof_worker.py --list
./run_rocprof.sh scenario.json 65536              # 8 GPUs, one timed sequence
NPROC=4 KERNEL_REGEX='cross_device_reduce' ./run_rocprof.sh other_scenario.json 1048576
python3 summarize_rocprof.py /workspace/collectives/scenario_65536_<timestamp> --list-kernels
```

Open the `*.pftrace` files under the output directory in <https://ui.perfetto.dev>.

The output directory is `OUT_ROOT/SCENARIONAME_SIZE[_noprof]_TIMESTAMP`, where `SCENARIONAME` is the file name of the scenario without `.json`, and is printed as `results: ...` when the run starts. `OUT_ROOT` is `/workspace/collectives` when `/workspace` exists (in the debug container it is the home directory, so the results stay on the host after the node is gone) and `rocprof_out` otherwise. The time stamp means a rerun never deletes an earlier result. `OUT=...` sets the directory yourself, and then it is deleted first.

## What the summary reports, per timed call, as a median

- `slowest_us`: the longest kernel time of any rank. An early rank waits for the others inside its kernel, so this includes the wait.
- `last_start_to_end_us`: the latest end of any rank minus the latest start of any rank, so without the wait. The two can come from different ranks.
- `start_spread_us`: how far apart the ranks started the kernel.

The first call after each barrier (every `--sync-every` sequences) is dropped, because it absorbs the release skew of the barrier. `--keep-barrier-calls` keeps it. The summary line says how many calls were used and dropped.

## Not verified yet

- That `rocprofv3` follows the `torchrun` workers and writes one CSV per process, and that `--output-format csv pftrace` is accepted together.
- The CSV column names. The reader looks for `Kernel_Name`, `Start_Timestamp` and `End_Timestamp` and says what it found if they differ.
- That kernel timestamps of different processes are on one clock.
- The kernel names. The default pattern depends on the collective, and is `reduce` when none is known. Use `--list-kernels` and `--kernel-regex` when a communicator's kernels do not match, or when it launches several kernels per call.
- The communicator constructors on this branch, and AITER's, were read but not run.

- In graph mode, that rocprofv3 traces the kernels a graph replay launches. If it does not, the summary stops with a count mismatch.

## Scenario

```json
{"n_iter": 3, "collective": "<full class name>", "mode": "eager",
 "pre-kernel": "<x>", "inbetween-kernels": ["<A>", "<B>", "<Z>"]}
```

The worker runs one sequence `<x> (<coll> <A> <B> <Z>)^(n_iter-1) <coll>`: the pre-kernel once, then the collective `n_iter` times with the in-between kernels between every two of them. An empty `inbetween-kernels` list gives `<x> <coll>^n_iter`. A run times one sequence after `--warmups` sequences, so it has `n_iter` timed all-reduces per rank, and the summary reports each of them. `pre-kernel` and `inbetween-kernels` may be left out or empty (`n_iter: 1` with nothing else is the single all-reduce loop). The pre-kernel and the last in-between kernel are often the same kernel, and they are separate keys on purpose. Unknown keys and unknown names stop the run.

- `collective` is the full class name of a communicator, module and class, as in the `backend` field of the tune tables (`ar-tune/allreduce_configs_*.json`). There are no short names. `--list` prints the supported ones:
  - `sglang.srt.distributed.device_communicators.custom_all_reduce.CustomAllreduce` (the SGLang default on ROCm)
  - `sglang.srt.distributed.device_communicators.custom_all_reduce_v2.CustomAllReduceV2` (opt-in on ROCm with `SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=1`; the worker opens the class directly, so the variable does not matter here)
  - `aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce`
  - `sglang.srt.distributed.device_communicators.quick_all_reduce.QuickAllReduce`
  - `sglang.srt.distributed.device_communicators.pynccl.PyNcclCommunicator`

  `aiter.ops.flydsl.quick_allreduce.FlyQuickAllReduce`, which the tune tables also name, is not supported yet. The message size stays on the command line (`--size`).
- The kernels are the names from `--list`: `mlp_reduction_bf16_bf16_t11_n8192_m0e0_w0_s8_r8192_b1024` (a stand-in with the shape of the real kernel, not the real kernel) and `sleep_us_<N>`, a `torch.cuda._sleep` of N microseconds (a kernel of known duration). Every kernel reads the input tensor of the neighbouring collective. More names go into `KERNELS` in `rocprof_worker.py`.
- The default kernel pattern of the summary is per collective (`quickreduce` for `QuickAllReduce`, `cross_device_reduce` for SGLang's `CustomAllreduce`), because `reduce` would also match the stand-in kernel. The pattern of AITER's `CustomAllreduce` is a guess, not seen in a trace. `CustomAllReduceV2` has no pattern, so use `KERNEL_REGEX` for it after `--list-kernels`.
- Not verified: that `torch.cuda._sleep` exists in the ROCm build, that it can be captured in a graph, and that the trace records it.

## Graph mode

`"mode": "graph"` in the scenario (the default is `"eager"`; there is no command-line flag for it) warms up eagerly, captures one graph with one whole sequence inside the communicator's capture context, and replays it. Each collective of the sequence reads its own input tensor (`--distinct-inputs 1`, the default), as each layer of a decode graph has its own activations. Every replayed collective is one timed call in the summary.

## Late rank (`--delay-us`, eager mode only)

`--delay-us D --delay-seed S` makes one rank late at each eager collective. In each block of `world_size` collectives every rank is late once, in an order that the seed shuffles. Every rank builds the same schedule, and every backend with the same seed sees the same sequence. The late rank runs a `torch.cuda._sleep` for D µs on its stream right before the all-reduce, after the kernels that precede it. Warm-ups count too. `late_ranks.txt` holds the drawn rank of each collective, in order: warm-up first.

- The sleep kernel is in the trace. The default kernel pattern does not match it, so the summary does not count it. Check with `--list-kernels` once the name is known.
- The sleep is calibrated per GPU at start-up. The count per microsecond is not verified yet.
- Graph mode is refused: a graph replays one fixed choice of late rank.
- Not verified: that `torch.cuda._sleep` exists in the ROCm build, and that the trace records the sleep as a kernel.

## Wall clock, with and without the profiler

The worker also times the timed calls on the host and prints one line, and writes `wallclock.json`:

- `dispatch`: host time of one sequence (one replay in graph mode).
- `wall per sequence`: wall time per sequence of a block of `--sync-every` sequences, up to the GPU sync. The barrier between blocks is not in it.

Both contain the kernels of the scenario, not only the all-reduces. These numbers do not depend on rocprofv3, so the same run with and without the profiler shows what the profiler costs:

```bash
./run_rocprof.sh scenario.json 65536 200               # with rocprofv3
PROFILER=0 ./run_rocprof.sh scenario.json 65536 200    # same torchrun, no profiler, directory name has _noprof
```

## TODO

- Driver script, after the earlier tasks are cleaned up: loop over backends and sizes, interleave the backends and repeat each one, and catch exit code 3 (the backend declined the size).
