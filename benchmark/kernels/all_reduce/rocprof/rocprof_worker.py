"""Run a scenario of kernels around one all-reduce at one size, one process per GPU.

Nothing is timed here. Run it under rocprofv3 (see run_rocprof.sh) and read the
kernel trace with summarize_rocprof.py.

    python3 rocprof_worker.py --list
    torchrun --nproc_per_node=8 rocprof_worker.py \
        --scenario scenario.json --size 65536

scenario.json (all keys but "collective" and "n_iter" are optional):

    {"n_iter": 3, "collective": "<full class name>", "mode": "eager",
     "pre-kernel": "<x>", "inbetween-kernels": ["<A>", "<B>", "<Z>"]}

One sequence is  <x> (<coll> <A> <B> <Z>)^(n_iter-1) <coll>: the pre-kernel once,
then the collective n_iter times with the in-between kernels between every two of
them. An empty inbetween-kernels list gives <x> <coll>^n_iter, and an empty or
missing pre-kernel gives no pre-kernel. "collective" is the full class name of a
communicator, as in the tune tables, from the collectives list of --list; the
kernels are names from the kernel list of --list. Every kernel reads the input
tensor of the neighbouring collective. In most scenarios x is the same kernel as Z,
but they are separate keys.

"mode" is "eager" (the default) or "graph".
Eager: --warmups sequences, then one timed sequence.
Graph: --warmups eager sequences, then one CUDA graph with one
sequence is captured and replayed --warmups times, then once. Each
collective of the captured sequence reads its own input tensor unless
--distinct-inputs 0, as in a decode graph where every layer has its own
activations.

Every rank runs the same sequences. If the backend declines the size on any
rank, no rank runs the loop: rank 0 writes declined.txt into --out-dir and every
rank exits with code 3, so there are no results for that scenario and size.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import random
import statistics
import sys
import time

DECLINED_EXIT = 3
ITEMSIZE = 2  # bf16 and fp16
# One timed sequence per run (one graph replay in graph mode). The warm-ups are
# set with --warmups.
TIMED_SEQUENCES = 1
# "mode" of a scenario: plain launches, or one captured CUDA graph that is replayed.
MODES = ("eager", "graph")


def _open_custom_ar(qualname):
    """SGLang's CustomAllreduce and CustomAllReduceV2 and AITER's CustomAllreduce
    have the same constructor and calls. qualname is module.Class."""
    module_name, _, class_name = qualname.rpartition(".")

    def open_(group, device, max_size):
        comm = getattr(importlib.import_module(module_name), class_name)(
            group=group, device=device, max_size=max_size
        )

        def check(x):
            if comm.disabled:
                return "the communicator is disabled"
            if not comm.should_custom_ar(x):
                return "declined by should_custom_ar"
            return None

        # capture() makes the captured calls use the graph's own input
        # addresses, and registers them with the peers when it exits.
        return comm, check, comm.custom_all_reduce, comm.capture

    return open_


def _open_sglang_quick(group, device, max_size):
    from sglang.srt.distributed.device_communicators.quick_all_reduce import (
        QuickAllReduce,
    )

    comm = QuickAllReduce(group=group, device=device)

    def check(x):
        if comm.disabled:
            return "the communicator is disabled"
        if not comm.should_quick_allreduce(x):
            return "declined by should_quick_allreduce"
        return None

    # QuickReduce copies through a fixed IPC buffer, so a graph needs no
    # capture context.
    return comm, check, comm.quick_all_reduce, contextlib.nullcontext


def _open_pynccl(group, device, max_size):
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

    comm = PyNcclCommunicator(group=group, device=device)

    def check(x):
        return "the communicator is disabled" if comm.disabled else None

    return comm, check, comm.outplace_all_reduce, contextlib.nullcontext


# A communicator is named by its full class name, module and class, as in the
# "backend" field of the tune tables (ar-tune/allreduce_configs_*.json). There are
# no short names.
SGLANG_CUSTOM = "sglang.srt.distributed.device_communicators.custom_all_reduce.CustomAllreduce"
SGLANG_CUSTOM_V2 = (
    "sglang.srt.distributed.device_communicators.custom_all_reduce_v2.CustomAllReduceV2"
)
AITER_CUSTOM = "aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce"
SGLANG_QUICK = "sglang.srt.distributed.device_communicators.quick_all_reduce.QuickAllReduce"
SGLANG_PYNCCL = "sglang.srt.distributed.device_communicators.pynccl.PyNcclCommunicator"

# full class name -> opener(group, device, max_size) -> (communicator, check, call, capture).
# check(x) is a reason to decline or None. call(x) returns the output tensor.
# capture() is the context to enter around a graph capture.
# Not here yet: aiter.ops.flydsl.quick_allreduce.FlyQuickAllReduce, which the tune
# tables also name.
BACKENDS = {
    SGLANG_CUSTOM: _open_custom_ar(SGLANG_CUSTOM),
    SGLANG_CUSTOM_V2: _open_custom_ar(SGLANG_CUSTOM_V2),
    AITER_CUSTOM: _open_custom_ar(AITER_CUSTOM),
    SGLANG_QUICK: _open_sglang_quick,
    SGLANG_PYNCCL: _open_pynccl,
}

# The kernels of a scenario around the all-reduce: name -> factory(torch, dtype,
# device) -> run(x). x is the input tensor of the neighbouring collective.
#
# STAND-IN: the real mlp_reduction kernel is not in this checkout. The one below
# has the same shape and dtype as its name (bf16, 8192 columns, one reduction
# over the rows) and is only there so the pair can be profiled. Replace the body
# with the real call once its Python entry point is known.
MLP_COLUMNS = 8192
MLP_REDUCTION = "mlp_reduction_bf16_bf16_t11_n8192_m0e0_w0_s8_r8192_b1024"
# "sleep_us_<N>" is also a kernel: a torch.cuda._sleep of N microseconds, a
# kernel of known duration that does nothing else.
SLEEP_PREFIX = "sleep_us_"


def _mlp_reduction_standin(torch, dtype, device):
    scratch = torch.empty(MLP_COLUMNS, dtype=dtype, device=device)

    def run(x) -> None:
        torch.sum(x.view(-1, MLP_COLUMNS), dim=0, out=scratch)

    return run


def _sleep_kernel(microseconds):
    def factory(torch, dtype, device):
        if not hasattr(torch.cuda, "_sleep"):
            sys.exit(f"{SLEEP_PREFIX}<N> needs torch.cuda._sleep, which this torch does not have")
        # Calibrated here, before any graph capture.
        cycles = max(1, int(microseconds * cycles_per_us(torch, device)))

        def run(x) -> None:
            torch.cuda._sleep(cycles)

        return run

    return factory


KERNELS = {MLP_REDUCTION: _mlp_reduction_standin}


def kernel_factory(name):
    """The factory of a kernel name, or None if the name is unknown."""
    if name in KERNELS:
        return KERNELS[name]
    if name.startswith(SLEEP_PREFIX):
        try:
            microseconds = float(name[len(SLEEP_PREFIX) :])
        except ValueError:
            return None
        return _sleep_kernel(microseconds) if microseconds > 0 else None
    return None


def load_scenario(path, size):
    """Read and check scenario.json. Exits with a message if it is wrong."""
    with open(path) as f:
        scenario = json.load(f)
    allowed = {"n_iter", "collective", "mode", "pre-kernel", "inbetween-kernels"}
    if not isinstance(scenario, dict) or set(scenario) - allowed:
        sys.exit(f"{path}: expected an object with the keys {sorted(allowed)}, got {scenario!r}")
    mode = scenario.get("mode", "eager")
    if mode not in MODES:
        sys.exit(f"{path}: mode must be one of {list(MODES)}, got {mode!r}")
    scenario["mode"] = mode
    n_iter = scenario.get("n_iter")
    if not isinstance(n_iter, int) or isinstance(n_iter, bool) or n_iter < 1:
        sys.exit(f"{path}: n_iter must be an integer of at least 1")
    if scenario.get("collective") not in BACKENDS:
        sys.exit(f"{path}: collective must be one of {sorted(BACKENDS)}, got {scenario.get('collective')!r}")
    pre = scenario.get("pre-kernel")
    between = scenario.get("inbetween-kernels") or []
    if not isinstance(between, list):
        sys.exit(f"{path}: inbetween-kernels must be a list of kernel names")
    for name in ([pre] if pre else []) + between:
        if not isinstance(name, str) or kernel_factory(name) is None:
            sys.exit(f"{path}: unknown kernel {name!r}. Known: {sorted(KERNELS)} and {SLEEP_PREFIX}<N>")
        if name == MLP_REDUCTION and (size // ITEMSIZE) % MLP_COLUMNS:
            sys.exit(f"{name} needs --size to hold whole rows of {MLP_COLUMNS} elements")
    if n_iter == 1 and between:
        print(f"{path}: n_iter is 1, so the in-between kernels never run", file=sys.stderr)
    return scenario


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="Print the collective and kernel names and exit.")
    parser.add_argument("--scenario", help="scenario.json, see the top of this file.")
    parser.add_argument("--size", type=int, help="Message size in bytes.")
    parser.add_argument(
        "--warmups",
        type=int,
        default=20,
        help="Sequences (eager) or replays (graph) before them. Default 20.",
    )
    parser.add_argument(
        "--sync-every",
        type=int,
        default=10,
        help="Barrier across the ranks every this many sequences or replays. Default 10.",
    )
    parser.add_argument(
        "--distinct-inputs",
        type=int,
        choices=(0, 1),
        default=1,
        help="Graph mode: 1 (default) gives each collective of the sequence its own input tensor, 0 one tensor for all.",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--delay-us",
        type=float,
        default=0.0,
        help="Eager mode only. In each block of world-size collectives every rank is the "
        "late one once, in random order, and it first runs a delay of this many "
        "microseconds, so it reaches the all-reduce late. Default 0 (off).",
    )
    parser.add_argument(
        "--delay-seed",
        type=int,
        default=0,
        help="Seed of the random choice of the late rank. Same seed, same choices.",
    )
    parser.add_argument("--out-dir", default=".", help="Rank 0 writes run.json or declined.txt here.")
    return parser


def main() -> None:
    args = create_parser().parse_args()
    if args.list:
        print("collectives:\n  " + "\n  ".join(sorted(BACKENDS)))
        print("kernels:\n  " + "\n  ".join(sorted(KERNELS) + [SLEEP_PREFIX + "<microseconds>"]))
        return
    if not args.scenario or not args.size:
        sys.exit("--scenario and --size are required (or --list)")
    if args.warmups < 0 or args.sync_every < 1:
        sys.exit("--sync-every must be at least 1, --warmups 0 or more")
    if args.size % ITEMSIZE:
        sys.exit(f"--size must be a multiple of {ITEMSIZE} bytes")
    scenario = load_scenario(args.scenario, args.size)
    collective, n_iter = scenario["collective"], scenario["n_iter"]
    graph_mode = scenario["mode"] == "graph"
    if args.delay_us < 0:
        sys.exit("--delay-us must be 0 or more")
    if args.delay_us and graph_mode:
        sys.exit("--delay-us works in eager mode only: a graph replays one fixed choice of late rank")

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # The communicators attach to a non-NCCL group, as in the server.
    dist.init_process_group(backend="gloo")
    group = dist.group.WORLD
    rank, world_size = dist.get_rank(), dist.get_world_size()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    def barrier() -> None:
        torch.cuda.synchronize()
        dist.barrier(group=group)

    num_inputs = n_iter if graph_mode and args.distinct_inputs else 1
    inputs = [
        torch.randn(args.size // ITEMSIZE, dtype=dtype, device=device)
        for _ in range(num_inputs)
    ]
    pre_name = scenario.get("pre-kernel")
    pre = kernel_factory(pre_name)(torch, dtype, device) if pre_name else None
    between = [
        kernel_factory(name)(torch, dtype, device)
        for name in scenario.get("inbetween-kernels") or []
    ]
    comm, call, capture, reason = None, None, None, None
    try:
        comm, check, call, capture = BACKENDS[collective](
            group, device, max(args.size, 1 << 20)
        )
        reason = check(inputs[0])
    except Exception as e:
        reason = f"could not open: {type(e).__name__}: {e}"

    # A rank that skips the loop while the others enter it would leave them
    # waiting, so every rank takes the same branch.
    reasons = [None] * world_size
    dist.all_gather_object(reasons, reason, group=group)
    declined = [f"rank {r}: {why}" for r, why in enumerate(reasons) if why]
    os.makedirs(args.out_dir, exist_ok=True)
    if declined:
        if rank == 0:
            with open(os.path.join(args.out_dir, "declined.txt"), "w") as f:
                f.write("; ".join(declined) + "\n")
        print(f"[rank {rank}] declined: {declined[0]}", file=sys.stderr, flush=True)
        close(comm)
        dist.destroy_process_group()
        sys.exit(DECLINED_EXIT)

    if rank == 0:
        with open(os.path.join(args.out_dir, "run.json"), "w") as f:
            json.dump(
                {
                    "scenario": scenario,
                    "collective": collective,
                    "n_iter": n_iter,
                    "size": args.size,
                    "dtype": args.dtype,
                    "timed_sequences": TIMED_SEQUENCES,
                    "warmups": args.warmups,
                    "sync_every": args.sync_every,
                    "mode": scenario["mode"],
                    "distinct_inputs": args.distinct_inputs if graph_mode else 0,
                    "delay_us": args.delay_us,
                    "delay_seed": args.delay_seed,
                    "world_size": world_size,
                },
                f,
                indent=2,
            )

    def sequence(before_collective=None) -> None:
        """<pre> <coll> <between> <coll> ... <coll>: the collective n_iter times.
        before_collective() runs right before each collective."""
        if pre is not None:
            pre(inputs[0])
        for i in range(n_iter):
            x = inputs[i % num_inputs]
            if i:
                for kernel in between:
                    kernel(x)
            if before_collective is not None:
                before_collective()
            if call(x) is None:
                raise RuntimeError(f"{collective} returned no output")

    # Wall clock of the timed sequences, on the host. It does not depend on
    # rocprofv3, so the same numbers from a run with and without the profiler show
    # what the profiler costs. dispatch_ns: host time of one once() (one sequence
    # in eager mode, one replay of a sequence in graph mode). block_ns_per_sequence:
    # wall time per sequence of a block of --sync-every sequences, from after the
    # previous barrier to the end of the GPU sync, so the barrier itself is not in it.
    wall = {"dispatch_ns": [], "block_ns_per_sequence": []}

    def run(count: int, once, record: bool = False) -> None:
        started = time.perf_counter_ns()
        in_block = 0
        for i in range(count):
            t0 = time.perf_counter_ns()
            once()
            t1 = time.perf_counter_ns()
            in_block += 1
            if record:
                wall["dispatch_ns"].append(t1 - t0)
            if (i + 1) % args.sync_every == 0:
                torch.cuda.synchronize()
                if record:
                    wall["block_ns_per_sequence"].append((time.perf_counter_ns() - started) / in_block)
                barrier()
                started = time.perf_counter_ns()
                in_block = 0
        if in_block:
            torch.cuda.synchronize()
            if record:
                wall["block_ns_per_sequence"].append((time.perf_counter_ns() - started) / in_block)
        barrier()

    # Eager: with --delay-us, the late rank of each collective comes from a
    # schedule. Every rank builds the same schedule from the same seed, so all
    # ranks agree on each collective without talking. picks records the late rank
    # of every collective.
    picks = []
    before_collective = None
    if args.delay_us:
        if not hasattr(torch.cuda, "_sleep"):
            sys.exit("--delay-us needs torch.cuda._sleep, which this torch does not have")
        delay_cycles = max(1, int(args.delay_us * cycles_per_us(torch, device)))
        schedule = late_rank_schedule(world_size, args.delay_seed)

        def before_collective() -> None:
            late = next(schedule)
            picks.append(late)
            if rank == late:
                torch.cuda._sleep(delay_cycles)

    # Eager warm-up in both modes: it builds kernels and workspaces before any capture.
    run(args.warmups, lambda: sequence(before_collective))
    if not graph_mode:
        run(TIMED_SEQUENCES, lambda: sequence(before_collective), record=True)
    else:
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # Leaving capture() registers the captured inputs with the peers. That
        # is a collective, so it runs after the capture ends, on every rank.
        with capture():
            with torch.cuda.graph(graph, stream=stream):
                sequence()
        # Registration agreed on the addresses but did not wait for the peers.
        barrier()
        run(args.warmups, graph.replay)
        run(TIMED_SEQUENCES, graph.replay, record=True)
        del graph

    if rank == 0 and picks:
        with open(os.path.join(args.out_dir, "late_ranks.txt"), "w") as f:
            f.write("\n".join(str(p) for p in picks) + "\n")

    mine = {
        "rank": rank,
        "dispatch_us": statistics.median(wall["dispatch_ns"]) / 1000,
        "wall_us_per_sequence": statistics.median(wall["block_ns_per_sequence"]) / 1000,
    }
    gathered = [None] * world_size
    dist.all_gather_object(gathered, mine, group=group)
    if rank == 0:
        dispatch = [g["dispatch_us"] for g in gathered]
        sequence_wall = [g["wall_us_per_sequence"] for g in gathered]
        result = {
            "dispatch_us_median": statistics.median(dispatch),
            "dispatch_us_max": max(dispatch),
            "wall_us_per_sequence_median": statistics.median(sequence_wall),
            "wall_us_per_sequence_max": max(sequence_wall),
            "per_rank": gathered,
        }
        with open(os.path.join(args.out_dir, "wallclock.json"), "w") as f:
            json.dump(result, f, indent=2)
        print(
            "wall-clock (host): "
            f"dispatch of one {'replay' if graph_mode else 'sequence'} {result['dispatch_us_median']:.2f} us "
            f"(slowest rank {result['dispatch_us_max']:.2f}); "
            f"wall per sequence {result['wall_us_per_sequence_median']:.2f} us "
            f"(slowest rank {result['wall_us_per_sequence_max']:.2f}), medians over ranks",
            flush=True,
        )
    close(comm)
    barrier()
    dist.destroy_process_group()


def late_rank_schedule(world_size: int, seed: int):
    """Yield the late rank of each call. Each block of world_size calls holds
    every rank once, in an order that the seed shuffles."""
    rng = random.Random(seed)
    while True:
        order = list(range(world_size))
        rng.shuffle(order)
        yield from order


_CYCLES_PER_US = {}


def cycles_per_us(torch, device) -> float:
    """How many torch.cuda._sleep cycles take one microsecond on this GPU.
    Measured once per process."""
    if "value" not in _CYCLES_PER_US:
        _CYCLES_PER_US["value"] = _measure_cycles_per_us(torch, device)
    return _CYCLES_PER_US["value"]


def _measure_cycles_per_us(torch, device) -> float:
    cycles = 20_000_000
    torch.cuda._sleep(1_000_000)  # warm up
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(cycles)
    end.record()
    torch.cuda.synchronize(device)
    return cycles / (start.elapsed_time(end) * 1000)


def close(comm) -> None:
    if comm is not None and hasattr(comm, "close"):
        try:
            comm.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
