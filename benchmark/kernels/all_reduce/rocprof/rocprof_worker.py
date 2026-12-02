"""Call one all-reduce backend at one size, in a loop, one process per GPU.

Nothing is timed here. Run it under rocprofv3 (see run_rocprof.sh) and read the
kernel trace with summarize_rocprof.py.

    python3 rocprof_worker.py --list
    torchrun --nproc_per_node=8 rocprof_worker.py \
        --backend sglang_custom --size 65536 -n 100
    torchrun --nproc_per_node=8 rocprof_worker.py \
        --backend sglang_custom --size 65536 -n 100 --graph 1 --ingraph-calls 10

Eager (--graph 0): --warmups calls, then -n calls.
Graph (--graph 1): --warmups eager calls, then one CUDA graph with
--ingraph-calls all-reduces back to back is captured and replayed --warmups
times, then -n times. Each captured call reads its own input tensor unless
--distinct-inputs 0, as in a decode graph where every layer has its own
activations.

Every rank makes the same calls. If the backend declines the size on any rank,
no rank runs the loop: rank 0 writes declined.txt into --out-dir and every rank
exits with code 3, so there are no results for that backend and size.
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


def _open_custom_ar(module_name):
    """SGLang's and AITER's CustomAllreduce have the same constructor and calls."""

    def open_(group, device, max_size):
        comm = importlib.import_module(module_name).CustomAllreduce(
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


# name -> opener(group, device, max_size) -> (communicator, check, call, capture).
# check(x) is a reason to decline or None. call(x) returns the output tensor.
# capture() is the context to enter around a graph capture.
BACKENDS = {
    "sglang_custom": _open_custom_ar(
        "sglang.srt.distributed.device_communicators.custom_all_reduce"
    ),
    "aiter_custom": _open_custom_ar("aiter.dist.device_communicators.custom_all_reduce"),
    "sglang_quick": _open_sglang_quick,
    "pynccl": _open_pynccl,
}

# The kernel that runs right before the all-reduce, named as in the trace.
# STAND-IN: the real mlp_reduction kernel is not in this checkout. This one has
# the same shape and dtype as its name (bf16, 8192 columns, one reduction over
# the rows) and is only there so the pair can be profiled. Replace the body
# with the real call once its Python entry point is known.
PRE_KERNEL_COLUMNS = 8192


def _pre_mlp_reduction_standin(torch, dtype, device):
    scratch = torch.empty(PRE_KERNEL_COLUMNS, dtype=dtype, device=device)

    def run(x) -> None:
        torch.sum(x.view(-1, PRE_KERNEL_COLUMNS), dim=0, out=scratch)

    return run


PRE_KERNELS = {
    "mlp_reduction_bf16_bf16_t11_n8192_m0e0_w0_s8_r8192_b1024": _pre_mlp_reduction_standin,
}


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="Print the backend names and exit.")
    parser.add_argument("--backend", choices=sorted(BACKENDS))
    parser.add_argument("--size", type=int, help="Message size in bytes.")
    parser.add_argument(
        "-n",
        "--iters",
        type=int,
        default=100,
        help="Timed calls (eager) or graph replays (graph). Default 100.",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=20,
        help="Calls (eager) or replays (graph) before them. Default 20.",
    )
    parser.add_argument(
        "--sync-every",
        type=int,
        default=10,
        help="Barrier across the ranks every this many calls or replays. Default 10.",
    )
    parser.add_argument("--graph", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--ingraph-calls",
        type=int,
        default=10,
        help="Graph mode: all-reduces captured back to back in one graph. Default 10.",
    )
    parser.add_argument(
        "--distinct-inputs",
        type=int,
        choices=(0, 1),
        default=1,
        help="Graph mode: 1 (default) gives each captured call its own input tensor, 0 one tensor for all.",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--pre-kernel",
        choices=sorted(PRE_KERNELS),
        default=None,
        help="One kernel run right before every all-reduce call, on every rank, "
        "captured in graph mode too. Default: none.",
    )
    parser.add_argument(
        "--delay-us",
        type=float,
        default=0.0,
        help="Eager mode only. In each block of world-size calls every rank is the "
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
        print("\n".join(sorted(BACKENDS)))
        return
    if not args.backend or not args.size:
        sys.exit("--backend and --size are required (or --list)")
    if args.iters < 1 or args.warmups < 0 or args.sync_every < 1 or args.ingraph_calls < 1:
        sys.exit("-n, --sync-every and --ingraph-calls must be at least 1, --warmups 0 or more")
    if args.size % ITEMSIZE:
        sys.exit(f"--size must be a multiple of {ITEMSIZE} bytes")
    if args.pre_kernel and (args.size // ITEMSIZE) % PRE_KERNEL_COLUMNS:
        sys.exit(f"--pre-kernel needs --size to hold whole rows of {PRE_KERNEL_COLUMNS} elements")
    if args.delay_us < 0:
        sys.exit("--delay-us must be 0 or more")
    if args.delay_us and args.graph:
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

    num_inputs = args.ingraph_calls if args.graph and args.distinct_inputs else 1
    inputs = [
        torch.randn(args.size // ITEMSIZE, dtype=dtype, device=device)
        for _ in range(num_inputs)
    ]
    pre = PRE_KERNELS[args.pre_kernel](torch, dtype, device) if args.pre_kernel else None
    comm, call, capture, reason = None, None, None, None
    try:
        comm, check, call, capture = BACKENDS[args.backend](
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
                    "backend": args.backend,
                    "size": args.size,
                    "dtype": args.dtype,
                    "iters": args.iters,
                    "warmups": args.warmups,
                    "sync_every": args.sync_every,
                    "graph": args.graph,
                    "ingraph_calls": args.ingraph_calls if args.graph else 1,
                    "distinct_inputs": args.distinct_inputs if args.graph else 0,
                    "pre_kernel": args.pre_kernel,
                    "delay_us": args.delay_us,
                    "delay_seed": args.delay_seed,
                    "world_size": world_size,
                },
                f,
                indent=2,
            )

    def step(x) -> None:
        if pre is not None:
            pre(x)
        if call(x) is None:
            raise RuntimeError(f"{args.backend} returned no output")

    # Wall clock of the timed calls, on the host. It does not depend on rocprofv3,
    # so the same numbers from a run with and without the profiler show what the
    # profiler costs. dispatch_ns: host time of one once() (one call in eager mode,
    # one replay in graph mode). block_ns_per_call: wall time per call of a block
    # of --sync-every calls, from after the previous barrier to the end of the GPU
    # sync, so the barrier itself is not in it.
    wall = {"dispatch_ns": [], "block_ns_per_call": []}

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
                    wall["block_ns_per_call"].append((time.perf_counter_ns() - started) / in_block)
                barrier()
                started = time.perf_counter_ns()
                in_block = 0
        if in_block:
            torch.cuda.synchronize()
            if record:
                wall["block_ns_per_call"].append((time.perf_counter_ns() - started) / in_block)
        barrier()

    # Eager: with --delay-us, the late rank of each call comes from a schedule.
    # Every rank builds the same schedule from the same seed, so all ranks agree
    # on each call without talking. picks records the late rank of every call.
    picks = []
    eager_step = step
    if args.delay_us:
        if not hasattr(torch.cuda, "_sleep"):
            sys.exit("--delay-us needs torch.cuda._sleep, which this torch does not have")
        cycles_per_us = calibrate_cycles_per_us(torch, device)
        schedule = late_rank_schedule(world_size, args.delay_seed)

        def eager_step(x) -> None:
            late = next(schedule)
            picks.append(late)
            if rank == late:
                torch.cuda._sleep(max(1, int(args.delay_us * cycles_per_us)))
            step(x)

    # Eager warm-up in both modes: it builds kernels and workspaces before any capture.
    run(args.warmups, lambda: eager_step(inputs[0]))
    if not args.graph:
        run(args.iters, lambda: eager_step(inputs[0]), record=True)
    else:
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # Leaving capture() registers the captured inputs with the peers. That
        # is a collective, so it runs after the capture ends, on every rank.
        with capture():
            with torch.cuda.graph(graph, stream=stream):
                for j in range(args.ingraph_calls):
                    step(inputs[j % num_inputs])
        # Registration agreed on the addresses but did not wait for the peers.
        barrier()
        run(args.warmups, graph.replay)
        run(args.iters, graph.replay, record=True)
        del graph

    if rank == 0 and picks:
        with open(os.path.join(args.out_dir, "late_ranks.txt"), "w") as f:
            f.write("\n".join(str(p) for p in picks) + "\n")

    per_call = args.ingraph_calls if args.graph else 1
    mine = {
        "rank": rank,
        "dispatch_us": statistics.median(wall["dispatch_ns"]) / 1000,
        "wall_us_per_call": statistics.median(wall["block_ns_per_call"]) / 1000 / per_call,
    }
    gathered = [None] * world_size
    dist.all_gather_object(gathered, mine, group=group)
    if rank == 0:
        dispatch = [g["dispatch_us"] for g in gathered]
        per_call_wall = [g["wall_us_per_call"] for g in gathered]
        result = {
            "dispatch_us_median": statistics.median(dispatch),
            "dispatch_us_max": max(dispatch),
            "wall_us_per_call_median": statistics.median(per_call_wall),
            "wall_us_per_call_max": max(per_call_wall),
            "per_rank": gathered,
        }
        with open(os.path.join(args.out_dir, "wallclock.json"), "w") as f:
            json.dump(result, f, indent=2)
        print(
            "wall-clock (host): "
            f"dispatch of one {'replay' if args.graph else 'call'} {result['dispatch_us_median']:.2f} us "
            f"(slowest rank {result['dispatch_us_max']:.2f}); "
            f"wall per all-reduce {result['wall_us_per_call_median']:.2f} us "
            f"(slowest rank {result['wall_us_per_call_max']:.2f}), medians over ranks",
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


def calibrate_cycles_per_us(torch, device) -> float:
    """How many torch.cuda._sleep cycles take one microsecond on this GPU."""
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
