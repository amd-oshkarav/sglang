"""Call one all-reduce backend at one size, in a loop, one process per GPU.

Nothing is timed here. Run it under rocprofv3 (see run_rocprof.sh) and read the
kernel trace with summarize_rocprof.py.

    python3 rocprof_worker.py --list
    torchrun --nproc_per_node=8 rocprof_worker.py \
        --backend sglang_custom --size 65536 -n 100

Every rank makes the same calls. If the backend declines the size on any rank,
no rank runs the loop: rank 0 writes declined.txt into --out-dir and every rank
exits with code 3, so there are no results for that backend and size.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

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

        return comm, check, comm.custom_all_reduce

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

    return comm, check, comm.quick_all_reduce


def _open_pynccl(group, device, max_size):
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

    comm = PyNcclCommunicator(group=group, device=device)

    def check(x):
        return "the communicator is disabled" if comm.disabled else None

    return comm, check, comm.outplace_all_reduce


# name -> opener(group, device, max_size) -> (communicator, check, call).
# check(x) is a reason to decline or None. call(x) returns the output tensor.
BACKENDS = {
    "sglang_custom": _open_custom_ar(
        "sglang.srt.distributed.device_communicators.custom_all_reduce"
    ),
    "aiter_custom": _open_custom_ar("aiter.dist.device_communicators.custom_all_reduce"),
    "sglang_quick": _open_sglang_quick,
    "pynccl": _open_pynccl,
}


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="Print the backend names and exit.")
    parser.add_argument("--backend", choices=sorted(BACKENDS))
    parser.add_argument("--size", type=int, help="Message size in bytes.")
    parser.add_argument("-n", "--iters", type=int, default=100, help="Calls after the warm-up. Default 100.")
    parser.add_argument("--warmups", type=int, default=20, help="Calls before them. Default 20.")
    parser.add_argument(
        "--sync-every",
        type=int,
        default=10,
        help="Barrier across the ranks every this many calls. Default 10.",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--out-dir", default=".", help="Rank 0 writes run.json or declined.txt here.")
    return parser


def main() -> None:
    args = create_parser().parse_args()
    if args.list:
        print("\n".join(sorted(BACKENDS)))
        return
    if not args.backend or not args.size:
        sys.exit("--backend and --size are required (or --list)")
    if args.iters < 1 or args.warmups < 0 or args.sync_every < 1:
        sys.exit("-n must be at least 1, --warmups 0 or more, --sync-every at least 1")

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
    if args.size % ITEMSIZE:
        sys.exit(f"--size must be a multiple of {ITEMSIZE} bytes")

    def barrier() -> None:
        torch.cuda.synchronize()
        dist.barrier(group=group)

    x = torch.randn(args.size // ITEMSIZE, dtype=dtype, device=device)
    comm, call, reason = None, None, None
    try:
        comm, check, call = BACKENDS[args.backend](group, device, max(args.size, 1 << 20))
        reason = check(x)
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
                    "world_size": world_size,
                },
                f,
                indent=2,
            )

    def step() -> None:
        if call(x) is None:
            raise RuntimeError(f"{args.backend} returned no output")

    for _ in range(args.warmups):
        step()
    barrier()
    for i in range(args.iters):
        step()
        if (i + 1) % args.sync_every == 0:
            barrier()
    barrier()
    close(comm)
    barrier()
    dist.destroy_process_group()


def close(comm) -> None:
    if comm is not None and hasattr(comm, "close"):
        try:
            comm.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
