"""Which calls put a FillFunctor<long> kernel (an int64 fill) on the GPU?

Run one phase per rocprofv3 kernel trace, so each trace holds only that phase:

  for PHASE in none barrier graph; do
    rocprofv3 --kernel-trace --output-format csv --output-directory OUT/$PHASE -- \
      torchrun --nproc_per_node=8 barrier_check.py --phase $PHASE --count 10
  done

Then count the fills per rank in each phase:

  rg -c "FillFunctor<long>" OUT --glob '*kernel_trace.csv'

Phases:
  none     only the process group and one float tensor
  barrier  --count synchronize + dist.barrier(), on the gloo group as in the worker
  graph    one torch.cuda.graph capture of x.add_(1), then --count replays

The tensor is float, so its own kernels are FillFunctor<float>, not <long>.
"""

import argparse
import os

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["none", "barrier", "graph"])
    parser.add_argument("--count", type=int, default=10, help="barriers, or graph replays")
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="gloo")  # as in rocprof_worker.py
    rank = dist.get_rank()

    x = torch.ones(1024, device=device)
    torch.cuda.synchronize()

    if args.phase == "barrier":
        for _ in range(args.count):
            torch.cuda.synchronize()
            dist.barrier()
    elif args.phase == "graph":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            x.add_(1)
        for _ in range(args.count):
            graph.replay()
        torch.cuda.synchronize()

    print(f"[rank {rank}] phase={args.phase} count={args.count}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
