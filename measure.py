"""Measure every variant: run time (`time`) or hardware counters (`count`).

    python measure.py time  --out results/time_0.csv --seed 0
    ncu <options> python measure.py count        (see run.sh)

The two are separate on purpose: ncu replays kernels at base clock, so its
durations are not used. Both start each kernel with a cold L2.

heads * N is held at 2**17 (--log2-size), so Q, K, V and O keep the same total size at every
N (16 MiB each for d = 64) and short sequences still fill the GPU.
"""
import argparse
import csv
import itertools
import os
import random
import subprocess

import torch
import triton
from triton.runtime.errors import OutOfResources
from triton.testing import do_bench

from fusion.attention import Config, fused_attention, sdpa_flash, unfused_attention

TILES, WARPS = (32, 64, 128), (2, 4, 8)

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["time", "count"])
ap.add_argument("--n", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
ap.add_argument("--d", type=int, default=64)
ap.add_argument("--stages", type=int, default=2)
ap.add_argument("--causal", action="store_true")
ap.add_argument("--log2-size", type=int, default=17, help="log2 of heads * N")
ap.add_argument("--fused-only", action="store_true", help="skip the unfused baseline")
ap.add_argument("--seed", type=int, default=0, help="order of the timing runs")
ap.add_argument("--out")
args = ap.parse_args()
HEADS_X_N = 2 ** args.log2_size


def variants():
    if not args.fused_only:
        yield "unfused", None
    yield "sdpa", None
    for br, bc, w in itertools.product(TILES, TILES, WARPS):
        yield f"triton_{br}_{bc}_{w}_{args.stages}", Config(br, bc, w, args.stages)


def inputs(n):
    torch.manual_seed(0)
    return [torch.randn(HEADS_X_N // n, n, args.d, device="cuda", dtype=torch.float16)
            for _ in range(3)]


def runner(name, cfg, qkv):
    if cfg is not None:
        return lambda: fused_attention(*qkv, cfg, args.causal)
    fn = unfused_attention if name == "unfused" else sdpa_flash
    return lambda: fn(*qkv, args.causal)


def smi(fields):
    return subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


rows = []
rng = random.Random(args.seed)
for n in args.n:
    qkv = inputs(n)
    todo = list(variants())
    if args.mode == "time":
        rng.shuffle(todo)          # so drift does not line up with tile size
    for name, cfg in todo:
        run = runner(name, cfg, qkv)
        row = dict(variant=name, n=n, d=args.d, heads=HEADS_X_N // n, causal=args.causal, status="ok")
        try:
            res = run()            # compiles the kernel, so it is not measured
        except OutOfResources:
            rows.append(row | dict(status="infeasible"))
            continue
        if cfg is not None:
            row |= dict(n_regs=res[1].n_regs, n_spills=res[1].n_spills, shared=res[1].metadata.shared)
        del res
        torch.cuda.synchronize()
        if args.mode == "time":
            med, lo, hi = do_bench(run, warmup=25, rep=100, quantiles=[0.5, 0.2, 0.8])
            row |= dict(ms=med, ms_p20=lo, ms_p80=hi, clocks=smi("clocks.sm,clocks.mem"))
        else:
            torch.cuda.nvtx.range_push(f"cfg:{name}:{n}")
            run()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
        rows.append(row)
    del qkv, run
    torch.cuda.empty_cache()

if args.out:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        f.write(f"# torch {torch.__version__}, triton {triton.__version__}, {smi('name,driver_version')}\n")
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {args.out}")
