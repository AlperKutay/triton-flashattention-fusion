"""Check every tile configuration against the FP32 reference.

    python check.py --d 64 [--causal]

Outputs average many values, so they shrink as N grows and an absolute error
limit alone gets easy to pass. The relative error has to pass as well.
"""
import argparse
import itertools
import sys

import torch
from triton.runtime.errors import OutOfResources

from fusion.attention import (Config, fused_attention, reference_fp32, sdpa_flash,
                              unfused_attention)

ABS_TOL, REL_TOL = 1e-2, 1e-2

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=64)
ap.add_argument("--causal", action="store_true")
ap.add_argument("--stages", type=int, default=2)
ap.add_argument("--n", type=int, nargs="+", default=[512, 2048, 16384])
args = ap.parse_args()

torch.manual_seed(0)
data = {}
for n in args.n:
    q, k, v = (torch.randn(2, n, args.d, device="cuda", dtype=torch.float16) for _ in range(3))
    data[n] = (q, k, v, reference_fp32(q, k, v, args.causal))


def errors(out, ref):
    diff = out.float() - ref
    return diff.abs().max().item(), (diff.norm() / ref.norm()).item()


def passed(a, r):          # written so that NaN fails
    return a < ABS_TOL and r < REL_TOL


failed = 0
tag = f"d={args.d} causal={args.causal}"
for name, fn in (("unfused", unfused_attention), ("sdpa", sdpa_flash)):
    for n, (q, k, v, ref) in data.items():
        a, r = errors(fn(q, k, v, args.causal), ref)
        failed += not passed(a, r)
        print(f"{tag} {name:8s} N={n:5d} abs={a:.1e} rel={r:.1e} {'ok' if passed(a, r) else 'FAIL'}")

print(f"{tag}  Br  Bc  W | regs spills shared | worst abs, worst rel over N={args.n}")
ok = infeasible = 0
for br, bc, w in itertools.product((32, 64, 128), (32, 64, 128), (2, 4, 8)):
    cfg = Config(br, bc, w, args.stages)
    try:
        res = []
        for q, k, v, ref in data.values():
            out, kern = fused_attention(q, k, v, cfg, args.causal)
            res.append(errors(out, ref))
    except OutOfResources as e:
        infeasible += 1
        print(f"{tag} {br:3d} {bc:3d} {w:2d} | infeasible: {str(e).splitlines()[0]}")
        continue
    good = all(passed(a, r) for a, r in res)
    ok += good
    failed += not good
    print(f"{tag} {br:3d} {bc:3d} {w:2d} | {kern.n_regs:4d} {kern.n_spills:6d} {kern.metadata.shared:6d} | "
          f"{max(a for a, _ in res):.1e} {max(r for _, r in res):.1e} {'ok' if good else 'FAIL'}")
print(f"{tag} SUMMARY ok={ok} infeasible={infeasible} failed={failed}")
sys.exit(bool(failed))
