"""Join timing passes and ncu counters into results/summary_<name>.csv.

    python summarize.py d64 --time d64_a d64_b --count d64
"""
import argparse
import csv
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--time", nargs="+", required=True)
ap.add_argument("--count", required=True)
args = ap.parse_args()

DRAM_R, DRAM_W, L2 = "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum"
OCC = "sm__warps_active.avg.pct_of_peak_sustained_active"
BW = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
TENSOR = "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active"
HMMA = "sm__inst_executed_pipe_tensor_op_hmma.sum"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith(("#", "=="))))


rows = {}
for p in args.time:
    for r in read(f"results/time_{p}.csv"):
        rows.setdefault((r["variant"], int(r["n"])), []).append(r)

# A variant can launch several kernels (unfused has four): add up their bytes.
counts = {}
for r in read(f"results/count_{args.count}.csv"):
    if not r["Kernel Name"].startswith("cfg:"):
        continue                                    # the units row
    _, variant, n = r["Kernel Name"].split("/")[0].split(":")
    c = counts.setdefault((variant, int(n)), dict(kernels=0, r=0.0, w=0.0, l2=0.0, hmma=0.0, last=None))
    c["kernels"] += 1
    c["r"] += float(r[DRAM_R]); c["w"] += float(r[DRAM_W]); c["l2"] += float(r[L2])
    c["hmma"] += float(r[HMMA])
    c["last"] = r

out = []
for (variant, n), rs in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    r = rs[0]
    row = dict(n=n, variant=variant, status=r["status"])
    if r["status"] == "ok":
        ms = [float(x["ms"]) for x in rs]
        heads, d = int(r["heads"]), int(r["d"])
        flops = 4 * n * n * d * heads / (2 if r["causal"] == "True" else 1)
        c = counts[variant, n]
        one = c["kernels"] == 1                     # percentages only make sense for one kernel
        # One HMMA.16816 does 16 x 8 x 16 multiply-adds for a whole warp. The minimum
        # also covers the part of a causal block above the diagonal.
        per_block = lambda br, bc: 2 * br * bc * d / 2048
        need = ""
        if variant.startswith("triton"):
            br, bc = map(int, variant.split("_")[1:3])
            steps = sum(-(-min(n, (i + 1) * br) // bc) if r["causal"] == "True" else n // bc
                        for i in range(n // br))
            need = round(c["hmma"] / (heads * steps * per_block(br, bc)), 3)
        row |= dict(ms=round(st.median(ms), 4), passes=len(ms),
                    spread_pct=round(100 * (max(ms) - min(ms)) / min(ms), 1),
                    tflops=round(flops / st.median(ms) / 1e9, 1), kernels=c["kernels"],
                    dram_read_mb=round(c["r"] / 1e6, 1), dram_write_mb=round(c["w"] / 1e6, 1),
                    l2_mb=round(c["l2"] / 1e6, 1),
                    occupancy_pct=round(float(c["last"][OCC]), 1) if one else "",
                    dram_bw_pct=round(float(c["last"][BW]), 1) if one else "",
                    tensor_pct=round(float(c["last"][TENSOR]), 1) if one else "",
                    hmma_ratio=need, n_regs=r["n_regs"], n_spills=r["n_spills"], shared=r["shared"])
    out.append(row)
fields = list(dict.fromkeys(k for r in out for k in r))
with open(f"results/summary_{args.name}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fields)
    w.writeheader()
    w.writerows(out)

show = ["variant", "ms", "spread_pct", "tflops", "dram_read_mb", "dram_write_mb", "l2_mb",
        "occupancy_pct", "dram_bw_pct", "tensor_pct", "n_regs", "n_spills", "shared"]
for n in sorted({r["n"] for r in out}):
    ok = [r for r in out if r["n"] == n and r["status"] == "ok"]
    tri = sorted((r for r in ok if r["variant"].startswith("triton")), key=lambda r: r["ms"])
    print(f"\nN={n}  " + " ".join(show))
    for r in [r for r in ok if not r["variant"].startswith("triton")] + tri[:4] + tri[-2:]:
        print("  " + " ".join(str(r[k]) for k in show))
print("\nmax spread between passes (%):", max(r["spread_pct"] for r in out if r["status"] == "ok"))
