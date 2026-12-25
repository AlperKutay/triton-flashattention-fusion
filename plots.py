"""Draw the figures from results/summary_*.csv into figures/."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#ececec", "#c2c2c2"
COLOR = {"triton": BLUE, "unfused": ORANGE, "sdpa": AQUA}
NAME = {"triton": "Triton, best tile", "unfused": "Unfused", "sdpa": "SDPA (FlashAttention)"}
MARK = {"triton": "o", "unfused": "s", "sdpa": "^"}
ROOF_TFLOPS = 164.0      # measured with large FP16 matmuls, FP32 accumulation
ROOF_BW = 1.008          # TB/s, 384-bit GDDR6X at 21 Gbit/s

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": .8, "axes.titlesize": 10, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": .8, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(name):
    rows = []
    with open(f"results/summary_{name}.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok":
                continue
            r = {k: (float(v) if k not in ("variant", "status") and v != "" else v) for k, v in r.items()}
            r["n"] = int(r["n"])
            r["kind"] = r["variant"].split("_")[0]
            if r["kind"] == "triton":
                r["br"], r["bc"], r["w"], r["s"] = map(int, r["variant"].split("_")[1:])
            r["dram"] = r["dram_read_mb"] + r["dram_write_mb"]
            rows.append(r)
    return rows


def best(rows, n):
    return min((r for r in rows if r["n"] == n and r["kind"] == "triton"), key=lambda r: r["ms"])


def series(rows, kind):
    ns = sorted({r["n"] for r in rows})
    return [best(rows, n) if kind == "triton" else
            next(r for r in rows if r["n"] == n and r["kind"] == kind) for n in ns]


def save(fig, name):
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)


def seq_axis(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.set_xlabel("Sequence length N")


def runtime_and_traffic(rows):
    ns = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    for ax, key, title in ((axes[0], "ms", "Run time (ms)"),
                           (axes[1], "dram", "DRAM traffic, reads + writes (MB)")):
        for kind in ("unfused", "sdpa", "triton"):
            ax.plot(ns, [r[key] for r in series(rows, kind)], color=COLOR[kind], marker=MARK[kind],
                    ms=6, mec="white", mew=1, label=NAME[kind])
        seq_axis(ax, ns)
        ax.set_yscale("log")
        ax.set_title(title)
    axes[0].legend()
    fig.tight_layout(w_pad=3)
    save(fig, "runtime_traffic")


def roofline(rows):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    lo, hi = 3, 30000
    knee = ROOF_TFLOPS / ROOF_BW
    ax.plot([lo, knee, hi], [lo * ROOF_BW, ROOF_TFLOPS, ROOF_TFLOPS], color=INK2, lw=1.5)
    ax.text(hi, ROOF_TFLOPS * 1.1, "tensor cores, 164 TFLOPS measured", ha="right", color=INK2)
    ax.text(16, 24, "DRAM, 1.008 TB/s", rotation=39, color=INK2, ha="center")
    for kind in ("unfused", "sdpa", "triton"):
        pts = [(r["tflops"] * r["ms"] * 1e9 / (r["dram"] * 1e6), r["tflops"]) for r in series(rows, kind)]
        ax.plot(*zip(*pts), color=COLOR[kind], marker=MARK[kind], ms=7, mec="white", mew=1, lw=1, label=NAME[kind])
        ns = sorted({r["n"] for r in rows})
        if kind == "triton":
            for i in (0, -1):
                ax.annotate(f"N = {ns[i]:,}", pts[i], xytext=(0, -16), textcoords="offset points",
                            ha="center", fontsize=8, color=INK2)
        if kind == "unfused":
            ax.annotate("all N", min(pts, key=lambda p: p[1]), xytext=(10, -4), textcoords="offset points",
                        fontsize=8, color=INK2)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(3, 400),
           xlabel="FLOPs per DRAM byte", ylabel="TFLOPS")
    ax.legend(loc="lower right")
    save(fig, "roofline")


def front(pts):
    out, low = [], float("inf")
    for x, y in sorted(pts):
        if y < low:
            out.append((x, y)); low = y
    return out


def pareto(rows):
    ns = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(2, len(ns), figsize=(13, 5.2), sharey="col")
    for c, n in enumerate(ns):
        tri = [r for r in rows if r["n"] == n and r["kind"] == "triton"]
        fastest = best(rows, n)["ms"]
        for ax, key, scale, label in ((axes[0, c], "shared", 1 / 1024, "Shared memory per block (KB)"),
                                      (axes[1, c], "n_regs", 1, "Registers per thread")):
            clean = [r for r in tri if r["n_spills"] == 0]
            spill = [r for r in tri if r["n_spills"] > 0 and r["ms"] < 3 * fastest]
            ax.scatter([r[key] * scale for r in clean], [r["ms"] for r in clean], s=30, color=BLUE,
                       edgecolor="white", linewidth=.8, zorder=3, label="no spill")
            ax.scatter([r[key] * scale for r in spill], [r["ms"] for r in spill], s=26, facecolor="white",
                       edgecolor=ORANGE, linewidth=1.5, zorder=3, label="spills")
            f = front([(r[key] * scale, r["ms"]) for r in clean])
            ax.plot(*zip(*f), color=INK, lw=1.2, drawstyle="steps-post", zorder=2, label="Pareto frontier")
            ax.set_ylim(0, None)
            if c == len(ns) // 2 - 1:
                ax.set_xlabel(label, x=1.1)
        axes[0, c].set_title(f"N = {n:,}")
    axes[0, 0].set_ylabel("Run time (ms)"); axes[1, 0].set_ylabel("Run time (ms)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, bbox_to_anchor=(.99, 1.04))
    fig.tight_layout()
    save(fig, "pareto")


def tile_heatmap(rows, n, name):
    tri = {(r["br"], r["bc"], r["w"]): r for r in rows if r["n"] == n and r["kind"] == "triton"}
    fastest = min(r["ms"] for r in tri.values())
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#338ced", "#0e3d7e"])
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), sharey=True)
    for ax, w in zip(axes, (2, 4, 8)):
        ax.grid(False)
        for i, br in enumerate((32, 64, 128)):
            for j, bc in enumerate((32, 64, 128)):
                r = tri[br, bc, w]; x = r["ms"] / fastest
                shade = min((x - 1) / 1.5, 1.0)     # a float: the int 1 would mean "colour number 1"
                ax.add_patch(plt.Rectangle((j - .48, i - .48), .96, .96, color=ramp(shade), lw=0))
                ink = "white" if shade > .4 else INK
                ax.text(j, i - .08, f"{x:.2f}×" if x < 10 else f"{x:.0f}×", ha="center", va="center", color=ink)
                note = f"{int(r['n_spills'])} spills" if r["n_spills"] else f"{int(r['n_regs'])} regs"
                ax.text(j, i + .24, note, ha="center", va="center", color=ink, fontsize=7)
        ax.set(xlim=(-.5, 2.5), ylim=(2.5, -.5), title=f"{w} warps", xlabel="Bc")
        ax.set_xticks(range(3), (32, 64, 128)); ax.set_yticks(range(3), (32, 64, 128))
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Br")
    fig.tight_layout()
    save(fig, name)


def l2_model(rows):
    ns = sorted({r["n"] for r in rows})
    fig, ax = plt.subplots(figsize=(6, 3.7))
    for br, col, m in ((32, "#84b9f3", "o"), (64, "#257de0", "s"), (128, "#0e3d7e", "^")):
        model = [(2 ** 17 * n / br * 2 * 64 * 2 + 2 * 2 ** 17 * 64 * 2) / 1e9 for n in ns]
        ax.plot(ns, model, color=col, lw=1.5)
        pts = [(r["n"], r["l2_mb"] / 1e3) for r in rows if r["kind"] == "triton" and r["br"] == br and not r["n_spills"]]
        ax.scatter(*zip(*pts), color=col, marker=m, s=34, edgecolor="white", linewidth=.8, zorder=3, label=f"Br = {br}")
    seq_axis(ax, ns)
    ax.set(yscale="log", title="L2 traffic (GB): points measured, lines from the K/V formula")
    ax.legend()
    save(fig, "l2_traffic")


def redundancy(rows, n):
    tri = [r for r in rows if r["n"] == n and r["kind"] == "triton" and not r["n_spills"]]
    fastest = min(r["ms"] for r in tri)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    groups = [1.0, 1.5, 2.0]
    for k, (w, col, m) in enumerate(((2, BLUE, "o"), (4, ORANGE, "s"), (8, AQUA, "^"))):
        ax.scatter([groups.index(round(r["hmma_ratio"], 1)) + .16 * (k - 1) for r in tri if r["w"] == w],
                   [r["ms"] / fastest for r in tri if r["w"] == w], color=col, marker=m, s=44, edgecolor="white", linewidth=1, zorder=3, label=f"{w} warps")
    ax.set(xlabel="Tensor instructions executed / minimum needed", ylabel="Run time / fastest tile",
           xlim=(-.5, 2.5), ylim=(.9, None))
    ax.set_xticks(range(3), [f"{g:.1f}×" for g in groups])
    ax.grid(False, axis="x")
    ax.legend(loc="lower right")
    save(fig, "tensor_redundancy")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    rows = load("d64")
    runtime_and_traffic(rows)
    roofline(rows)
    pareto(rows)
    tile_heatmap(rows, 16384, "tiles_d64")
    tile_heatmap(load("d128"), 16384, "tiles_d128")
    l2_model(rows)
    redundancy(rows, 16384)
