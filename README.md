# Triton kernel fusion analysis for FlashAttention subgraphs

A small FlashAttention forward pass in Triton, measured over tile sizes (Br, Bc), warps and
pipeline depth on an RTX 4090, against unfused PyTorch attention and PyTorch SDPA with the
FlashAttention backend. The question is not how to beat SDPA but what the tile choice does to
registers, shared memory, L2 and DRAM.

Course project for BLG 603E, Enhanced Processor Architectures, Fall 2026.

## Results

Head dimension 64, non-causal, 2 pipeline stages, median run time:

| N | Unfused | SDPA | Best Triton tile | DRAM, unfused | DRAM, Triton |
|---|---|---|---|---|---|
| 512 | 0.73 ms | 0.134 ms | 0.129 ms | 0.53 GB | 0.05 GB |
| 4,096 | 4.88 ms | 0.847 ms | 0.875 ms | 4.3 GB | 0.06 GB |
| 16,384 | 19.2 ms | 3.41 ms | 3.50 ms | 17.3 GB | 0.08 GB |

![Run time and DRAM traffic](figures/runtime_traffic.png)

- **The fused kernel is limited by the tensor cores, not by memory.** It runs at about
  157 TFLOPS; plain FP16 matmuls reach 161-164 on the same card.
- **Tile size hardly changes DRAM traffic.** K and V are read from DRAM about once and then
  reused from the L2. Br shows up in L2 traffic instead, which follows
  `heads * (N / Br) * 2 * N * d * 2` bytes to within 5%.
- **Several tiles are equally good.** At N = 16,384 four of the 27 are within 3% of the fastest.
- **Three things make a tile slow.** Register spills (Br = Bc = 128 with 2 warps is 44 times
  slower), low occupancy when only one block fits on an SM (d = 128), and duplicated work: with
  8 warps some tiles execute 1.5 or 2 times the tensor instructions they need.

![Run time relative to the fastest tile, N = 16,384, d = 64](figures/tiles_d64.png)

More figures are in `figures/`, all numbers in `results/summary_*.csv`.

## Files

| File | What it does |
|---|---|
| `fusion/attention.py` | Triton kernel, unfused and SDPA baselines, FP32 reference |
| `check.py` | Checks every configuration against the FP32 reference |
| `measure.py`, `run.sh` | Run time (`do_bench`) and hardware counters (`ncu`), as separate passes |
| `summarize.py` | Joins both into `results/summary_<name>.csv` |
| `plots.py` | Draws `figures/` from the summaries |

## Running it

Linux or WSL2, an NVIDIA GPU, `pip install -r requirements.txt`, and Nsight Compute for the
counters (2025.4 was used). Under WSL2, `ncu` needs counter access for all users, set in the
NVIDIA Control Panel on Windows.

    python check.py --d 64
    ./run.sh time  d64_a --seed 1
    ./run.sh time  d64_b --seed 2
    ./run.sh count d64
    python summarize.py d64 --time d64_a d64_b --count d64
    python plots.py

Set `PY` and `NCU` if `python3` and `ncu` are not the right ones. The other sweeps add
`--causal`, `--d 128` or `--stages 1|3|4`.

## Notes on the numbers

- Run one measurement at a time. The GPU also drives a desktop and its clock is not locked
  (2.5-2.8 GHz seen), so differences of a few percent between tiles are not reliable.
- The d = 64 non-causal sweeps use two timing passes, the causal and d = 128 sweeps five. At
  d = 128, 52 of 174 rows still vary by more than 5% among the middle three passes, most of all
  at long N; read those as ranges.
- `heads * N` is fixed at 2^17. Q, K, V and O are 16.8 MB each for d = 64 at every N, so all
  of them fit in the 72 MB L2 together. `count_d64_big` repeats the counters with 8 times the
  data (`--log2-size 20 --fused-only --n 512 2048 16384`), which does not fit.
- Every kernel starts with a cold L2. Output still in the L2 when a kernel ends is not counted
  as a DRAM write, so fused traffic can be up to 16.8 MB too low.
- `ncu` durations are taken at base clock and are not used.
- In causal runs the unfused baseline still computes the full N x N matrices, but TFLOPS count
  only the useful half.

The kernel follows the structure of Triton's public fused attention tutorial.
