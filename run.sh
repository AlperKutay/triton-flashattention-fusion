#!/bin/bash
# Usage (in WSL): ./run.sh time <name> [measure.py options]
#                 ./run.sh count <name> [measure.py options]
# Run one at a time: anything else on the GPU disturbs the numbers.
set -e
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python3}
NCU=${NCU:-ncu}
mode=$1; name=$2; shift 2
mkdir -p results
if [ "$mode" = time ]; then
  "$PY" measure.py time --out "results/time_$name.csv" "$@"
else
  "$NCU" --nvtx --nvtx-include "regex:cfg.*/" --print-nvtx-rename kernel --csv --page raw \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor_op_hmma.sum \
    --log-file "results/count_$name.csv" "$PY" measure.py count --out "results/count_${name}_meta.csv" "$@"
fi
