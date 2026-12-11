#!/usr/bin/env bash
set -euo pipefail

if command -v mpirun >/dev/null 2>&1; then
  RUN=(mpirun --oversubscribe)
elif command -v mpiexec >/dev/null 2>&1; then
  RUN=(mpiexec)
else
  echo "Neither mpirun nor mpiexec found in PATH" >&2
  exit 1
fi

echo "=== Running MPI4PY Lab Suite (${RUN[*]}) ==="
"${RUN[@]}" -np 6 python lab01_topology.py
"${RUN[@]}" -np 2 python lab02_eager_probe.py
"${RUN[@]}" -np 4 python lab03_buffer_bench.py
"${RUN[@]}" -np 8 python lab04_ring_overlap.py
"${RUN[@]}" -np 5 python lab05_tag_forensics.py
"${RUN[@]}" -np 3 python lab06_scatterv_repair.py
"${RUN[@]}" -np 5 python lab06_scatterv_repair.py
"${RUN[@]}" -np 7 python lab06_scatterv_repair.py
"${RUN[@]}" -np 4 python lab07_collective_sync.py
"${RUN[@]}" -np 6 python lab08_custom_op.py
"${RUN[@]}" -np 8 python lab09_mc_integral.py
"${RUN[@]}" -np 6 python lab10_stencil_2d.py
"${RUN[@]}" -np 9 python lab10_stencil_2d.py
"${RUN[@]}" -np 2 python lab11_derived_vector.py
"${RUN[@]}" -np 8 python lab12_comm_split.py
"${RUN[@]}" -np 4 python lab13_mpi_io.py
"${RUN[@]}" -np 6 python lab14_dynamic_pool.py
echo "=== All labs completed ==="
