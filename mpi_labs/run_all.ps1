# PowerShell script to run all MPI labs on Windows
$ErrorActionPreference = "Continue"

$mpiLauncher = if (Get-Command mpiexec -ErrorAction SilentlyContinue) { "mpiexec" } else { "mpirun" }
$useOversub = ($mpiLauncher -eq "mpirun")

function Invoke-Mpi {
    param([int]$Np, [string[]]$ScriptArgs)
    if ($useOversub) {
        & $mpiLauncher --oversubscribe -np $Np python @ScriptArgs
    } else {
        & $mpiLauncher -np $Np python @ScriptArgs
    }
}

Write-Host "=== Running MPI4PY Lab Suite on Windows ($mpiLauncher) ==="
Invoke-Mpi 6 @("lab01_topology.py")
Invoke-Mpi 2 @("lab02_eager_probe.py")
Invoke-Mpi 4 @("lab03_buffer_bench.py")
Invoke-Mpi 8 @("lab04_ring_overlap.py")
Invoke-Mpi 5 @("lab05_tag_forensics.py")
Invoke-Mpi 3 @("lab06_scatterv_repair.py")
Invoke-Mpi 5 @("lab06_scatterv_repair.py")
Invoke-Mpi 7 @("lab06_scatterv_repair.py")
Invoke-Mpi 4 @("lab07_collective_sync.py")
Invoke-Mpi 6 @("lab08_custom_op.py")
Invoke-Mpi 8 @("lab09_mc_integral.py")
Invoke-Mpi 6 @("lab10_stencil_2d.py")
Invoke-Mpi 9 @("lab10_stencil_2d.py")
Invoke-Mpi 2 @("lab11_derived_vector.py")
Invoke-Mpi 8 @("lab12_comm_split.py")
Invoke-Mpi 4 @("lab13_mpi_io.py")
Invoke-Mpi 6 @("lab14_dynamic_pool.py")
Write-Host "=== Done ==="
