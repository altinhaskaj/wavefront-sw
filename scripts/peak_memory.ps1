# Peak memory (working set) of each CPU version, largest size, ID 2.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\peak_memory.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
New-Item -ItemType Directory -Force build, logs | Out-Null

g++ -O3 -fopenmp src/seq/sw_seq.cpp -o build/sw_seq
g++ -O3 -fopenmp src/openmp/sw_omp_diag.cpp -o build/sw_diag
g++ -O3 -fopenmp src/openmp/sw_omp_tiled.cpp -o build/sw_tiled
g++ -O3 src/mpi/sw_mpi.cpp -o build/sw_mpi -lmsmpi
g++ -O3 -fopenmp src/hybrid/sw_hybrid.cpp -o build/sw_hybrid -lmsmpi

$log = "logs/memory_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".txt"
function Say($text) { Write-Host $text; Add-Content -Path $log -Value $text -Encoding ascii }

# Starts a program and watches the peak memory of every process named $name.
function Measure-Peak($label, $name, $exe, $argLine) {
    $out = Join-Path $env:TEMP "peak_out.txt"
    $p = Start-Process -FilePath $exe -ArgumentList $argLine -NoNewWindow -PassThru `
         -RedirectStandardOutput $out
    $peak = @{}
    while (-not $p.HasExited) {
        Get-Process -Name $name -ErrorAction SilentlyContinue | ForEach-Object {
            $peak[$_.Id] = [math]::Max([long]$peak[$_.Id], $_.PeakWorkingSet64)
        }
        Start-Sleep -Milliseconds 20
    }
    $m = $peak.Values | Measure-Object -Maximum -Sum
    Say ("{0}: processes={1} max_per_process_MB={2:N1} total_MB={3:N1}" -f `
         $label, $m.Count, ($m.Maximum / 1MB), ($m.Sum / 1MB))
    Say ("    " + (Get-Content $out | Select-Object -First 1))
}

$size = "100000 90000 2"
$seq = (Resolve-Path build/sw_seq.exe).Path
$diag = (Resolve-Path build/sw_diag.exe).Path
$tiled = (Resolve-Path build/sw_tiled.exe).Path

Say "date: $(Get-Date)  size and ID: $size"
Measure-Peak "sequential" "sw_seq" $seq $size
$env:OMP_NUM_THREADS = "4"
Measure-Peak "openmp anti-diagonal, 4 threads" "sw_diag" $diag $size
$env:OMP_NUM_THREADS = "16"
Measure-Peak "openmp tiled, 16 threads" "sw_tiled" $tiled "$size 1024"
Remove-Item Env:OMP_NUM_THREADS
Measure-Peak "mpi, 8 ranks" "sw_mpi" "mpiexec" "-n 8 build\sw_mpi.exe $size 64"
Measure-Peak "hybrid, 2 ranks x 4 threads" "sw_hybrid" "mpiexec" `
    "-n 2 -env OMP_NUM_THREADS 4 build\sw_hybrid.exe $size 8192 512"
Say "Log saved to $log"