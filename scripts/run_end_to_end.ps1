# End-to-end run on synthetic data: generate -> train -> R report -> tests.
# Usage:  .\scripts\run_end_to_end.ps1 [-Quick] [-Dirty]
param(
    [switch]$Quick,
    [switch]$Dirty,
    [string]$Rscript = "C:\Program Files\R\R-4.6.2\bin\Rscript.exe"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"

Write-Host "== 1/3 Train (both tasks x 4 models)"
$trainArgs = @("-m", "ma685", "train")
if ($Quick) { $trainArgs += "--quick" }
if ($Dirty) { $trainArgs += "--dirty" }
& $py @trainArgs
if ($LASTEXITCODE -ne 0) { throw "training failed" }

Write-Host "== 2/3 R analysis and report"
if (Test-Path $Rscript) {
    & $Rscript analysis\run_analysis.R
    if ($LASTEXITCODE -ne 0) { throw "R analysis failed" }
} else {
    Write-Warning "Rscript not found at $Rscript; skipping the R report (pass -Rscript <path>)."
}

Write-Host "== 3/3 Fast tests"
& $py -m pytest -m "not slow" -q
if ($LASTEXITCODE -ne 0) { throw "tests failed" }

$run = Get-Content runs\latest.txt
Write-Host "Done. Run folder: runs\$run   Report: analysis\output\$run\report.html"
Write-Host "Serve it: $py -m ma685 serve"
