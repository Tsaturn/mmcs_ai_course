$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$labPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $labPython)) { throw 'Prepare the environment using README first.' }
function Invoke-LabPython {
    & $labPython -X utf8 @args
    if ($LASTEXITCODE -ne 0) { throw "Lab step failed: $args" }
}
if (Test-Path -LiteralPath 'results/baseline-dev.jsonl') {
    throw 'Results already exist. Inspect them; do not silently overwrite or repeat the experiment.'
}
Invoke-LabPython -m lab3.dataset
Invoke-LabPython -m pytest -q
Invoke-LabPython -m lab3.evaluate --name baseline-dev --split dev
Invoke-LabPython -m lab3.train --steps 3 --accumulation 1 --name probe
Invoke-LabPython -m lab3.train --steps 80 --name aligned
Invoke-LabPython -m lab3.evaluate --name aligned-dev --split dev --adapter adapters/aligned
Invoke-LabPython -m lab3.evaluate --name baseline-test
Invoke-LabPython -m lab3.evaluate --name aligned-test --adapter adapters/aligned
Invoke-LabPython -m lab3.report
