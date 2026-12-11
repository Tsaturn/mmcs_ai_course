$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Install uv first: https://docs.astral.sh/uv/' }
function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Setup failed: $Program" }
}
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    Invoke-Checked 'uv' @('venv','--python','3.13','.venv')
}
Invoke-Checked 'uv' @('pip','install','--python','.venv/Scripts/python.exe','torch==2.6.0+cu124','--index-url','https://download.pytorch.org/whl/cu124')
Invoke-Checked 'uv' @('pip','install','--python','.venv/Scripts/python.exe','-r','requirements-local-lock.txt')
Invoke-Checked '.venv/Scripts/python.exe' @('-c','import torch; assert torch.cuda.is_available(), "CUDA unavailable: check the NVIDIA driver"; print(torch.cuda.get_device_name(0))')
Invoke-Checked '.venv/Scripts/python.exe' @('-X','utf8','-m','lab3.search_models')
Write-Host 'Setup complete. Run: .\.venv\Scripts\python.exe -X utf8 run.py'
