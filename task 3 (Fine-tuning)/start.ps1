param(
    [switch]$SetupOnly,
    [switch]$ForceSetup,
    [switch]$UseBundledUv
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT -or -not [Environment]::Is64BitOperatingSystem) {
    throw 'This launcher requires 64-bit Windows and an NVIDIA GPU with a working driver.'
}
$pythonPath = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$ready = $false
if (-not $ForceSetup -and (Test-Path -LiteralPath $pythonPath)) {
    & $pythonPath -X utf8 -m lab3.readiness --check *> $null
    $ready = $LASTEXITCODE -eq 0
}
if (-not $ready) {
    Write-Host 'Preparing the environment. First setup requires internet and several GB of downloads.'
    $uvProgram = $null
    if (-not $UseBundledUv) {
        $existingUv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
        if ($existingUv) { $uvProgram = $existingUv.Source }
    }
    if (-not $uvProgram) {
        $toolsPath = Join-Path $PSScriptRoot '.runtime/tools/uv-0.13.0'
        $uvProgram = Join-Path $toolsPath 'uv.exe'
        if (-not (Test-Path -LiteralPath $uvProgram)) {
            New-Item -ItemType Directory -Force -Path $toolsPath | Out-Null
            $archivePath = Join-Path $toolsPath 'uv.zip'
            # Pinned official Astral release and its published SHA256.
            $expectedHash = '088962f9e7b7bd9ea740c04c650b2a21c8928c345bd99ac24350dc924dba656c'
            $validArchive = (Test-Path -LiteralPath $archivePath) -and ((Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash -eq $expectedHash)
            if (-not $validArchive) {
                [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
                Invoke-WebRequest -UseBasicParsing -Uri 'https://releases.astral.sh/github/uv/releases/download/0.13.0/uv-x86_64-pc-windows-msvc.zip' -OutFile $archivePath
            }
            if ((Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash -ne $expectedHash) {
                throw 'uv archive checksum mismatch. Installation stopped.'
            }
            Expand-Archive -LiteralPath $archivePath -DestinationPath $toolsPath -Force
            if (-not (Test-Path -LiteralPath $uvProgram)) { throw 'uv.exe missing from the verified archive.' }
        }
    }
    $oldCache = $env:UV_CACHE_DIR
    $oldPythonInstall = $env:UV_PYTHON_INSTALL_DIR
    $oldDownloads = $env:UV_PYTHON_DOWNLOADS
    try {
        $env:UV_CACHE_DIR = Join-Path $PSScriptRoot '.runtime/uv-cache'
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot '.runtime/tools/python'
        $env:UV_PYTHON_DOWNLOADS = 'automatic'
        & (Join-Path $PSScriptRoot 'setup.ps1') -UvPath $uvProgram
    } finally {
        $env:UV_CACHE_DIR = $oldCache
        $env:UV_PYTHON_INSTALL_DIR = $oldPythonInstall
        $env:UV_PYTHON_DOWNLOADS = $oldDownloads
    }
} else {
    Write-Host 'Environment and models are ready. Installation skipped; no setup network requests.'
}
if ($SetupOnly) { return }
& $pythonPath -X utf8 -u (Join-Path $PSScriptRoot 'run.py')
if ($LASTEXITCODE -ne 0) { throw 'Site stopped with an error. Inspect .runtime/launcher logs.' }
