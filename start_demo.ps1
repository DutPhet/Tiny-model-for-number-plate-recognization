$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $demoPython = Join-Path $PSScriptRoot ".venv-yolo\Scripts\python.exe"
    if (!(Test-Path -LiteralPath $demoPython)) {
        throw "Missing .venv-yolo\Scripts\python.exe"
    }
    Write-Host "VN-EdgeAlpr Web Demo  http://127.0.0.1:8000"
    & $demoPython -m demo.server
    $demoExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $demoExitCode
