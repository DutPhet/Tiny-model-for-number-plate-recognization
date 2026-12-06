[CmdletBinding()]
param(
    [string]$PaddleOcrDir = $env:PADDLEOCR_DIR,
    [string]$Config = "configs/training/m3_rec.yml",
    [string]$RunDir = "",
    [ValidateSet("auto", "best_accuracy", "latest")][string]$Checkpoint = "auto",
    [string]$CheckpointPath = "",
    [string]$InferDir = "",
    [string]$Out = "weights/plate_rec_ppocrv5.onnx",
    [string]$ValCrops = "",
    [ValidateRange(1, 256)][int]$MaxBatchK = 2,
    [ValidateRange(2000, 1000000)][int]$ParitySamples = 2000,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($PaddleOcrDir)) {
    throw "PADDLEOCR_DIR must point to a PaddleOCR 3.x checkout containing tools/export_model.py."
}
$PaddleOcrDir = [System.IO.Path]::GetFullPath($PaddleOcrDir)
$ExportEntry = Join-Path $PaddleOcrDir "tools/export_model.py"
if (-not (Test-Path -LiteralPath $ExportEntry -PathType Leaf)) {
    throw "PaddleOCR export entry point not found: $ExportEntry"
}

Push-Location $Root
try {
    if ([System.IO.Path]::IsPathRooted($Config)) {
        $ConfigPath = [System.IO.Path]::GetFullPath($Config)
    }
    else {
        $ConfigPath = [System.IO.Path]::GetFullPath((Join-Path $Root $Config))
    }
    $RequiredFiles = @(
        $ConfigPath,
        (Join-Path $Root "configs/training/plate_dict.txt")
    )
    foreach ($RequiredFile in $RequiredFiles) {
        if (-not (Test-Path -LiteralPath $RequiredFile -PathType Leaf)) {
            throw "Required M3 export file is missing: $RequiredFile"
        }
    }

    $env:PADDLEOCR_DIR = $PaddleOcrDir
    $Arguments = @(
        (Join-Path $Root "scripts/export_ppocr.py"),
        "--paddleocr-dir", $PaddleOcrDir,
        "--config", $ConfigPath,
        "--checkpoint", $Checkpoint,
        "--max-batch-k", $MaxBatchK,
        "--parity-samples", $ParitySamples,
        "--out", $Out
    )
    if (-not [string]::IsNullOrWhiteSpace($RunDir)) {
        $Arguments += @("--run-dir", $RunDir)
    }
    if (-not [string]::IsNullOrWhiteSpace($CheckpointPath)) {
        $Arguments += @("--checkpoint-path", $CheckpointPath)
    }
    if (-not [string]::IsNullOrWhiteSpace($InferDir)) {
        $Arguments += @("--infer-dir", $InferDir)
    }
    if (-not [string]::IsNullOrWhiteSpace($ValCrops)) {
        $Arguments += @("--val-crops", $ValCrops)
    }
    if ($Force) {
        $Arguments += "--force"
    }

    Write-Host "PADDLEOCR_DIR=$PaddleOcrDir"
    Write-Host "python $($Arguments -join ' ')"
    & python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "PP-OCRv5 ONNX export exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
