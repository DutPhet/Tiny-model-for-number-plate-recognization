[CmdletBinding()]
param(
    [string]$Cfg = "configs/training/m3_rec.yml",
    [string]$Pretrained = "weights/latin_PP-OCRv5_mobile_rec_pretrained.pdparams",
    [ValidateRange(1, 2147483647)][int]$Batch = 256,
    [ValidateRange(1, 2147483647)][int]$Epochs = 100,
    [ValidateSet("gpu", "cpu")][string]$Device = "gpu",
    [ValidateRange(0, 2147483647)][int]$Workers = 8,
    [switch]$DryRun,
    [string[]]$Overrides = @()
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$PaddleOcrDirValue = $env:PADDLEOCR_DIR
if ([string]::IsNullOrWhiteSpace($PaddleOcrDirValue)) {
    throw "PADDLEOCR_DIR must point to a PaddleOCR 3.x checkout containing tools/train.py."
}
$PaddleOcrDir = [System.IO.Path]::GetFullPath($PaddleOcrDirValue)
$TrainEntry = Join-Path $PaddleOcrDir "tools/train.py"
if (-not (Test-Path -LiteralPath $TrainEntry -PathType Leaf)) {
    throw "PaddleOCR training entry point not found: $TrainEntry"
}

Push-Location $Root
try {
    if (-not [System.IO.Path]::IsPathRooted($Cfg)) { $Cfg = Join-Path $Root $Cfg }
    if (-not [System.IO.Path]::IsPathRooted($Pretrained)) { $Pretrained = Join-Path $Root $Pretrained }
    $Cfg = [System.IO.Path]::GetFullPath($Cfg)
    $Pretrained = [System.IO.Path]::GetFullPath($Pretrained)

    $RequiredFiles = @(
        $Cfg,
        (Join-Path $Root "configs/training/plate_dict.txt"),
        $Pretrained,
        (Join-Path $Root "data/processed/module3_ocr/train_ctc_48x224.txt"),
        (Join-Path $Root "data/processed/module3_ocr/val_ctc_48x224.txt")
    )
    foreach ($RequiredFile in $RequiredFiles) {
        if (-not (Test-Path -LiteralPath $RequiredFile -PathType Leaf)) {
            throw "Required training file is missing: $RequiredFile"
        }
    }

    $RunBase = Join-Path $Root "runs/train/m3_rec"
    $RunDir = $RunBase
    $Suffix = 2
    while (Test-Path -LiteralPath $RunDir) {
        $RunDir = "${RunBase}${Suffix}"
        $Suffix++
    }
    $UseGpu = if ($Device -eq "gpu") { "true" } else { "false" }
    $PaddleOverrides = @(
        "Global.pretrained_model=$Pretrained",
        "Global.epoch_num=$Epochs",
        "Global.use_gpu=$UseGpu",
        "Global.save_model_dir=$RunDir",
        "Global.save_res_path=$(Join-Path $RunDir 'predicts.txt')",
        "Train.loader.batch_size_per_card=$Batch",
        "Train.loader.num_workers=$Workers",
        "Eval.loader.batch_size_per_card=$Batch",
        "Eval.loader.num_workers=$Workers"
    ) + $Overrides
    $Arguments = @($TrainEntry, "-c", $Cfg, "-o") + $PaddleOverrides

    Write-Host "pretrained_model=$Pretrained"
    Write-Host "run_output=$RunDir"
    Write-Host "python $($Arguments -join ' ')"
    if ($DryRun) {
        Write-Host "Dry run: paths and PaddleOCR entry point are valid; training was not started."
        exit 0
    }

    New-Item -ItemType Directory -Path $RunDir -Force:$false | Out-Null
    Copy-Item -LiteralPath $Cfg -Destination (Join-Path $RunDir "training_config.yml")
    & python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "PaddleOCR training exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
