# Edge ALPR evaluation tools

All outputs default to `reports/metrics/`, `reports/tables/`, `reports/figures/`, and `reports/errors/`.

## Model accuracy (M1–M4)

```powershell
python -m scripts.eval.eval_models --task m1 --data data/module1 --weights-dir weights
python -m scripts.eval.eval_models --task m3 --data data/ocr/test.tsv --provider cpu
python -m scripts.eval.eval_models --task all --data data/test --save-errors 20
```

M1/M2/M4 accept a YOLO root containing `images/val` or `images/test` and matching `labels/` folders. M3 accepts TSV/TXT rows `image<TAB>plate[<TAB>plate_1line|plate_2line]`. For `--task all`, provide a root with task folders (`m1`, `m2`, `m3`, `m4`) using those formats.

## ONNX Runtime benchmark

```powershell
python -m scripts.eval.benchmark_runtime --providers cpu cuda --batches 1 2 4 8 --warmup 20 --runs 100
python -m scripts.eval.benchmark_runtime --synthetic --providers cpu --warmup 2 --runs 5
```

The synthetic path needs the optional ONNX package and ONNX Runtime. It creates dynamic-batch input contracts for the supported M1–M4 models in a temporary folder, benchmarks them through `OnnxBackend`, then removes the models.

## End-to-end and report assets

```powershell
python -m scripts.eval.eval_pipeline --source data/test_video.mp4 --mode traffic --view-mode front --check-privacy
python -m scripts.eval.eval_pipeline --jsonl reports/run.jsonl --mode security
python -m scripts.eval.eval_pipeline --source data/test_video.mp4 --gt-plates data/gt_plates.csv
python -m scripts.eval.generate_report_assets --out-dir reports
```

The report generator reads whichever metrics JSON files exist and skips missing sections. Install `edge-alpr[report]` to generate the Matplotlib figures.
