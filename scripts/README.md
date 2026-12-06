# Script tools for Edge ALPR v5.1

The scripts cover the four runtime modules: M1 vehicle detection, M2 plate detection, M3 OCR, and M4 face detection.

## Main commands

- `draw_zone.py`: edit `camera.capture_polygon`, append `camera.ignore_polygons`, or set `security.monitor_polygon`; supports mouse editing and `--points ... --no-gui`.
- `prepare_datasets.py`: validate M1/M2/M4 YOLO labels and prepare M3 OCR manifests.
- `data/build_m1_dataset.py`: build M1 data with `car`, `motorcycle`, `truck`, `bus` IDs 0–3.
- `train_yolo.py`: fine-tune YOLO11n for M1, M2, or M4. For example:
  - `python scripts/train_yolo.py --task m1 --data data/m1_dataset/data.yaml --workers 4 --epochs 100 --batch-size 16`
  - `python scripts/train_yolo.py --task m2 --data data/m2_dataset/data.yaml --workers 4 --epochs 100 --batch-size 16`
  - `python scripts/train_yolo.py --task m4 --data data/m4_dataset/data.yaml --workers 4 --epochs 100 --batch-size 16`
- `train_dfine.py`: fine-tune D-FINE-N for the four M1 classes.
- `train_m3.sh` / `train_m3.ps1`: train the PaddleOCR recognition model.
- `export_onnx.py`: export M1/M2/M4 YOLO and M3 PP-OCR contracts; M1 output is `(1, 8, 5040)` and M4 pure detect output is `(1, 5, 5040)`.
- `export_dfine_onnx.py` / `export_lprnet_onnx.py`: export the D-FINE-N and LPRNet comparison models.
- `verify_onnx_contracts.py`: check M1/M2/M3/M4, with optional D-FINE-N and LPRNet profiles.

## Evaluation tools

`eval_models.py`, `eval/eval_models.py`, `eval_e2e_video.py`, `benchmark_pipeline.py`, and `eval/benchmark_runtime.py` cover model and pipeline metrics for M1–M4. Use each CLI's `--help` for its arguments.
