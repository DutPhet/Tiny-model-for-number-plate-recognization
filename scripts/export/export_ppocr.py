"""Export the trained PP-OCRv5 CTC branch through PaddleOCR and Paddle2ONNX."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from ._export_common import ROOT, onnx_graph_sha256, package_version, sha256_file, training_metadata, validate_sidecar
except ImportError:  # ``python scripts/export/export_ppocr.py``
    from _export_common import ROOT, onnx_graph_sha256, package_version, sha256_file, training_metadata, validate_sidecar

for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


LOGGER = logging.getLogger("export_ppocr")
CHARSET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
INPUT_SHAPE = ("batch", 3, 48, 224)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export M3 PP-OCRv5 CTC to dynamic-batch ONNX opset 17.")
    parser.add_argument("--paddleocr-dir", type=Path, default=None, help="PaddleOCR 3.x checkout; defaults to PADDLEOCR_DIR.")
    parser.add_argument("--config", type=Path, default=Path("configs/training/m3_rec.yml"))
    parser.add_argument("--run-dir", type=Path, default=None, help="Training output directory; defaults to Global.save_model_dir.")
    parser.add_argument("--checkpoint", choices=["auto", "best_accuracy", "latest"], default="auto")
    parser.add_argument("--checkpoint-path", type=Path, default=None, help="Explicit checkpoint file or prefix.")
    parser.add_argument("--infer-dir", type=Path, default=None, help="Paddle inference export directory (created if omitted).")
    parser.add_argument("--out", "--output", dest="out", type=Path, default=Path("weights/plate_rec_ppocrv5.onnx"))
    parser.add_argument("--val-list", "--val-crops", dest="val_list", type=Path, default=None,
                        help="Override the clean validation OCR list (legacy alias: --val-crops).")
    parser.add_argument("--images-dir", type=Path, default=None, help="Base directory for relative paths in the OCR list.")
    parser.add_argument("--parity-samples", type=int, default=200, help="Minimum val crops for exact decode parity (>= 1; default 200).")
    parser.add_argument("--max-batch-k", type=int, default=2, help="Verify dynamic batch through this size.")
    parser.add_argument("--force", action="store_true", help="Replace an existing ONNX output and sidecar.")
    return parser


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Reading the PaddleOCR configuration requires PyYAML.") from exc
    value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _resolve_color_order(config: dict[str, Any]) -> str:
    """Read DecodeImage.img_mode from Eval/Train transforms to keep export synced with training."""
    modes: dict[str, str] = {}
    for split in ("Eval", "Train"):
        transforms = config.get(split, {}).get("dataset", {}).get("transforms", [])
        if not isinstance(transforms, list):
            continue
        for item in transforms:
            if isinstance(item, dict) and "DecodeImage" in item:
                decode_cfg = item["DecodeImage"] or {}
                mode = str(decode_cfg.get("img_mode", "BGR")).upper()
                if mode not in {"RGB", "BGR"}:
                    raise ValueError(f"Unsupported DecodeImage.img_mode in {split}: {mode!r}")
                modes[split] = mode
                break
    if "Eval" in modes and "Train" in modes and modes["Eval"] != modes["Train"]:
        LOGGER.warning(
            "DecodeImage.img_mode differs between Train (%s) and Eval (%s); using Eval (%s).",
            modes["Train"],
            modes["Eval"],
            modes["Eval"],
        )
    return modes.get("Eval") or modes.get("Train") or "BGR"


def _repo_path(path: Path, base: Path = ROOT) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (base / path).resolve()


def _checkpoint_prefix(path: Path) -> Path:
    return path.with_suffix("") if path.suffix.lower() == ".pdparams" else path


def _resolve_checkpoint(args: argparse.Namespace, config: dict[str, Any], run_dir: Path) -> Path:
    if args.checkpoint_path is not None:
        candidate = _repo_path(args.checkpoint_path)
        prefix = _checkpoint_prefix(candidate)
        if candidate.is_file() or prefix.with_suffix(".pdparams").is_file():
            return prefix
        raise FileNotFoundError(f"Paddle checkpoint not found: {candidate}")
    choices = [args.checkpoint] if args.checkpoint != "auto" else ["best_accuracy", "latest"]
    search_dirs = [run_dir / "weights", run_dir] if (run_dir / "weights").is_dir() else [run_dir]
    for directory in search_dirs:
        for name in choices:
            prefix = directory / name
            if prefix.with_suffix(".pdparams").is_file() or prefix.is_file():
                return prefix
    raise FileNotFoundError(
        f"No {', '.join(choices)} checkpoint found under {run_dir} or its weights/ directory; expected <name>.pdparams."
    )


def _next_infer_dir() -> Path:
    base = ROOT / "runs" / "export" / "m3_rec_inference"
    candidate = base
    index = 2
    while candidate.exists():
        candidate = base.with_name(f"{base.name}{index}")
        index += 1
    return candidate


def _find_inference_files(infer_dir: Path) -> tuple[Path, Path]:
    program_candidates = [infer_dir / "inference" / "inference.json", infer_dir / "inference" / "inference.pdmodel",
                          infer_dir / "inference.json", infer_dir / "inference.pdmodel"]
    program = next((path for path in program_candidates if path.is_file()), None)
    if program is None:
        raise FileNotFoundError(f"Paddle export produced no inference.json or inference.pdmodel under {infer_dir}")
    params = program.parent / "inference.pdiparams"
    if not params.is_file():
        raise FileNotFoundError(f"Paddle export produced no parameter file beside {program}: {params}")
    return program, params


def _convert_paddle_model(program: Path, params: Path, output: Path) -> None:
    executable = shutil.which("paddle2onnx")
    if executable is None:
        raise RuntimeError("paddle2onnx executable not found; install Paddle2ONNX in the PaddleOCR environment.")
    shape_arg = "{'x': [-1, 3, 48, 224]}"
    base = [
        executable,
        "--model_dir", str(program.parent),
        "--model_filename", program.name,
        "--params_filename", params.name,
        "--save_file", str(output),
        "--opset_version", "17",
        "--enable_onnx_checker", "True",
    ]
    command = [*base, "--input_shape_dict", shape_arg]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode == 0:
        if result.stdout:
            LOGGER.info("%s", result.stdout.strip())
        return
    combined = f"{result.stdout}\n{result.stderr}"
    if "input_shape_dict" not in combined.lower() or not any(token in combined.lower() for token in ("unknown", "unrecognized", "no such option", "invalid choice")):
        raise RuntimeError(f"Paddle2ONNX conversion failed (exit {result.returncode}): {combined.strip()}")

    LOGGER.warning("This Paddle2ONNX CLI no longer accepts --input_shape_dict; converting then applying its shape optimizer.")
    retry = subprocess.run(base, text=True, capture_output=True, check=False)
    if retry.returncode != 0:
        raise RuntimeError(f"Paddle2ONNX conversion failed (exit {retry.returncode}): {retry.stderr.strip()}")
    fixed_output = output.with_name(f"{output.stem}.fixed{output.suffix}")
    optimize = [
        os.environ.get("P2O_PYTHON", sys.executable), "-m", "paddle2onnx.optimize",
        "--input_model", str(output),
        "--output_model", str(fixed_output),
        "--input_shape_dict", shape_arg,
    ]
    optimized = subprocess.run(optimize, text=True, capture_output=True, check=False)
    if optimized.returncode != 0 or not fixed_output.is_file():
        raise RuntimeError(f"Paddle2ONNX shape optimization failed: {optimized.stderr.strip()}")
    os.replace(fixed_output, output)


def _onnx_runtime_outputs(path: Path, max_batch_k: int = 2) -> tuple[Any, Any, list[Any], list[Any]]:
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("M3 verification requires numpy and onnxruntime.") from exc
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise RuntimeError(f"M3 ONNX must expose one input tensor, got {len(inputs)}")
    input_node = inputs[0]
    if len(input_node.shape) != 4 or isinstance(input_node.shape[0], int) or input_node.shape[1:] != [3, 48, 224]:
        raise RuntimeError(f"M3 ONNX input must be [batch,3,48,224], got {input_node.shape}")
    if input_node.type != "tensor(float)":
        raise RuntimeError(f"M3 ONNX input must be float32, got {input_node.type}")
    outputs = session.get_outputs()
    dummy_values: list[tuple[Any, Any]] = []
    ctc_node = None
    for batch_size in sorted({1, max(1, max_batch_k)}):
        values = session.run(None, {input_node.name: np.zeros((batch_size, 3, 48, 224), dtype=np.float32)})
        candidates = [(node, value) for node, value in zip(outputs, values)
                      if value.ndim == 3 and value.shape[0] == batch_size and value.shape[1] >= 21 and value.shape[2] == 32]
        if len(candidates) != 1:
            raise RuntimeError(
                f"M3 ONNX must expose one CTC output ({batch_size},T,32), T>=21; "
                f"actual outputs={[tuple(value.shape) for value in values]}"
            )
        output_node, value = candidates[0]
        if ctc_node is not None and output_node.name != ctc_node.name:
            raise RuntimeError("M3 ONNX CTC output name changed across batch profiles.")
        ctc_node = output_node
        if not np.isfinite(value).all():
            raise RuntimeError("M3 ONNX dummy forward returned non-finite values.")
        dummy_values.append((output_node, value))
    return session, input_node, outputs, dummy_values


def _ensure_ctc_probabilities(path: Path, output_name: str, dummy_values: Any) -> None:
    import numpy as np
    import onnx
    from onnx import helper

    sums = np.sum(dummy_values.astype(np.float32), axis=-1)
    if np.all(dummy_values >= -1e-6) and np.allclose(sums, 1.0, rtol=1e-3, atol=1e-3):
        return
    model = onnx.load(str(path), load_external_data=True)
    softmax_name = f"{output_name}_ctc_probs"
    node = helper.make_node("Softmax", [output_name], [softmax_name], axis=2, name="edge_alpr_ctc_softmax")
    model.graph.node.append(node)
    matched = False
    for graph_output in model.graph.output:
        if graph_output.name == output_name:
            graph_output.name = softmax_name
            matched = True
    if not matched:
        raise RuntimeError(f"Cannot attach CTC Softmax to ONNX output {output_name!r}")
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _verify_final(path: Path, max_batch_k: int = 2) -> tuple[str, str, int]:
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1 or len(inputs[0].shape) != 4 or isinstance(inputs[0].shape[0], int) or inputs[0].shape[1:] != [3, 48, 224] or inputs[0].type != "tensor(float)":
        shape = inputs[0].shape if inputs else None
        raise RuntimeError(f"M3 ONNX input contract mismatch: {shape}")
    outputs = session.get_outputs()
    ctc_node = None
    steps = 0
    for batch_size in sorted({1, max(1, max_batch_k)}):
        dummy_outputs = session.run(None, {inputs[0].name: np.zeros((batch_size, 3, 48, 224), dtype=np.float32)})
        candidates = [(node, value) for node, value in zip(outputs, dummy_outputs)
                      if value.ndim == 3 and value.shape[0] == batch_size and value.shape[1] >= 21 and value.shape[2] == 32]
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one CTC output [{batch_size},T,32] (T>=21), got {[tuple(value.shape) for value in dummy_outputs]}")
        node, value = candidates[0]
        if ctc_node is not None and node.name != ctc_node.name:
            raise RuntimeError("M3 CTC output name changed across batch profiles.")
        ctc_node = node
        if not np.isfinite(value).all() or np.any(value < -1e-6):
            raise RuntimeError("M3 ONNX CTC probabilities contain invalid values.")
        if not np.allclose(value.astype(np.float32).sum(axis=-1), 1.0, rtol=1e-3, atol=1e-3):
            raise RuntimeError("M3 ONNX output is not normalized over the 32 CTC classes.")
        steps = int(value.shape[1])
    if ctc_node is None:
        raise RuntimeError("M3 ONNX has no CTC output.")
    return inputs[0].name, ctc_node.name, steps


def _resolve_val_list(config: dict[str, Any], config_path: Path, override: Path | None) -> Path:
    if override is not None:
        candidate = _repo_path(override)
        if not candidate.is_file():
            raise FileNotFoundError(f"M3 val list not found: {candidate}")
        return candidate
    values = config.get("Eval", {}).get("dataset", {}).get("label_file_list", [])
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise ValueError("M3 config Eval.dataset.label_file_list must be a list.")
    resolved: list[Path] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        raw_path = Path(value)
        candidate = _repo_path(raw_path)
        if not raw_path.is_absolute() and not candidate.is_file():
            config_rel = (config_path.parent / raw_path).resolve()
            if config_rel.is_file():
                candidate = config_rel
        resolved.append(candidate)
    if not resolved:
        raise ValueError(f"No validation label file listed in {config_path}.")
    val_named = [candidate for candidate in resolved if "val" in candidate.name.lower()]
    ordered = val_named + [candidate for candidate in resolved if candidate not in val_named]
    for candidate in ordered:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"M3 val list not found: {ordered}. Pass --val-list explicitly.")


def _resolve_eval_data_dir(config: dict[str, Any], config_path: Path) -> Path | None:
    raw = config.get("Eval", {}).get("dataset", {}).get("data_dir")
    if not isinstance(raw, str) or not raw.strip():
        return None
    raw_path = Path(raw).expanduser()
    if raw_path.is_absolute():
        return raw_path.resolve()
    repo_rel = (ROOT / raw_path).resolve()
    if repo_rel.is_dir():
        return repo_rel
    config_rel = (config_path.parent / raw_path).resolve()
    return config_rel if config_rel.is_dir() else repo_rel


def _read_val_crops(
    path: Path,
    minimum: int,
    images_dir: Path | None = None,
    config_data_dir: Path | None = None,
) -> list[tuple[Path, str, str]]:
    samples: list[tuple[Path, str, str]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        row = line.strip()
        if not row:
            continue
        fields = row.split("\t")
        layout = fields[2].strip() if len(fields) >= 3 and fields[2].strip() in {"plate_1line", "plate_2line"} else "plate_1line"
        if len(fields) >= 2:
            fields = fields[:2]
        else:
            fields = row.rsplit(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"Malformed val row {path}:{line_no}")
        image_value = Path(fields[0]).expanduser()
        if image_value.is_absolute():
            image = image_value.resolve()
        elif images_dir is not None:
            image = (images_dir / image_value).resolve()
        else:
            candidates = [(path.parent / image_value).resolve()]
            if config_data_dir is not None:
                candidates.append((config_data_dir / image_value).resolve())
            candidates.append((ROOT / image_value).resolve())
            image = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        if not image.is_file():
            raise FileNotFoundError(f"M3 validation crop missing at {path}:{line_no}: {image}")
        samples.append((image, fields[1], layout))
    if len(samples) < minimum:
        raise ValueError(f"M3 export parity requires at least {minimum} val crops; found {len(samples)} in {path}.")
    return samples


def _ctc_greedy(probabilities: Any, charset: str) -> str:
    import numpy as np

    ids = np.asarray(probabilities, dtype=np.float32).argmax(axis=-1).reshape(-1)
    result: list[str] = []
    previous = -1
    for idx in ids:
        token = int(idx)
        if token != previous and token != 0 and token - 1 < len(charset):
            result.append(charset[token - 1])
        previous = token
    return "".join(result)


def _parity_check(program: Path, params: Path, onnx_path: Path, meta: dict[str, Any], val_samples: list[tuple[Path, str, str]], min_samples: int = 200) -> dict[str, Any]:
    try:
        import cv2
        import numpy as np
        import paddle
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("M3 export parity requires PaddlePaddle, OpenCV, NumPy, and ONNX Runtime.") from exc
    paddle.disable_static()
    paddle.set_device("cpu")
    paddle_model = paddle.jit.load(str(program.with_suffix("")))
    paddle_model.eval()
    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_input_name = ort_session.get_inputs()[0].name
    input_meta = meta["input"]
    exact = 0
    from edge_alpr.plate.unwrap import prepare_ocr_image

    tensors: list[np.ndarray] = []
    for image_path, _, layout in val_samples:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode val crop {image_path}")
        tensors.append(
            prepare_ocr_image(
                image, layout, target_hw=(48, 224), resize_mode="pad_right",
                color_order=str(input_meta["color_order"]), mean=input_meta["mean"],
                std=input_meta["std"], scale=float(input_meta["scale"]),
            )
        )

    batch_size = 32
    with paddle.no_grad():
        for start in range(0, len(tensors), batch_size):
            batch = np.stack(tensors[start : start + batch_size], axis=0)
            paddle_out = paddle_model(paddle.to_tensor(batch))
            if isinstance(paddle_out, (list, tuple)):
                paddle_out = paddle_out[0]
            paddle_value = np.asarray(paddle_out.numpy(), dtype=np.float32)
            ort_value = np.asarray(ort_session.run(None, {ort_input_name: batch})[0], dtype=np.float32)
            if paddle_value.ndim != 3 or paddle_value.shape[0] != batch.shape[0] or paddle_value.shape[2] != 32:
                raise ValueError(f"Paddle inference output is not (B,T,32): {paddle_value.shape}")
            if not (np.all(paddle_value >= -1e-6) and np.allclose(paddle_value.sum(axis=-1), 1.0, atol=1e-3, rtol=1e-3)):
                shifted = paddle_value - paddle_value.max(axis=-1, keepdims=True)
                exp = np.exp(shifted)
                paddle_value = exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)
            for p_row, o_row in zip(paddle_value, ort_value):
                if _ctc_greedy(p_row, meta["charset"]) == _ctc_greedy(o_row, meta["charset"]):
                    exact += 1
    ratio = exact / len(val_samples) if val_samples else 0.0
    return {"samples": len(val_samples), "decoded_exact_match": ratio, "passed": len(val_samples) >= min_samples and ratio >= 0.97}


def _write_parity_report(model_path: Path, parity: dict[str, Any], min_samples: int = 200) -> Path:
    report = ROOT / "report" / "metrics" / "export_parity_m3_ocr.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps({"module": "m3_ocr", "model": str(model_path), "onnx_sha256": sha256_file(model_path),
                    "thresholds": {"samples_min": min_samples, "decoded_exact_match_min": 0.97},
                    "parity": parity}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def export(args: argparse.Namespace) -> Path:
    config_path = _repo_path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"M3 training config not found: {config_path}")
    if args.max_batch_k < 1 or args.parity_samples < 1:
        raise ValueError("--max-batch-k must be >= 1 and --parity-samples must be >= 1.")
    config = _load_yaml(config_path)
    charset_path = ROOT / "configs" / "training" / "plate_dict.txt"
    if not charset_path.is_file():
        raise FileNotFoundError(f"M3 character dictionary not found: {charset_path}")
    charset_rows = charset_path.read_text(encoding="utf-8-sig").splitlines()
    charset = "".join(charset_rows)
    if len(charset_rows) != 31 or charset != CHARSET:
        raise ValueError("plate_dict.txt must contain exactly the 31 contract characters in order.")

    paddleocr_value = args.paddleocr_dir or (Path(os.environ["PADDLEOCR_DIR"]) if os.environ.get("PADDLEOCR_DIR") else None)
    if paddleocr_value is None:
        raise ValueError("Set PADDLEOCR_DIR or pass --paddleocr-dir to a PaddleOCR 3.x checkout.")
    paddleocr_dir = paddleocr_value.expanduser().resolve()
    export_entry = paddleocr_dir / "tools" / "export_model.py"
    if not export_entry.is_file():
        raise FileNotFoundError(f"PaddleOCR export entry point not found: {export_entry}")

    global_cfg = config.get("Global", {})
    color_order = _resolve_color_order(config)
    max_text_length = int(global_cfg.get("max_text_length", 10))
    run_dir = _repo_path(args.run_dir) if args.run_dir else _repo_path(Path(str(global_cfg.get("save_model_dir", "runs/train/m3_plate_ppocrv5_bgr"))))
    checkpoint = _resolve_checkpoint(args, config, run_dir)
    run_dir = checkpoint.parent.parent if checkpoint.parent.name == "weights" else checkpoint.parent
    output = _repo_path(args.out)
    sidecar_path = output.with_suffix(".meta.json")
    if not args.force and (output.exists() or sidecar_path.exists()):
        raise FileExistsError(f"Output already exists; pass --force to replace: {output} / {sidecar_path}")
    # The generic template points to a pre-materialized dataset. Prefer the
    # selected checkpoint's resolved manifest, respecting explicit overrides.
    val_config_path = config_path
    if config_path == ROOT / "configs/training/m3_rec.yml" and (run_dir / "config.yaml").is_file():
        val_config_path = run_dir / "config.yaml"
    val_config = _load_yaml(val_config_path) if val_config_path != config_path else config
    val_list = _resolve_val_list(val_config, val_config_path, args.val_list)
    images_dir = _repo_path(args.images_dir) if args.images_dir else None
    config_data_dir = _resolve_eval_data_dir(val_config, val_config_path)
    val_samples = _read_val_crops(val_list, args.parity_samples, images_dir, config_data_dir=config_data_dir)
    infer_dir = _repo_path(args.infer_dir) if args.infer_dir else _next_infer_dir()
    if infer_dir.exists() and any(infer_dir.iterdir()):
        raise FileExistsError(f"Paddle inference export directory is not empty: {infer_dir}")
    infer_dir.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(export_entry),
        "-c", str(config_path),
        "-o",
        f"Global.pretrained_model={checkpoint}",
        f"Global.save_inference_dir={infer_dir}",
    ]
    LOGGER.info("Exporting checkpoint=%s via %s", checkpoint, export_entry)
    LOGGER.info("pretrained_model=%s", checkpoint)
    # The training YAML uses project-relative dictionary and dataset paths.
    # Invoke the PaddleOCR tool from this repository root, as train_m3.sh does.
    subprocess.run(command, cwd=ROOT, check=True)
    program, params = _find_inference_files(infer_dir)
    LOGGER.info("Converting Paddle inference graph %s to %s (opset 17, input=%s)", program, output, INPUT_SHAPE)
    _convert_paddle_model(program, params, output)

    _, input_node, _, ctc = _onnx_runtime_outputs(output, args.max_batch_k)
    output_node, value = ctc[0]
    _ensure_ctc_probabilities(output, output_node.name, value)
    input_name, output_name, ctc_steps = _verify_final(output, args.max_batch_k)
    try:
        paddleocr_version = importlib.metadata.version("paddleocr")
    except importlib.metadata.PackageNotFoundError:
        paddleocr_version = "unknown"

    payload: dict[str, Any] = {
        "schema_version": 3,
        "module": "m3_ocr",
        "arch": "ppocr",
        "framework": {"name": "PaddleOCR", "version": paddleocr_version},
        "base_weights": str(checkpoint),
        "charset": charset,
        "input_hw": [48, 224],
        "output_layout": "ctc_probs_NTC",
        "preprocess": {
            "resize_mode": "pad_right",
            "pad_value": 0,
            "color_order": color_order,
            "mean": 0.5,
            "std": 0.5,
            "scale": 1.0 / 255.0,
        },
        "postprocess": {"use_nms": False, "blank_idx": 0, "min_timesteps": 21},
        "input": {
            "name": input_name,
            "shape": list(INPUT_SHAPE),
            "dtype": "float32",
            "resize": "rec_resize_img",
            "pad_value": 0,
            "color_order": color_order,
            "scale": 1.0 / 255.0,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "output": {
            "name": output_name,
            "shape": ["batch", ctc_steps, 32],
            "layout": "ctc_probs_NTC",
            "score_activation": "softmax",
        },
        "ocr": {
            "rec_image_shape": [3, 48, 224],
            "ctc_steps": ctc_steps,
            "max_text_length": max_text_length,
            "decode": "ctc_greedy",
        },
        "train_meta": training_metadata("m3_ocr", config_path, checkpoint, run_dir=run_dir),
        "onnx_sha256": sha256_file(output),
    }
    model = __import__("onnx").load(str(output), load_external_data=True)
    graph_sha256 = onnx_graph_sha256(model)
    payload["embedded_graph_sha256"] = graph_sha256
    embedded = {
        "module": "m3_ocr",
        "arch": "ppocr",
        "input_hw": json.dumps([48, 224]),
        "charset": charset,
        "output_layout": "ctc_probs_NTC",
        "preprocess": json.dumps(payload["preprocess"], separators=(",", ":")),
        "postprocess": json.dumps(payload["postprocess"], separators=(",", ":")),
        "onnx_sha256": graph_sha256,
    }
    metadata = {
        **embedded,
        "edge_alpr.module": "m3_ocr",
        "edge_alpr.arch": "ppocr",
        "edge_alpr.input_hw": json.dumps([48, 224]),
        "edge_alpr.version": package_version(),
        "edge_alpr.input_size": "224x48",
        "edge_alpr.charset": charset,
        "edge_alpr.output_layout": "ctc_probs_NTC",
        "edge_alpr.preprocess": json.dumps(payload["preprocess"], separators=(",", ":")),
        "edge_alpr.postprocess": json.dumps(payload["postprocess"], separators=(",", ":")),
        "edge_alpr.onnx_sha256": graph_sha256,
        "edge_alpr.opset": "17",
    }
    current = {item.key: item.value for item in model.metadata_props}
    current.update(metadata)
    del model.metadata_props[:]
    for key, value in sorted(current.items()):
        item = model.metadata_props.add()
        item.key, item.value = key, value
    __import__("onnx").checker.check_model(model)
    __import__("onnx").save(model, str(output))
    payload["onnx_sha256"] = sha256_file(output)
    parity = _parity_check(program, params, output, payload, val_samples, min_samples=args.parity_samples)
    if parity["passed"] is not True:
        raise RuntimeError(f"M3 export parity gate failed: {parity}")
    validate_sidecar(payload)
    sidecar_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    parity_path = _write_parity_report(output, parity, min_samples=args.parity_samples)
    LOGGER.info("Exported m3_ocr: %s (B,%d,32); SHA-256=%s", output, ctc_steps, payload["onnx_sha256"])
    LOGGER.info("Sidecar: %s", sidecar_path)
    LOGGER.info("Parity report: %s", parity_path)
    return output


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        export(args)
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        LOGGER.error("PaddleOCR export failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
