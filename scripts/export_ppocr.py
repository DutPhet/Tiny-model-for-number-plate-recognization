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
except ImportError:  # ``python scripts/export_ppocr.py``
    from _export_common import ROOT, onnx_graph_sha256, package_version, sha256_file, training_metadata, validate_sidecar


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
    parser.add_argument("--out", type=Path, default=Path("weights/plate_rec_ppocrv5.onnx"))
    parser.add_argument("--val-crops", type=Path, default=None, help="Override the clean val OCR label list.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Base directory for relative paths in val manifest.")
    parser.add_argument("--parity-samples", type=int, default=2000, help="Minimum val crops for exact decode parity (§8.1).")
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
    for name in choices:
        prefix = run_dir / name
        if prefix.with_suffix(".pdparams").is_file() or prefix.is_file():
            return prefix
    raise FileNotFoundError(
        f"No {', '.join(choices)} checkpoint found under {run_dir}; expected <name>.pdparams."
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
    value = config.get("EdgeALPR", {}).get("val_source_manifest")
    if isinstance(value, str) and value.strip():
        candidate = _repo_path(Path(value))
        if not candidate.is_file():
            raise FileNotFoundError(f"M3 raw validation manifest not found: {candidate}")
        return candidate
    values = config.get("Eval", {}).get("dataset", {}).get("label_file_list", [])
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise ValueError("M3 config Train.dataset.label_file_list must be a list.")
    candidates = [
        _repo_path(Path(value)) for value in values
        if isinstance(value, str) and "val" in Path(value).name.lower()
    ]
    if not candidates:
        raise ValueError(f"No validation label file listed in {config_path}.")
    return next((candidate for candidate in candidates if candidate.is_file()), candidates[0])


def _read_val_crops(path: Path, minimum: int, images_dir: Path | None = None) -> list[tuple[Path, str, str]]:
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
        base = images_dir or ROOT
        image = image_value.resolve() if image_value.is_absolute() else (base / image_value).resolve()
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


def _parity_check(program: Path, params: Path, onnx_path: Path, meta: dict[str, Any], val_samples: list[tuple[Path, str, str]]) -> dict[str, Any]:
    try:
        import cv2
        import numpy as np
        import paddle.inference as paddle_infer
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("M3 export parity requires Paddle Inference, OpenCV, NumPy, and ONNX Runtime.") from exc
    paddle_config = paddle_infer.Config(str(program), str(params))
    paddle_config.disable_gpu()
    paddle_config.switch_ir_optim(True)
    predictor = paddle_infer.create_predictor(paddle_config)
    paddle_input_name = predictor.get_input_names()[0]
    paddle_output_name = predictor.get_output_names()[0]
    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_meta = meta["input"]
    exact = 0
    from edge_alpr.plate.unwrap import prepare_ocr_image

    for image_path, _, layout in val_samples:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode val crop {image_path}")
        tensor = prepare_ocr_image(
            image, layout, target_hw=(48, 224), resize_mode="pad_right",
            color_order=str(input_meta["color_order"]), mean=input_meta["mean"],
            std=input_meta["std"], scale=float(input_meta["scale"]),
        )[None, ...]
        handle = predictor.get_input_handle(paddle_input_name)
        handle.reshape(tensor.shape)
        handle.copy_from_cpu(tensor)
        predictor.run()
        paddle_value = np.asarray(predictor.get_output_handle(paddle_output_name).copy_to_cpu(), dtype=np.float32)
        ort_value = np.asarray(ort_session.run(None, {ort_session.get_inputs()[0].name: tensor})[0], dtype=np.float32)
        if paddle_value.ndim != 3 or paddle_value.shape[0] != 1 or paddle_value.shape[2] != 32:
            raise ValueError(f"Paddle inference output is not (1,T,32): {paddle_value.shape}")
        if not (np.all(paddle_value >= -1e-6) and np.allclose(paddle_value.sum(axis=-1), 1.0, atol=1e-3, rtol=1e-3)):
            shifted = paddle_value - paddle_value.max(axis=-1, keepdims=True)
            exp = np.exp(shifted)
            paddle_value = exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)
        if _ctc_greedy(paddle_value[0], meta["charset"]) == _ctc_greedy(ort_value[0], meta["charset"]):
            exact += 1
    ratio = exact / len(val_samples) if val_samples else 0.0
    return {"samples": len(val_samples), "decoded_exact_match": ratio, "passed": len(val_samples) >= 2000 and ratio >= 0.995}


def _update_manifest(model_path: Path) -> None:
    try:
        rel = model_path.resolve().relative_to((ROOT / "weights").resolve())
    except ValueError:
        return
    manifest = ROOT / "weights" / "MANIFEST.sha256"
    lines = manifest.read_text(encoding="utf-8-sig").splitlines() if manifest.exists() else []
    relative = str(rel).replace("\\", "/")
    lines = [line for line in lines if not line.strip().endswith(relative)]
    lines.append(f"{sha256_file(model_path)}  {relative}")
    manifest.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _write_parity_report(model_path: Path, parity: dict[str, Any]) -> Path:
    report = ROOT / "reports" / "export_parity_m3_ocr.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps({"module": "m3_ocr", "model": str(model_path), "onnx_sha256": sha256_file(model_path),
                    "thresholds": {"samples_min": 2000, "decoded_exact_match_min": 0.995},
                    "parity": parity}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def export(args: argparse.Namespace) -> Path:
    config_path = _repo_path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"M3 training config not found: {config_path}")
    if args.max_batch_k < 1 or args.parity_samples < 2000:
        raise ValueError("--max-batch-k must be >= 1 and --parity-samples must be >= 2000 (§8.1).")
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
    run_dir = _repo_path(args.run_dir) if args.run_dir else _repo_path(Path(str(global_cfg.get("save_model_dir", "runs/train/m3_rec"))))
    checkpoint = _resolve_checkpoint(args, config, run_dir)
    output = _repo_path(args.out)
    sidecar_path = output.with_suffix(".meta.json")
    if not args.force and (output.exists() or sidecar_path.exists()):
        raise FileExistsError(f"Output already exists; pass --force to replace: {output} / {sidecar_path}")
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
    val_list = _resolve_val_list(config, config_path, args.val_crops)
    images_dir = _repo_path(args.images_dir) if args.images_dir else None
    val_samples = _read_val_crops(val_list, args.parity_samples, images_dir)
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
            "resize_mode": "pad_right", "pad_value": 114, "color_order": "RGB",
            "mean": 0.5, "std": 0.5, "scale": 1.0 / 255.0,
        },
        "postprocess": {"use_nms": False, "blank_idx": 0, "min_timesteps": 21},
        "input": {
            "name": input_name,
            "shape": list(INPUT_SHAPE),
            "dtype": "float32",
            "resize": "rec_resize_img",
            "pad_value": 0,
            "color_order": "RGB",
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
            "max_text_length": 10,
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
    parity = _parity_check(program, params, output, payload, val_samples)
    if parity["passed"] is not True:
        raise RuntimeError(f"M3 export parity gate failed: {parity}")
    validate_sidecar(payload)
    sidecar_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _update_manifest(output)
    parity_path = _write_parity_report(output, parity)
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
