"""Export a YOLO/PaddleOCR checkpoint to ONNX and write v5.1 contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edge_alpr.types import PLATE_CHARSET, PLATE_LAYOUTS, VEHICLE_CLASSES

try:
    from scripts.export._export_common import onnx_graph_sha256, onnx_tensor_shape, sha256_file
except ImportError:
    from _export_common import onnx_graph_sha256, onnx_tensor_shape, sha256_file


TASK_CONTRACTS: dict[str, dict[str, Any]] = {
    "m1": {"module": "m1_vehicle", "arch": "yolo", "input_hw": (384, 640), "classes": VEHICLE_CLASSES, "task": "detect", "channels": 8},
    "m2": {"module": "m2_plate", "arch": "yolo", "input_hw": (384, 384), "classes": PLATE_LAYOUTS, "task": "detect", "channels": 6},
    "m3": {"module": "m3_ocr", "arch": "ppocr", "input_hw": (48, 224), "charset": PLATE_CHARSET, "task": "ocr"},
}

DEFAULT_OUTPUTS: dict[str, Path] = {
    "m1": Path("weights/vehicle_yolo11n.onnx"),
    "m2": Path("weights/plate_yolo11n.onnx"),
    "m3": Path("weights/plate_rec_ppocrv5.onnx"),
}

def _preprocess_contract(task: str) -> dict[str, Any]:
    if task == "m3":
        return {"resize_mode": "pad_right", "pad_value": 114, "color_order": "RGB",
                "mean": 0.5, "std": 0.5, "scale": 1.0 / 255.0}
    mode = "letterbox" if task in {"m1", "m2"} else "stretch"
    return {"resize_mode": mode, "pad_value": 114, "color_order": "RGB",
            "mean": 0.0, "std": 1.0, "scale": 1.0 / 255.0}


def _postprocess_contract(task: str) -> dict[str, Any]:
    if task == "m3":
        return {"use_nms": False, "blank_idx": 0, "min_timesteps": 21}
    return {"use_nms": task in {"m1", "m2"}}


def _wants_dynamic(args: argparse.Namespace, task: str) -> bool:
    if task == "m3":
        return True
    return task == "m2" and not bool(getattr(args, "static_batch", False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASK_CONTRACTS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="YOLO .pt, OCR .pdparams, or source M3 ONNX")
    parser.add_argument("--output", "--out", dest="output", type=Path, default=None,
                        help="Output ONNX path (mặc định lưu vào thư mục weights/ ở gốc dự án)")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic", action="store_true", help="Explicitly request dynamic batch for M2/M3")
    parser.add_argument("--static-batch", action="store_true", help="Export a fixed batch=1 graph for M2 (PP-OCR stays dynamic)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing model and sidecar")
    parser.add_argument("--m3-config", type=Path, default=Path("configs/training/m3_rec.yml"))
    parser.add_argument("--paddleocr-dir", type=Path)
    parser.add_argument("--val-list", "--val-crops", dest="val_list", type=Path, default=None,
                        help="Override validation OCR manifest for M3 parity check")
    parser.add_argument("--images-dir", type=Path, default=None,
                        help="Base directory for relative image paths in the M3 validation manifest")
    parser.add_argument("--parity-samples", type=int, default=2000,
                        help="Minimum validation crops for M3 Paddle/ONNX decode parity (>= 1)")
    return parser




def _resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

def _metadata_values(task: str) -> dict[str, str]:
    contract = TASK_CONTRACTS[task]
    values = {
        "module": str(contract["module"]),
        "arch": str(contract["arch"]),
        "input_hw": json.dumps(list(contract["input_hw"])),
        "version": "5.1",
        "preprocess": json.dumps(_preprocess_contract(task), separators=(",", ":")),
        "postprocess": json.dumps(_postprocess_contract(task), separators=(",", ":")),
    }
    if "classes" in contract:
        values["classes"] = json.dumps(list(contract["classes"]), ensure_ascii=False)
        values["class_names"] = values["classes"]
    if "charset" in contract:
        values["charset"] = str(contract["charset"])
    return values


def _read_graph(path: Path) -> tuple[Any, list[int | str], list[int | str]]:
    import onnx

    model = onnx.load(str(path), load_external_data=True)
    onnx.checker.check_model(model)
    inferred = onnx.shape_inference.infer_shapes(model)
    if len(inferred.graph.input) != 1 or len(inferred.graph.output) != 1:
        raise ValueError("Hợp đồng VN-EdgeAlpr yêu cầu đúng một input và một output ONNX")
    input_node, output_node = inferred.graph.input[0], inferred.graph.output[0]
    input_shape = onnx_tensor_shape(input_node.type.tensor_type.shape.dim)
    output_shape = onnx_tensor_shape(output_node.type.tensor_type.shape.dim)
    return model, input_shape, output_shape


def _dimension_matches(value: int | str, expected: int, allow_symbolic: bool) -> bool:
    if isinstance(value, int):
        return value == expected
    return allow_symbolic and isinstance(value, str)


def _validate_graph_shapes(
    task: str,
    input_shape: list[int | str],
    output_shape: list[int | str],
    *,
    batch_size: int,
) -> None:
    contract = TASK_CONTRACTS[task]
    height, width = contract["input_hw"]
    dynamic_spatial = task == "m2"
    if task == "m1" and batch_size != 1:
        raise ValueError(f"{task}: hợp đồng yêu cầu batch tĩnh bằng 1")
    dynamic_batch = batch_size > 1 and task in {"m2", "m3"}
    if len(input_shape) != 4:
        raise ValueError(f"{task}: ONNX input phải là NCHW, nhận {input_shape}")
    if not _dimension_matches(input_shape[1], 3, allow_symbolic=False):
        raise ValueError(f"{task}: ONNX input channel phải là 3, nhận {input_shape[1]}")
    if not _dimension_matches(input_shape[2], height, allow_symbolic=dynamic_spatial):
        raise ValueError(f"{task}: ONNX input H={input_shape[2]} không khớp {height}")
    dynamic_width = dynamic_spatial or task == "m3"
    if not _dimension_matches(input_shape[3], width, allow_symbolic=dynamic_width):
        raise ValueError(f"{task}: ONNX input W={input_shape[3]} không khớp {width}")
    if dynamic_batch and not isinstance(input_shape[0], str):
        raise ValueError(f"{task}: dynamic batch yêu cầu trục input batch symbolic, nhận {input_shape[0]}")
    if not _dimension_matches(input_shape[0], batch_size, allow_symbolic=dynamic_batch):
        raise ValueError(f"{task}: ONNX batch input {input_shape[0]} không khớp batch={batch_size}")

    if task in {"m1", "m2"}:
        anchors = (height // 8) * (width // 8) + (height // 16) * (width // 16) + (height // 32) * (width // 32)
        expected = (batch_size, int(contract["channels"]), anchors)
        if len(output_shape) != 3:
            raise ValueError(f"{task}: ONNX output phải rank 3, nhận {output_shape}")
        if dynamic_batch and not isinstance(output_shape[0], str):
            raise ValueError(f"{task}: dynamic batch yêu cầu trục output batch symbolic, nhận {output_shape[0]}")
        allow_dynamic_anchors = task == "m2"
        for axis, (actual, wanted) in enumerate(zip(output_shape, expected)):
            allow_symbolic = (axis == 0 and dynamic_batch) or (axis == 1 and task == "m2") or (axis == 2 and allow_dynamic_anchors)
            if not _dimension_matches(actual, wanted, allow_symbolic):
                raise ValueError(f"{task}: ONNX output {output_shape} không khớp hợp đồng {expected}")
    elif task == "m3":
        valid_steps = (
            len(output_shape) == 3
            and (
                isinstance(output_shape[1], str)
                or (isinstance(output_shape[1], int) and output_shape[1] >= 21)
            )
        )
        if (
            not valid_steps
            or (dynamic_batch and not isinstance(output_shape[0], str))
            or not _dimension_matches(output_shape[0], batch_size, allow_symbolic=dynamic_batch)
            or not _dimension_matches(output_shape[2], 32, allow_symbolic=False)
        ):
            raise ValueError(f"m3: ONNX output {output_shape} phải là (batch, T>=21, 32)")


def _validate_runtime_output(task: str, output: Any, batch_size: int) -> None:
    import numpy as np

    value = np.asarray(output)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{task}: ONNX output chứa NaN/Inf")
    if task in {"m1", "m2"}:
        height, width = TASK_CONTRACTS[task]["input_hw"]
        channels = int(TASK_CONTRACTS[task]["channels"])
        anchors = (height // 8) * (width // 8) + (height // 16) * (width // 16) + (height // 32) * (width // 32)
        expected = (batch_size, channels, anchors)
        if value.shape != expected:
            raise ValueError(f"{task}: ONNX output thực tế {value.shape} lệch {expected}")
    elif task == "m3":
        if value.ndim != 3 or value.shape[0] != batch_size or value.shape[1] < 21 or value.shape[2] != 32:
            raise ValueError(f"m3: ONNX output thực tế {value.shape} phải là (B, T>=21, 32)")


def _write_contract(
    path: Path,
    task: str,
    *,
    framework_name: str,
    framework_version: str,
    base_weights: str,
    validation_batch: int = 1,
) -> None:
    import onnx

    contract = TASK_CONTRACTS[task]
    model, input_shape, output_shape = _read_graph(path)
    _validate_graph_shapes(task, input_shape, output_shape, batch_size=validation_batch)
    values = _metadata_values(task)
    values["onnx_sha256"] = onnx_graph_sha256(model)
    existing = {item.key: item.value for item in model.metadata_props}
    for key, value in values.items():
        existing[key] = value
        existing[f"edge_alpr.{key}"] = value
    del model.metadata_props[:]
    for key, value in sorted(existing.items()):
        item = model.metadata_props.add()
        item.key, item.value = key, value
    onnx.checker.check_model(model)
    onnx.save(model, str(path))

    # Validate the graph with the actual deployment provider API, including
    # symbolic axes emitted by Ultralytics for dynamic exports.
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_node = session.get_inputs()[0]
    output_node = session.get_outputs()[0]
    height, width = contract["input_hw"]
    batch_sizes = (1, validation_batch) if validation_batch > 1 else (1,)
    for batch_size in batch_sizes:
        dummy = np.zeros((batch_size, 3, height, width), dtype=np.float32)
        actual_output = session.run([output_node.name], {input_node.name: dummy})[0]
        _validate_runtime_output(task, actual_output, batch_size)

    input_node = model.graph.input[0]
    output_node = model.graph.output[0]
    preprocessing = _preprocess_contract(task)
    input_meta: dict[str, Any] = {
        "name": input_node.name,
        "shape": input_shape,
        "dtype": "float32",
        "resize": preprocessing["resize_mode"],
        "pad_value": preprocessing["pad_value"],
        "color_order": preprocessing["color_order"],
        "scale": preprocessing["scale"],
        "mean": [preprocessing["mean"]] * 3,
        "std": [preprocessing["std"]] * 3,
    }
    output_layout = {
        "m1": "yolo_cxcywh_cls",
        "m2": "yolo_cxcywh_cls",
        "m3": "ctc_probs_NTC",
    }[task]
    output_meta = {
        "name": output_node.name,
        "shape": output_shape,
        "layout": output_layout,
        "score_activation": "softmax" if task == "m3" else "sigmoid",
    }
    payload: dict[str, Any] = {
        "schema_version": 4,
        "module": contract["module"],
        "arch": contract["arch"],
        "version": "5.1",
        "framework": {"name": framework_name, "version": framework_version or "unknown"},
        "base_weights": base_weights,
        "input_hw": list(contract["input_hw"]),
        "preprocess": _preprocess_contract(task),
        "postprocess": _postprocess_contract(task),
        "input": input_meta,
        "output": output_meta,
        "output_layout": output_layout,
        "train_meta": {},
        "onnx_sha256": sha256_file(path),
        "embedded_graph_sha256": values["onnx_sha256"],
    }
    if "classes" in contract:
        payload["class_names"] = list(contract["classes"])
    else:
        payload["charset"] = contract["charset"]
    sidecar = path.with_suffix(".meta.json")
    sidecar.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _names_from_model(names_value: Any) -> list[str]:
    if isinstance(names_value, dict):
        return [str(names_value[index]) for index in range(len(names_value))]
    return [str(name) for name in names_value]


def _export_yolo(args: argparse.Namespace, task: str) -> None:
    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("YOLO export cần `pip install -e '.[train]'`") from exc

    contract = TASK_CONTRACTS[task]
    mode = str(contract["task"])
    model = YOLO(str(args.checkpoint), task=mode)
    names = _names_from_model(model.names)
    if names != list(contract["classes"]):
        raise ValueError(f"Lớp checkpoint {names} lệch hợp đồng {list(contract['classes'])}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dynamic = _wants_dynamic(args, task)
    batch_size = 2 if dynamic else 1
    exported = model.export(
        format="onnx",
        imgsz=list(contract["input_hw"]) if task == "m1" else int(contract["input_hw"][0]),
        batch=batch_size,
        dynamic=dynamic,
        opset=int(args.opset),
        simplify=False,
        half=False,
    )
    exported_path = Path(str(exported)).expanduser().resolve()
    if not exported_path.is_file():
        raise FileNotFoundError(f"Ultralytics không tạo ONNX: {exported_path}")
    output = _resolve_repo_path(args.output)
    if exported_path != output:
        shutil.move(str(exported_path), str(output))
    _write_contract(
        output,
        task,
        framework_name="Ultralytics",
        framework_version=str(ultralytics.__version__),
        base_weights=args.checkpoint.name,
        validation_batch=batch_size,
    )


def _export_ocr_checkpoint(args: argparse.Namespace) -> None:
    if args.checkpoint.suffix.lower() == ".onnx":
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        source = args.checkpoint.expanduser().resolve()
        if source != output:
            shutil.copy2(source, output)
        _write_contract(
            output,
            "m3",
            framework_name="PaddleOCR",
            framework_version="unknown",
            base_weights=args.checkpoint.name,
            validation_batch=2 if _wants_dynamic(args, "m3") else 1,
        )
        return
    if int(args.opset) != 17:
        raise ValueError("PaddleOCR exporter hiện dùng opset 17")
    try:
        from scripts.export import export_ppocr
    except ImportError:
        import export_ppocr
    delegated = argparse.Namespace(
        paddleocr_dir=args.paddleocr_dir,
        config=args.m3_config,
        run_dir=None,
        checkpoint="auto",
        checkpoint_path=args.checkpoint,
        infer_dir=None,
        out=args.output,
        val_list=args.val_list,
        images_dir=args.images_dir,
        parity_samples=args.parity_samples,
        max_batch_k=2 if _wants_dynamic(args, "m3") else 1,
        force=args.force,
    )
    export_ppocr.export(delegated)
    return


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.output = _resolve_repo_path(
            DEFAULT_OUTPUTS[args.task] if args.output is None else args.output
        )
        if args.opset < 13:
            raise ValueError("opset phải >= 13")
        if args.dynamic and args.static_batch:
            raise ValueError("Không thể truyền đồng thời --dynamic và --static-batch")
        if args.static_batch and args.task == "m3":
            raise ValueError("PP-OCR export contract uses a dynamic batch; --static-batch applies to M2 only")
        if not args.checkpoint.exists() and not (
            args.task == "m3" and args.checkpoint.with_suffix(".pdparams").is_file()
        ):
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {args.checkpoint}")
        if args.output.exists() or args.output.with_suffix(".meta.json").exists():
            if not args.force:
                raise FileExistsError(f"Đầu ra đã tồn tại; truyền --force: {args.output}")
        if args.task == "m3":
            _export_ocr_checkpoint(args)
        elif args.task == "m2" and args.checkpoint.suffix.lower() == ".onnx":
            output = args.output
            output.parent.mkdir(parents=True, exist_ok=True)
            if args.checkpoint.expanduser().resolve() != output:
                shutil.copy2(args.checkpoint.expanduser().resolve(), output)
            _, in_s, _ = _read_graph(output)
            _write_contract(
                output, "m2",
                framework_name="Ultralytics",
                framework_version="unknown",
                base_weights=args.checkpoint.name,
                validation_batch=2 if isinstance(in_s[0], str) else 1,
            )
        else:
            _export_yolo(args, args.task)
        print(f"Đã xuất {TASK_CONTRACTS[args.task]['module']}: {args.output}")
        return 0
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"export_onnx: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
