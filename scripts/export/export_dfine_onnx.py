"""Export a fine-tuned D-FINE M1 checkpoint to ONNX and verify its runtime contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    from scripts.train.dfine_utils import DFINE_INPUT_HW, load_dfine_checkpoint, read_yolo_split
except ImportError:  # Direct execution with scripts/ as sys.path[0].
    from dfine_utils import DFINE_INPUT_HW, load_dfine_checkpoint, read_yolo_split

from edge_alpr.types import VEHICLE_CLASSES

try:
    from scripts.export._export_common import onnx_graph_sha256
except ImportError:
    from _export_common import onnx_graph_sha256


class DFineOnnxExportWrapper(torch.nn.Module):
    """Expose D-FINE's raw class logits and normalized cxcywh boxes as two outputs."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(pixel_values=images)
        # Some Transformers revisions expose an auxiliary no-object channel;
        # the runtime M1 contract always exposes the four vehicle classes.
        return output.logits[..., : len(VEHICLE_CLASSES)], output.pred_boxes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"Checkpoint rỗng: {directory}")
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _add_embedded_metadata(graph: Any) -> str:
    import onnx

    preprocess = {
        "resize_mode": "letterbox", "pad_value": 114, "color_order": "RGB",
        "mean": 0.0, "std": 1.0, "scale": 1.0 / 255.0,
    }
    postprocess = {"use_nms": False, "blank_idx": 0, "min_timesteps": 1}
    graph_sha256 = onnx_graph_sha256(graph)
    values = {
        "module": "m1_vehicle",
        "arch": "dfine",
        "input_hw": json.dumps(list(DFINE_INPUT_HW)),
        "class_names": json.dumps(list(VEHICLE_CLASSES), ensure_ascii=False),
        "output_layout": "dfine_logits_boxes",
        "preprocess": json.dumps(preprocess, separators=(",", ":")),
        "postprocess": json.dumps(postprocess, separators=(",", ":")),
        "onnx_sha256": graph_sha256,
        "version": "5.1",
    }
    existing = {item.key: item.value for item in graph.metadata_props}
    for key, value in values.items():
        existing[key] = value
        existing[f"edge_alpr.{key}"] = value
    del graph.metadata_props[:]
    for key, value in sorted(existing.items()):
        entry = graph.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(graph)
    return graph_sha256


def _shape(dimensions: Any) -> list[int | str]:
    result: list[int | str] = []
    for index, dimension in enumerate(dimensions):
        if int(getattr(dimension, "dim_value", 0)) > 0:
            result.append(int(dimension.dim_value))
        else:
            result.append(str(dimension.dim_param or f"dynamic_{index}"))
    return result


def _validate_graph(graph: Any) -> tuple[list[int | str], list[list[int | str]]]:
    import onnx

    inferred = onnx.shape_inference.infer_shapes(graph)
    if len(inferred.graph.input) != 1 or len(inferred.graph.output) != 2:
        raise ValueError("D-FINE ONNX cần đúng một input và hai output")
    input_shape = _shape(inferred.graph.input[0].type.tensor_type.shape.dim)
    output_shapes = [_shape(node.type.tensor_type.shape.dim) for node in inferred.graph.output]
    if input_shape != [1, 3, *DFINE_INPUT_HW]:
        raise ValueError(f"D-FINE input phải là [1,3,640,640], nhận {input_shape}")
    named = {node.name: shape for node, shape in zip(inferred.graph.output, output_shapes)}
    if named.get("logits") != [1, 300, len(VEHICLE_CLASSES)]:
        raise ValueError(f"logits phải là [1,300,4], nhận {named.get('logits')}")
    if named.get("boxes") != [1, 300, 4]:
        raise ValueError(f"boxes phải là [1,300,4], nhận {named.get('boxes')}")
    return input_shape, output_shapes


def _compare(torch_outputs: Sequence[torch.Tensor], ort_outputs: Sequence[np.ndarray], tolerance: float) -> dict[str, float]:
    report: dict[str, float] = {}
    for name, expected_tensor, actual in zip(("logits", "boxes"), torch_outputs, ort_outputs):
        expected = expected_tensor.detach().float().cpu().numpy()
        actual = np.asarray(actual, dtype=np.float32)
        if expected.shape != actual.shape or not np.isfinite(actual).all():
            raise ValueError(f"D-FINE {name}: shape/nonfinite mismatch {expected.shape} vs {actual.shape}")
        difference = float(np.max(np.abs(expected - actual)))
        if difference >= tolerance:
            raise ValueError(f"PyTorch/ONNX {name} parity max_abs_diff={difference:.8g} >= {tolerance}")
        report[name] = difference
    return report


def _verify_runtime(path: Path, meta_path: Path, frames: Sequence[np.ndarray]) -> int:
    from edge_alpr.backend import OnnxBackend
    from edge_alpr.detect.vehicle import VehicleDetector

    backend = OnnxBackend(
        path, meta_path=meta_path, expected_module="m1",
        expected_classes=VEHICLE_CLASSES, provider="cpu",
    )
    detector = VehicleDetector(
        {"m1": {"arch": "dfine", "input_hw": list(DFINE_INPUT_HW), "score_floor": 0.25, "max_det": 60},
         "camera": {"ignore_polygons": []}, "runtime": {"provider": "cpu"}},
        backend=backend,
    )
    for frame in frames:
        detector.detect(frame)
    return len(frames)


def export_model(args: argparse.Namespace) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    if args.opset < 17:
        raise ValueError("D-FINE ONNX yêu cầu --opset >= 17")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda nhưng CUDA không khả dụng")
    checkpoint = args.weights.expanduser().resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"--weights cần thư mục checkpoint best/: {checkpoint}")
    output_path = args.output.expanduser()
    output_path = output_path.resolve() if output_path.is_absolute() else (ROOT / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_dfine_checkpoint(checkpoint).to(device).eval()
    wrapper = DFineOnnxExportWrapper(model).to(device).eval()
    dummy = torch.zeros((1, 3, *DFINE_INPUT_HW), dtype=torch.float32, device=device)
    torch.onnx.export(
        wrapper, dummy, str(output_path), export_params=True, opset_version=args.opset,
        do_constant_folding=True, input_names=["images"], output_names=["logits", "boxes"],
        dynamo=False,
    )
    graph = onnx.load(str(output_path), load_external_data=True)
    embedded_graph_sha256 = _add_embedded_metadata(graph)
    onnx.save(graph, str(output_path))
    graph = onnx.load(str(output_path), load_external_data=True)
    input_shape, output_shapes = _validate_graph(graph)

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    if [item.name for item in session.get_outputs()] != ["logits", "boxes"]:
        raise ValueError("ONNX Runtime output names phải theo thứ tự logits, boxes")
    rng = np.random.default_rng(5104)
    dummy_np = rng.random((1, 3, *DFINE_INPUT_HW), dtype=np.float32)
    with torch.no_grad():
        expected = wrapper(torch.from_numpy(dummy_np).to(device))
    parity = _compare(expected, session.run(None, {"images": dummy_np}), 1e-3)

    frames: list[np.ndarray] = []
    val_parity: dict[str, Any] | None = None
    if args.val_data is not None:
        records = read_yolo_split(args.val_data, "val")
        max_diff = {"logits": 0.0, "boxes": 0.0}
        for record in records[: min(5, len(records))]:
            frame = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Không đọc được ảnh val: {record.image_path}")
            frames.append(frame)
            from edge_alpr.backend import letterbox_image

            tensor, _ = letterbox_image(frame, DFINE_INPUT_HW, 114)
            batch_tensor = tensor[None, ...]
            with torch.no_grad():
                actual_torch = wrapper(torch.from_numpy(batch_tensor).to(device))
            actual_onnx = session.run(None, {"images": batch_tensor})
            sample_parity = _compare(actual_torch, actual_onnx, 1e-3)
            for key, value in sample_parity.items():
                max_diff[key] = max(max_diff[key], value)
        val_parity = {"samples": len(frames), "max_abs_diff": max_diff}
    if not frames:
        frames = [np.zeros((480, 640, 3), dtype=np.uint8)]
    checkpoint_meta_path = checkpoint / "dfine_meta.json"
    checkpoint_meta = json.loads(checkpoint_meta_path.read_text(encoding="utf-8")) if checkpoint_meta_path.is_file() else {}
    meta: dict[str, Any] = {
        "schema_version": 5,
        "module": "m1_vehicle",
        "arch": "dfine",
        "version": "5.1",
        "framework": {"name": "PyTorch", "version": torch.__version__},
        "source_checkpoint": {"path": str(checkpoint), "sha256": _checkpoint_sha256(checkpoint), "metadata": checkpoint_meta},
        "input_hw": list(DFINE_INPUT_HW),
        "class_names": list(VEHICLE_CLASSES),
        "output_layout": "dfine_logits_boxes",
        "input": {"name": "images", "shape": [1, 3, *DFINE_INPUT_HW], "dtype": "float32"},
        "outputs": [
            {"name": "logits", "role": "logits", "shape": [1, 300, 4], "dtype": "float32"},
            {"name": "boxes", "role": "boxes", "shape": [1, 300, 4], "dtype": "float32"},
        ],
        "preprocess": {
            "resize_mode": "letterbox", "pad_value": 114, "color_order": "RGB",
            "mean": 0.0, "std": 1.0, "scale": 1.0 / 255.0,
        },
        "postprocess": {"use_nms": False, "blank_idx": 0, "min_timesteps": 1},
        "onnx_sha256": _sha256(output_path),
        "embedded_graph_sha256": embedded_graph_sha256,
        "export": {"opset": args.opset, "input_shape": input_shape, "output_shapes": output_shapes,
                   "parity_max_abs_diff": parity, "val_data_parity": val_parity,
                   "runtime_vehicle_detector_samples": 0},
    }
    sidecar = output_path.with_suffix(".meta.json")
    sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    runtime_samples = _verify_runtime(output_path, sidecar, frames[:5])
    meta["export"]["runtime_vehicle_detector_samples"] = runtime_samples
    sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"onnx": str(output_path), "metadata": str(sidecar), "onnx_sha256": meta["onnx_sha256"],
            "parity_max_abs_diff": parity, "val_data_parity": val_parity, "runtime_samples": runtime_samples}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Thư mục best/ được train_dfine.py tạo")
    parser.add_argument("--output", type=Path, default=Path("weights/vehicle_dfine_n.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--val-data", type=Path, help="Tùy chọn: data.yaml để parity trên ảnh val thật")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        print(json.dumps(export_model(args), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"export_dfine_onnx: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
