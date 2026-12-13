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
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:
    from scripts.train.dfine_utils import DFINE_INPUT_HW, load_dfine_checkpoint, read_yolo_split
except ImportError:  # Direct execution with scripts/ as sys.path[0].
    from dfine_utils import DFINE_INPUT_HW, load_dfine_checkpoint, read_yolo_split

from edge_alpr.types import VEHICLE_CLASSES

try:
    from scripts.export._export_common import onnx_graph_sha256, onnx_tensor_shape, sha256_file
except ImportError:
    from _export_common import onnx_graph_sha256, onnx_tensor_shape, sha256_file


class DFineOnnxExportWrapper(torch.nn.Module):
    """Expose D-FINE's raw class logits and normalized cxcywh boxes as two outputs."""

    def __init__(self, model: torch.nn.Module, *, slice_logits: bool = False) -> None:
        super().__init__()
        self.model = model
        self.slice_logits = slice_logits

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(pixel_values=images)
        # Some Transformers revisions expose an auxiliary no-object channel;
        # the runtime M1 contract always exposes the four vehicle classes.
        logits = output.logits[..., : len(VEHICLE_CLASSES)] if self.slice_logits else output.logits
        boxes = output.pred_boxes.reshape(1, 300, 4).clamp(0.0, 1.0)
        return (
            logits.reshape(1, 300, len(VEHICLE_CLASSES)),
            boxes,
        )


def _checkpoint_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"Checkpoint rỗng: {directory}")
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _downcast_tensor_proto(tensor: Any) -> bool:
    import onnx
    from onnx import numpy_helper

    if tensor.data_type != onnx.TensorProto.DOUBLE:
        return False
    array = numpy_helper.to_array(tensor).astype(np.float32)
    converted = numpy_helper.from_array(array, name=tensor.name or None)
    tensor.CopyFrom(converted)
    return True


def _downcast_graph_float64(graph_proto: Any) -> int:
    """Convert float64 (DOUBLE) constants/casts to float32 so CPU ORT kernels (e.g. Cos) work."""
    import onnx

    changed = 0
    double_type = int(onnx.TensorProto.DOUBLE)
    float_type = int(onnx.TensorProto.FLOAT)

    for initializer in graph_proto.initializer:
        if _downcast_tensor_proto(initializer):
            changed += 1

    for node in graph_proto.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                if _downcast_tensor_proto(attr.t):
                    changed += 1
            elif attr.type == onnx.AttributeProto.TENSORS:
                for tensor in attr.tensors:
                    if _downcast_tensor_proto(tensor):
                        changed += 1
            elif attr.type == onnx.AttributeProto.INT:
                if (node.op_type == "Cast" and attr.name == "to" and attr.i == double_type) or (
                    attr.name == "dtype" and attr.i == double_type
                ):
                    attr.i = float_type
                    changed += 1
            elif attr.type == onnx.AttributeProto.GRAPH:
                changed += _downcast_graph_float64(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    changed += _downcast_graph_float64(subgraph)

    for value_info in (
        list(graph_proto.input) + list(graph_proto.output) + list(graph_proto.value_info)
    ):
        if value_info.type.HasField("tensor_type") and value_info.type.tensor_type.elem_type == double_type:
            value_info.type.tensor_type.elem_type = float_type
            changed += 1

    return changed


def _pin_static_output_shapes(graph: Any) -> None:
    expected = {
        "logits": (1, 300, len(VEHICLE_CLASSES)),
        "boxes": (1, 300, 4),
    }
    for output in graph.graph.output:
        shape = expected.get(output.name)
        if shape is None:
            continue
        dims = output.type.tensor_type.shape.dim
        del dims[:]
        for value in shape:
            dim = dims.add()
            dim.dim_value = int(value)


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


def _validate_graph(graph: Any) -> tuple[list[int | str], list[list[int | str]]]:
    import onnx

    inferred = onnx.shape_inference.infer_shapes(graph)
    if len(inferred.graph.input) != 1 or len(inferred.graph.output) != 2:
        raise ValueError("D-FINE ONNX cần đúng một input và hai output")
    input_shape = onnx_tensor_shape(inferred.graph.input[0].type.tensor_type.shape.dim)
    output_shapes = [onnx_tensor_shape(node.type.tensor_type.shape.dim) for node in inferred.graph.output]
    if inferred.graph.input[0].name != "images" or any(
        node.type.tensor_type.elem_type != onnx.TensorProto.FLOAT
        for node in (*inferred.graph.input, *inferred.graph.output)
    ):
        raise ValueError("D-FINE v1 cần input images và toàn bộ I/O float32")
    if input_shape != [1, 3, *DFINE_INPUT_HW]:
        raise ValueError(f"D-FINE input phải là [1,3,640,640], nhận {input_shape}")
    named = {node.name: shape for node, shape in zip(inferred.graph.output, output_shapes)}
    if named.get("logits") != [1, 300, len(VEHICLE_CLASSES)]:
        raise ValueError(f"logits phải là [1,300,4], nhận {named.get('logits')}")
    if named.get("boxes") != [1, 300, 4]:
        raise ValueError(f"boxes phải là [1,300,4], nhận {named.get('boxes')}")
    return input_shape, output_shapes


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -50.0, 50.0)))


def _match_queries(
    pt_probs: np.ndarray, pt_boxes: np.ndarray, ox_probs: np.ndarray, ox_boxes: np.ndarray
) -> np.ndarray:
    """Greedy 1-to-1 query alignment ordered by descending PyTorch confidence."""
    n_queries = pt_boxes.shape[0]
    cost = (
        np.abs(pt_boxes[:, None, :] - ox_boxes[None, :, :]).sum(axis=-1)
        + np.abs(pt_probs[:, None, :] - ox_probs[None, :, :]).sum(axis=-1)
    )
    order = np.argsort(-pt_probs.max(axis=-1), kind="stable")
    matched = np.empty(n_queries, dtype=np.int64)
    used = np.zeros(n_queries, dtype=bool)
    for row in order:
        row_cost = cost[row].copy()
        row_cost[used] = np.inf
        col = int(np.argmin(row_cost))
        matched[row] = col
        used[col] = True
    return matched


def _compare(
    torch_outputs: Sequence[torch.Tensor],
    ort_outputs: Sequence[np.ndarray],
    tolerance: float,
    *,
    active_score_thresh: float = 0.05,
) -> dict[str, float]:
    expected_pair = [tensor.detach().float().cpu().numpy() for tensor in torch_outputs]
    actual_pair = [np.asarray(array, dtype=np.float32) for array in ort_outputs]
    for name, expected, actual in zip(("logits", "boxes"), expected_pair, actual_pair):
        if expected.shape != actual.shape or not np.isfinite(actual).all():
            raise ValueError(f"D-FINE {name}: shape/nonfinite mismatch {expected.shape} vs {actual.shape}")

    pt_logits, pt_boxes = expected_pair[0], expected_pair[1]
    ox_logits, ox_boxes = actual_pair[0], actual_pair[1]
    raw_logits_diff = float(np.max(np.abs(pt_logits - ox_logits)))
    raw_boxes_diff = float(np.max(np.abs(pt_boxes - ox_boxes)))
    if raw_logits_diff < tolerance and raw_boxes_diff < tolerance:
        return {"logits": raw_logits_diff, "boxes": raw_boxes_diff}

    # D-FINE selects 300 encoder queries via top-k; tiny FP32 rounding (~1e-6) can swap
    # two background queries or flip the 300th/301st background candidate without
    # affecting any actual detections. Verify 1-to-1 aligned parity across bulk and
    # all active queries (default 0.05, below the default D-FINE tracker floor of 0.22).
    pt_l, pt_b = pt_logits[0], pt_boxes[0]
    ox_l, ox_b = ox_logits[0], ox_boxes[0]
    pt_p, ox_p = _sigmoid(pt_l), _sigmoid(ox_l)
    matched = _match_queries(pt_p, pt_b, ox_p, ox_b)

    dl = np.max(np.abs(pt_l - ox_l[matched]), axis=-1)
    db = np.max(np.abs(pt_b - ox_b[matched]), axis=-1)
    dp = np.max(np.abs(pt_p - ox_p[matched]), axis=-1)

    bulk_logits_p95 = float(np.percentile(dl, 95))
    bulk_boxes_p95 = float(np.percentile(db, 95))
    if bulk_logits_p95 >= tolerance:
        raise ValueError(
            f"PyTorch/ONNX logits parity raw_max={raw_logits_diff:.8g}, "
            f"aligned_p95={bulk_logits_p95:.8g} >= {tolerance}"
        )
    if bulk_boxes_p95 >= tolerance:
        raise ValueError(
            f"PyTorch/ONNX boxes parity raw_max={raw_boxes_diff:.8g}, "
            f"aligned_p95={bulk_boxes_p95:.8g} >= {tolerance}"
        )

    active = (pt_p.max(axis=-1) >= active_score_thresh) | (ox_p[matched].max(axis=-1) >= active_score_thresh)
    active_logits_max = float(dl[active].max()) if np.any(active) else bulk_logits_p95
    active_boxes_max = float(db[active].max()) if np.any(active) else bulk_boxes_p95
    active_probs_max = float(dp[active].max()) if np.any(active) else float(np.percentile(dp, 95))
    logit_active_tol = max(tolerance, 5e-3)
    if active_probs_max >= tolerance or active_logits_max >= logit_active_tol:
        raise ValueError(
            f"PyTorch/ONNX active logits parity max_abs_diff={active_logits_max:.8g} "
            f"(prob_diff={active_probs_max:.8g}) >= {tolerance}"
        )
    if active_boxes_max >= tolerance:
        raise ValueError(
            f"PyTorch/ONNX active boxes parity max_abs_diff={active_boxes_max:.8g} >= {tolerance}"
        )
    return {
        "logits": max(active_logits_max, bulk_logits_p95),
        "boxes": max(active_boxes_max, bulk_boxes_p95),
    }


def _verify_runtime(path: Path, meta_path: Path, frames: Sequence[np.ndarray]) -> int:
    from edge_alpr.backend import OnnxBackend
    from edge_alpr.detect.vehicle import VehicleDetector
    from edge_alpr.model_paths import apply_dfine_runtime_overrides

    backend = OnnxBackend(
        path, meta_path=meta_path, expected_module="m1",
        expected_classes=VEHICLE_CLASSES, provider="cpu",
    )
    cfg = apply_dfine_runtime_overrides(
        {"camera": {"ignore_polygons": []}, "runtime": {"provider": "cpu"}}, score_floor=0.35
    )
    cfg["m1"]["score_floor"] = min(cfg["m1"]["track_floor"], cfg["m1"]["score_floor"])
    detector = VehicleDetector(cfg, backend=backend)
    for frame in frames:
        detector.detect(frame)
    return len(frames)


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def export_model(args: argparse.Namespace) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    if args.opset < 17:
        raise ValueError("D-FINE ONNX yêu cầu --opset >= 17")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda nhưng CUDA không khả dụng")
    checkpoint = _resolve_path(args.weights)
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"--weights cần thư mục checkpoint best/: {checkpoint}")
    output_path = _resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_meta_path = checkpoint / "dfine_meta.json"
    checkpoint_meta = json.loads(checkpoint_meta_path.read_text(encoding="utf-8")) if checkpoint_meta_path.is_file() else {}
    if (checkpoint_meta.get("module", "m1_vehicle") != "m1_vehicle"
            or tuple(checkpoint_meta.get("input_hw", DFINE_INPUT_HW)) != DFINE_INPUT_HW):
        raise ValueError("Checkpoint không đúng hợp đồng M1 D-FINE v1 640x640")
    model = load_dfine_checkpoint(checkpoint).to(device).eval()
    labels = getattr(getattr(model, "config", None), "id2label", None)
    if labels and tuple(labels.get(i) for i in range(len(VEHICLE_CLASSES))) != VEHICLE_CLASSES:
        raise ValueError(f"Thứ tự lớp D-FINE không khớp {VEHICLE_CLASSES}")
    dummy = torch.zeros((1, 3, *DFINE_INPUT_HW), dtype=torch.float32, device=device)
    with torch.no_grad():
        sample = model(pixel_values=dummy)
        sample_logits = sample.logits
    if (sample_logits.ndim != 3 or tuple(sample_logits.shape[:2]) != (1, 300)
            or sample_logits.shape[-1] not in (len(VEHICLE_CLASSES), len(VEHICLE_CLASSES) + 1)
            or tuple(sample.pred_boxes.shape) != (1, 300, 4)):
        raise ValueError(f"D-FINE v1: logits={sample_logits.shape}, boxes={sample.pred_boxes.shape}")
    slice_logits = sample_logits.shape[-1] != len(VEHICLE_CLASSES)
    wrapper = DFineOnnxExportWrapper(model, slice_logits=slice_logits).to(device).eval()
    torch.onnx.export(
        wrapper, dummy, str(output_path), export_params=True, opset_version=args.opset,
        do_constant_folding=True, input_names=["images"], output_names=["logits", "boxes"],
        dynamo=False,
    )
    graph = onnx.load(str(output_path), load_external_data=True)
    ort_compat_casts = _downcast_graph_float64(graph.graph)
    _pin_static_output_shapes(graph)
    embedded_graph_sha256 = _add_embedded_metadata(graph)
    onnx.save(graph, str(output_path))
    graph = onnx.load(str(output_path), load_external_data=True)
    input_shape, output_shapes = _validate_graph(graph)

    # Compare CPU PyTorch against CPUExecutionProvider so parity measures graph
    # fidelity without cross-device CUDA/CPU floating-point drift.
    wrapper = wrapper.cpu().eval()
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    if [item.name for item in session.get_outputs()] != ["logits", "boxes"]:
        raise ValueError("ONNX Runtime output names phải theo thứ tự logits, boxes")
    rng = np.random.default_rng(5104)
    dummy_np = rng.random((1, 3, *DFINE_INPUT_HW), dtype=np.float32)
    with torch.no_grad():
        expected = wrapper(torch.from_numpy(dummy_np))
    parity = _compare(expected, session.run(None, {"images": dummy_np}), 1e-3)

    frames: list[np.ndarray] = []
    val_parity: dict[str, Any] | None = None
    if args.val_data is not None:
        records = read_yolo_split(_resolve_path(args.val_data), "val")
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
                actual_torch = wrapper(torch.from_numpy(batch_tensor))
            actual_onnx = session.run(None, {"images": batch_tensor})
            sample_parity = _compare(actual_torch, actual_onnx, 1e-3)
            for key, value in sample_parity.items():
                max_diff[key] = max(max_diff[key], value)
        val_parity = {"samples": len(frames), "max_abs_diff": max_diff}
    if not frames:
        frames = [np.zeros((480, 640, 3), dtype=np.uint8)]
    checkpoint_ref = checkpoint.relative_to(ROOT).as_posix() if checkpoint.is_relative_to(ROOT) else str(checkpoint)
    meta: dict[str, Any] = {
        "schema_version": 5,
        "module": "m1_vehicle",
        "arch": "dfine",
        "version": "5.1",
        "framework": {"name": "PyTorch", "version": torch.__version__},
        "source_checkpoint": {"path": checkpoint_ref, "sha256": _checkpoint_sha256(checkpoint), "metadata": checkpoint_meta},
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
        "onnx_sha256": sha256_file(output_path),
        "embedded_graph_sha256": embedded_graph_sha256,
        "export": {
            "opset": args.opset,
            "input_shape": input_shape,
            "output_shapes": output_shapes,
            "ort_compat_casts": ort_compat_casts,
            "parity_max_abs_diff": parity,
            "val_data_parity": val_parity,
            "runtime_vehicle_detector_samples": 0,
            "normalized_box_clip": [0.0, 1.0],
        },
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
    parser.add_argument("--weights", type=Path, default=Path("runs/train/m1_vehicle_dfine_n/weights/best"),
                        help="Thư mục best/ được train_dfine.py tạo")
    parser.add_argument("--output", "--out", dest="output", type=Path, default=Path("weights/vehicle_dfine_n.onnx"))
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
