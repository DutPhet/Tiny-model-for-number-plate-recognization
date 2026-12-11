"""Export LPRNet to ONNX and verify the v5.1 M3 deployment contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_alpr.types import PLATE_CHARSET

try:
    from scripts.export._export_common import onnx_graph_sha256
except ImportError:
    from _export_common import onnx_graph_sha256

try:
    from scripts.train.lprnet_arch import LPRNet, LPRNetOnnxExportWrapper, load_pretrained_lprnet
    from scripts.train.train_lprnet import PlateDataset, load_manifest
except ImportError:  # Direct execution with scripts/ as sys.path[0].
    from lprnet_arch import LPRNet, LPRNetOnnxExportWrapper, load_pretrained_lprnet
    from train_lprnet import PlateDataset, load_manifest


VN_PLATE_CHARSET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
INPUT_HW = (24, 94)
OUTPUT_TIMESTEPS = 18
BLANK_IDX = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _shape(dimensions: Any) -> list[int | str]:
    values: list[int | str] = []
    for index, dimension in enumerate(dimensions):
        if int(getattr(dimension, "dim_value", 0)) > 0:
            values.append(int(dimension.dim_value))
        else:
            values.append(str(dimension.dim_param or f"dynamic_{index}"))
    return values


def _add_embedded_metadata(model: Any) -> str:
    import onnx

    preprocess = {
        "resize_mode": "stretch", "pad_value": 114, "color_order": "BGR",
        "mean": 0.5, "std": 0.5, "scale": 1.0 / 255.0,
    }
    postprocess = {"use_nms": False, "blank_idx": BLANK_IDX, "min_timesteps": OUTPUT_TIMESTEPS}
    graph_sha256 = onnx_graph_sha256(model)
    values = {
        "module": "m3_ocr",
        "arch": "lprnet",
        "input_hw": json.dumps(list(INPUT_HW)),
        "charset": PLATE_CHARSET,
        "output_layout": "ctc_probs_NTC",
        "blank_idx": str(BLANK_IDX),
        "preprocess": json.dumps(preprocess, separators=(",", ":")),
        "postprocess": json.dumps(postprocess, separators=(",", ":")),
        "onnx_sha256": graph_sha256,
        "version": "5.1",
    }
    existing = {entry.key: entry.value for entry in model.metadata_props}
    for key, value in values.items():
        existing[key] = value
        existing[f"edge_alpr.{key}"] = value
    del model.metadata_props[:]
    for key, value in sorted(existing.items()):
        item = model.metadata_props.add()
        item.key = key
        item.value = value
    onnx.checker.check_model(model)
    return graph_sha256


def _validate_graph(model: Any) -> tuple[list[int | str], list[int | str]]:
    import onnx

    inferred = onnx.shape_inference.infer_shapes(model)
    if len(inferred.graph.input) != 1 or len(inferred.graph.output) != 1:
        raise ValueError("LPRNet ONNX cần đúng một input và một output")
    input_node, output_node = inferred.graph.input[0], inferred.graph.output[0]
    input_shape = _shape(input_node.type.tensor_type.shape.dim)
    output_shape = _shape(output_node.type.tensor_type.shape.dim)
    if len(input_shape) != 4 or input_shape[1:] != [3, *INPUT_HW]:
        raise ValueError(f"LPRNet ONNX input phải là (batch, 3, 24, 94), nhận {input_shape}")
    if not isinstance(input_shape[0], str):
        raise ValueError(f"LPRNet ONNX batch input phải động, nhận {input_shape}")
    if len(output_shape) != 3 or output_shape[1:] != [OUTPUT_TIMESTEPS, len(PLATE_CHARSET) + 1]:
        raise ValueError(f"LPRNet ONNX output phải là (batch, 18, 32), nhận {output_shape}")
    if not isinstance(output_shape[0], str):
        raise ValueError(f"LPRNet ONNX batch output phải động, nhận {output_shape}")
    return input_shape, output_shape


def _max_abs_difference(expected: np.ndarray, actual: np.ndarray) -> float:
    if expected.shape != actual.shape:
        raise ValueError(f"PyTorch shape {expected.shape} khác ONNX shape {actual.shape}")
    if not np.all(np.isfinite(actual)):
        raise ValueError("ONNX output chứa NaN/Inf")
    return float(np.max(np.abs(expected - actual))) if expected.size else 0.0


def _require_complete_checkpoint(model: LPRNet, loaded_keys: Sequence[str], skipped_keys: Sequence[str]) -> None:
    expected_keys = len(model.state_dict())
    if skipped_keys or len(loaded_keys) != expected_keys:
        raise ValueError(
            "Checkpoint fine-tune LPRNet chưa đầy đủ: "
            f"loaded={len(loaded_keys)}/{expected_keys}, skipped={len(skipped_keys)}"
        )


def _run_parity(wrapper: torch.nn.Module, session: Any, device: torch.device) -> dict[str, float]:
    errors: dict[str, float] = {}
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    rng = np.random.default_rng(5101)
    for batch_size in (1, 4):
        inputs = rng.normal(0.0, 0.5, size=(batch_size, 3, *INPUT_HW)).astype(np.float32)
        with torch.no_grad():
            torch_probs = wrapper(torch.from_numpy(inputs).to(device)).cpu().numpy()
        onnx_probs = session.run([output_name], {input_name: inputs})[0]
        diff = _max_abs_difference(torch_probs, onnx_probs)
        if diff >= 1e-4:
            raise ValueError(f"Parity PyTorch/ONNX batch={batch_size}: max_abs_diff={diff:.8g} >= 1e-4")
        errors[str(batch_size)] = diff
    return errors


def _run_list_parity(
    wrapper: torch.nn.Module,
    session: Any,
    device: torch.device,
    val_list: Path,
    images_dir: Path | None,
) -> dict[str, Any]:
    from torch.utils.data import DataLoader

    try:
        from scripts.train.train_lprnet import _collate_batch
    except ImportError:
        from train_lprnet import _collate_batch
    samples = load_manifest(val_list, images_dir)
    dataset = PlateDataset(samples, augment=False)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=_collate_batch)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    max_diff = 0.0
    seen = 0
    decoded_match = 0
    decoded_total = 0
    for images, _targets, _lengths, _texts, _layouts in loader:
        inputs = images.numpy().astype(np.float32, copy=False)
        with torch.no_grad():
            torch_probs = wrapper(torch.from_numpy(inputs).to(device)).cpu().numpy()
        onnx_probs = session.run([output_name], {input_name: inputs})[0]
        max_diff = max(max_diff, _max_abs_difference(torch_probs, onnx_probs))
        from edge_alpr.plate.ocr import ctc_greedy_decode
        torch_text = [item.raw_text for item in ctc_greedy_decode(torch_probs, charset=PLATE_CHARSET, blank_idx=BLANK_IDX)]
        onnx_text = [item.raw_text for item in ctc_greedy_decode(onnx_probs, charset=PLATE_CHARSET, blank_idx=BLANK_IDX)]
        decoded_match += sum(left == right for left, right in zip(torch_text, onnx_text))
        decoded_total += len(torch_text)
        seen += int(images.shape[0])
    if max_diff >= 1e-4:
        raise ValueError(f"Parity trên val-list: max_abs_diff={max_diff:.8g} >= 1e-4")
    if decoded_match != decoded_total:
        raise ValueError(f"CTC decode PyTorch/ONNX khác nhau: {decoded_match}/{decoded_total} khớp")
    return {
        "samples": seen, "max_abs_diff": max_diff,
        "ctc_decode_matches": decoded_match, "ctc_decode_match_rate": 1.0,
    }


def _verify_runtime_recognizer(onnx_path: Path, val_list: Path | None, images_dir: Path | None) -> int:
    from edge_alpr.backend import OnnxBackend
    from edge_alpr.plate.ocr import PlateRecognizer

    crops: list[tuple[np.ndarray, str]] = []
    if val_list is not None:
        samples = load_manifest(val_list, images_dir)
        for sample in samples:
            if sample.layout in {layout for _, layout in crops}:
                continue
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Không đọc được ảnh kiểm tra runtime: {sample.image_path}")
            crops.append((image, sample.layout))
            if len(crops) == 2:
                break
    for layout in ("plate_1line", "plate_2line"):
        if layout not in {known for _, known in crops}:
            # Exercise both serving layout paths even when the optional val TSV
            # contains only one of them.
            crops.append((np.zeros((48, 188, 3), dtype=np.uint8), layout))
    meta_path = onnx_path.with_suffix(".meta.json")
    backend = OnnxBackend(
        onnx_path,
        meta_path,
        expected_module="m3",
        expected_charset=PLATE_CHARSET,
        provider="cpu",
    )
    recognizer = PlateRecognizer(
        {
            "m3": {"arch": "lprnet", "charset": PLATE_CHARSET, "input_hw": list(INPUT_HW)},
            "runtime": {"provider": "cpu"},
        },
        backend=backend,
    )
    results = recognizer.recognize_batch(crops)
    if len(results) != len(crops):
        raise ValueError("PlateRecognizer trả sai số lượng kết quả")
    return len(results)


def export_model(args: argparse.Namespace) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    if PLATE_CHARSET != VN_PLATE_CHARSET or len(PLATE_CHARSET) != 31:
        raise ValueError("PLATE_CHARSET runtime lệch bộ 31 ký tự VN của LPRNet")
    if int(args.opset) < 17:
        raise ValueError("LPRNet ONNX yêu cầu --opset >= 17")
    device = torch.device(str(args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda nhưng CUDA không khả dụng")
    weights = _resolve_path(args.weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {weights}")
    output = _resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    model = LPRNet(num_classes=len(PLATE_CHARSET) + 1).to(device)
    loaded_keys, skipped_keys = load_pretrained_lprnet(model, weights)
    _require_complete_checkpoint(model, loaded_keys, skipped_keys)
    model.eval()
    wrapper = LPRNetOnnxExportWrapper(model).to(device).eval()
    dummy = torch.zeros((1, 3, *INPUT_HW), dtype=torch.float32, device=device)
    torch.onnx.export(
        wrapper,
        dummy,
        str(output),
        export_params=True,
        opset_version=int(args.opset),
        do_constant_folding=True,
        input_names=["images"],
        output_names=["probs"],
        dynamic_axes={"images": {0: "batch"}, "probs": {0: "batch"}},
        dynamo=False,
    )

    graph = onnx.load(str(output), load_external_data=True)
    onnx.checker.check_model(graph)
    embedded_graph_sha256 = _add_embedded_metadata(graph)
    onnx.save(graph, str(output))
    graph = onnx.load(str(output), load_external_data=True)
    input_shape, output_shape = _validate_graph(graph)

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    parity = _run_parity(wrapper, session, device)
    val_list_parity = None
    val_list = _resolve_path(args.val_list) if args.val_list is not None else None
    images_dir = _resolve_path(args.images_dir) if args.images_dir is not None else None
    if val_list is not None:
        val_list_parity = _run_list_parity(wrapper, session, device, val_list, images_dir)

    checkpoint_info = {"filename": weights.name, "sha256": _sha256(weights)}
    meta: dict[str, Any] = {
        "schema_version": 5,
        "module": "m3_ocr",
        "arch": "lprnet",
        "version": "5.1",
        "framework": {"name": "PyTorch", "version": torch.__version__},
        "base_weights": weights.name,
        "source_checkpoint": checkpoint_info,
        "input_hw": list(INPUT_HW),
        "charset": PLATE_CHARSET,
        "blank_idx": BLANK_IDX,
        "input": {"name": "images", "shape": ["batch", 3, *INPUT_HW], "dtype": "float32"},
        "output": {
            "name": "probs",
            "shape": ["batch", "T>=18", len(PLATE_CHARSET) + 1],
            "layout": "ctc_probs_NTC",
            "dtype": "float32",
        },
        "output_layout": "ctc_probs_NTC",
        "preprocess": {
            "resize_mode": "stretch",
            "pad_value": 114,
            "color_order": "BGR",
            "mean": 0.5,
            "std": 0.5,
            "scale": 1.0 / 255.0,
        },
        "postprocess": {"use_nms": False, "blank_idx": BLANK_IDX, "min_timesteps": OUTPUT_TIMESTEPS},
        "onnx_sha256": _sha256(output),
        "embedded_graph_sha256": embedded_graph_sha256,
        "export": {
            "opset": int(args.opset),
            "input_shape": input_shape,
            "output_shape": output_shape,
            "parity_max_abs_diff": parity,
            "val_list_parity": val_list_parity,
            "pretrained_loaded_tensors": len(loaded_keys),
            "pretrained_skipped_keys": skipped_keys,
        },
    }
    sidecar = output.with_suffix(".meta.json")
    sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    runtime_results = _verify_runtime_recognizer(output, val_list, images_dir)
    report = {
        "onnx": str(output),
        "metadata": str(sidecar),
        "onnx_sha256": meta["onnx_sha256"],
        "parity_max_abs_diff": parity,
        "val_list_parity": val_list_parity,
        "recognizer_results": runtime_results,
        "pretrained_loaded": len(loaded_keys),
        "pretrained_skipped": len(skipped_keys),
    }
    return report


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="best.pt")
    parser.add_argument("--output", type=Path, default=Path("weights/plate_rec_lprnet.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--val-list", "--val-manifest", dest="val_list", type=Path, help="Tệp val OCR để đo parity và so sánh CTC")
    parser.add_argument("--images-dir", type=Path, help="Gốc ảnh cho image_path tương đối trong TSV")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = export_model(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"export_lprnet_onnx: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
