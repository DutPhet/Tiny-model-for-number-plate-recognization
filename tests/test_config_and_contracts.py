"""Kiểm thử cấu hình, lược đồ JSON, hợp đồng mô hình, ROI, CLI và ràng buộc gói runtime (§2, §4.2, §7.2, §8.4)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from edge_alpr.cli import main as cli_main
from edge_alpr.config import ConfigError, load_config
from edge_alpr.contracts import (
    ContractMismatchError,
    load_model_meta,
    validate_layout_activation,
    validate_model_contract,
    verify_manifest_sha256,
)
from edge_alpr.roi import extract_plate_search_roi
from edge_alpr.types import (
    EXIT_BAD_ARGS,
    EXIT_CONFIG_OR_CONTRACT_ERROR,
    PLATE_CHARSET,
    PLATE_LAYOUTS,
    VEHICLE_CLASSES,
    FrameAlprResult,
    PlateObservation,
    PlateLockEvent,
    TrackedPlateResult,
    WORKER_TIMING_KEYS,
    MAIN_TIMING_KEYS,
)


# ---------------------------------------------------------------------------
# §2.1: Config loading & merge
# ---------------------------------------------------------------------------


def test_load_default_and_tiers(config_dir: Path) -> None:
    base = load_config(config_dir)
    assert base.inference["schema_version"] == 3
    assert base.inference["priority"]["k"] == 2
    assert base.inference["m1"]["m1_stride"] == 1
    assert len(base.config_sha256) == 64

    tier_b = load_config(config_dir, tier="B", profile="example_dashcam")
    assert tier_b.inference["m1"]["m1_stride"] == 2
    assert tier_b.inference["runtime"]["precision"] == "int8"

    tier_c = load_config(config_dir, tier="C")
    assert tier_c.inference["priority"]["k"] == 1
    assert tier_c.inference["m1"]["m1_stride"] == 3
    assert tier_c.inference["cmc"]["mode"] == "off"


def test_unknown_config_key_raises_config_error(config_dir: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(config_dir, cli_overrides={"m1": {"unknown_key": 123}})


def test_config_sha256_is_deterministic(config_dir: Path) -> None:
    """SHA-256 cấu hình phải bất biến khi nội dung không thay đổi (§2.1)."""
    cfg1 = load_config(config_dir)
    cfg2 = load_config(config_dir)
    assert cfg1.config_sha256 == cfg2.config_sha256
    assert len(cfg1.config_sha256) == 64


def test_tier_changes_sha256(config_dir: Path) -> None:
    """Thay đổi tier phải dẫn đến SHA-256 khác (§2.1)."""
    base = load_config(config_dir)
    tier_a = load_config(config_dir, tier="A")
    # Nếu tier A không thay đổi inference thì sha có thể bằng, nhưng tier C thì khác
    tier_c = load_config(config_dir, tier="C")
    assert base.config_sha256 != tier_c.config_sha256


# ---------------------------------------------------------------------------
# §3.1A: Hằng số bộ ký tự và danh sách lớp
# ---------------------------------------------------------------------------


def test_plate_dict_and_constants(config_dir: Path) -> None:
    dict_lines = (config_dir / "training" / "plate_dict.txt").read_text(encoding="utf-8").splitlines()
    assert len(dict_lines) == 31
    assert "".join(dict_lines) == PLATE_CHARSET
    for forbidden in ("I", "J", "O", "Q", "W"):
        assert forbidden not in PLATE_CHARSET
    assert VEHICLE_CLASSES == ("motorcycle", "car", "van_pickup", "truck", "bus", "three_wheeler")
    assert PLATE_LAYOUTS == ("plate_1line", "plate_2line")


def test_plate_dict_no_trailing_blank(config_dir: Path) -> None:
    """plate_dict.txt không được có dòng trống cuối (§3.4A)."""
    raw = (config_dir / "training" / "plate_dict.txt").read_text(encoding="utf-8")
    assert not raw.endswith("\n"), "plate_dict.txt không được kết thúc bằng newline thừa"


def test_plate_charset_length() -> None:
    """PLATE_CHARSET phải có đúng 31 ký tự (§3.4A)."""
    assert len(PLATE_CHARSET) == 31
    assert len(set(PLATE_CHARSET)) == 31  # không có ký tự trùng


# ---------------------------------------------------------------------------
# §3.4B: plate_rules.json — province codes & unsupported_series
# ---------------------------------------------------------------------------


def test_province_codes_format(config_dir: Path) -> None:
    """Tất cả mã tỉnh phải khớp ^[1-9][0-9]$ và duy nhất (§3.4B)."""
    import re
    rules = json.loads((config_dir / "plate_rules.json").read_text(encoding="utf-8"))
    codes = rules["province_codes"]
    assert len(codes) == 81, f"Cần đúng 81 mã tỉnh, hiện có {len(codes)}"
    assert len(set(codes)) == 81, "Mã tỉnh phải duy nhất"
    pattern = re.compile(r"^[1-9][0-9]$")
    for code in codes:
        assert pattern.match(code), f"Mã tỉnh {code!r} không khớp ^[1-9][0-9]$"


def test_unsupported_series(config_dir: Path) -> None:
    """unsupported_series phải chứa đủ NG, NN, CV, QT (§3.4D)."""
    rules = json.loads((config_dir / "plate_rules.json").read_text(encoding="utf-8"))
    series = set(rules["unsupported_series"])
    assert {"NG", "NN", "CV", "QT"} <= series


def test_plate_rules_schema_version(config_dir: Path) -> None:
    rules = json.loads((config_dir / "plate_rules.json").read_text(encoding="utf-8"))
    assert rules.get("schema_version") == 3


# ---------------------------------------------------------------------------
# §2.2: layout ↔ activation consistency
# ---------------------------------------------------------------------------


def test_model_meta_contract_and_layout_activation(tmp_path: Path, config_dir: Path) -> None:
    validate_layout_activation("yolo_cxcywh_cls", "sigmoid")
    validate_layout_activation("ctc_probs_NTC", "softmax")
    validate_layout_activation("ctc_logits_TNC", "none")

    with pytest.raises(ContractMismatchError):
        validate_layout_activation("ctc_probs_NTC", "none")

    meta_dict = {
        "schema_version": 3,
        "module": "m3_ocr",
        "framework": {"name": "paddleocr", "version": "3.0.0"},
        "base_weights": "latin_PP-OCRv5_mobile_rec",
        "charset": PLATE_CHARSET,
        "input": {
            "name": "x",
            "shape": [1, 3, 48, 224],
            "dtype": "float32",
            "resize": "rec_pad_right",
            "pad_value": 0,
            "color_order": "BGR",
            "scale": 1.0 / 255.0,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "output": {
            "name": "probs",
            "shape": [1, 25, 32],
            "layout": "ctc_probs_NTC",
            "score_activation": "softmax",
        },
        "ocr": {
            "rec_image_shape": [3, 48, 224],
            "ctc_steps": 25,
            "max_text_length": 10,
            "decode": "ctc_greedy",
        },
        "train_meta": {
            "git_commit": "0000000",
            "config_sha256": "a" * 64,
            "dataset_manifest_sha256": "b" * 64,
            "epochs": 100,
            "created_utc": "2026-11-29T00:00:00Z",
        },
        "onnx_sha256": "c" * 64,
    }
    meta_path = tmp_path / "plate_rec_ppocrv5.meta.json"
    meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")

    meta = load_model_meta(meta_path, schema_path=config_dir / "schemas" / "model_meta.schema.json")
    contracts = json.loads((config_dir / "model_contracts.json").read_text(encoding="utf-8"))
    validate_model_contract(
        meta,
        contracts["modules"]["m3_ocr"],
        actual_input_shape=(1, 3, 48, 224),
        actual_output_shape=(1, 25, 32),
    )

    with pytest.raises(ContractMismatchError):
        validate_model_contract(
            meta,
            contracts["modules"]["m3_ocr"],
            actual_input_shape=(1, 3, 32, 224),
        )


def test_wrong_activation_raises(tmp_path: Path, config_dir: Path) -> None:
    """layout=ctc_probs_NTC phải đi kèm softmax, nếu không -> ContractMismatchError."""
    with pytest.raises(ContractMismatchError):
        validate_layout_activation("ctc_probs_NTC", "sigmoid")

    with pytest.raises(ContractMismatchError):
        validate_layout_activation("yolo_cxcywh_cls", "softmax")

    with pytest.raises(ContractMismatchError):
        validate_layout_activation("unknown_layout", "sigmoid")


# ---------------------------------------------------------------------------
# §3.1B, §3.3A, §3.4A: Output shape checks per module
# ---------------------------------------------------------------------------


def test_m1_output_shape_valid(tmp_path: Path, config_dir: Path) -> None:
    """m1_vehicle phải chấp nhận shape (1, 10, 5040)."""
    meta_dict = _make_m1_meta_dict()
    meta_path = tmp_path / "vehicle_yolo11n.meta.json"
    meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")
    meta = load_model_meta(meta_path)
    contracts = json.loads((config_dir / "model_contracts.json").read_text(encoding="utf-8"))
    # Không ném lỗi
    validate_model_contract(meta, contracts["modules"]["m1_vehicle"],
                            actual_output_shape=(1, 10, 5040))


def test_m1_output_shape_wrong_anchors(tmp_path: Path, config_dir: Path) -> None:
    meta_dict = _make_m1_meta_dict()
    meta_path = tmp_path / "vehicle_yolo11n.meta.json"
    meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")
    meta = load_model_meta(meta_path)
    contracts = json.loads((config_dir / "model_contracts.json").read_text(encoding="utf-8"))
    with pytest.raises(ContractMismatchError, match="5040"):
        validate_model_contract(meta, contracts["modules"]["m1_vehicle"],
                                actual_output_shape=(1, 10, 8400))


def test_m1_output_shape_wrong_channels(tmp_path: Path, config_dir: Path) -> None:
    meta_dict = _make_m1_meta_dict()
    meta_path = tmp_path / "vehicle_yolo11n.meta.json"
    meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")
    meta = load_model_meta(meta_path)
    contracts = json.loads((config_dir / "model_contracts.json").read_text(encoding="utf-8"))
    with pytest.raises(ContractMismatchError, match="10"):
        validate_model_contract(meta, contracts["modules"]["m1_vehicle"],
                                actual_output_shape=(1, 85, 5040))


def test_m2_output_shape_valid(tmp_path: Path, config_dir: Path) -> None:
    """m2_plate phải chấp nhận shape (B, 6, 2100) với B >= 1."""
    meta_dict = _make_m2_meta_dict()
    meta_path = tmp_path / "plate_det.meta.json"
    meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")
    meta = load_model_meta(meta_path)
    contracts = json.loads((config_dir / "model_contracts.json").read_text(encoding="utf-8"))
    validate_model_contract(meta, contracts["modules"]["m2_plate"],
                            actual_output_shape=(4, 6, 2100))


def test_m2_output_shape_wrong_cls(tmp_path: Path, config_dir: Path) -> None:
    meta_dict = _make_m2_meta_dict()
    meta_path = tmp_path / "plate_det.meta.json"
    meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")
    meta = load_model_meta(meta_path)
    contracts = json.loads((config_dir / "model_contracts.json").read_text(encoding="utf-8"))
    with pytest.raises(ContractMismatchError, match="6"):
        validate_model_contract(meta, contracts["modules"]["m2_plate"],
                                actual_output_shape=(4, 7, 2100))


def test_m3_output_shape_too_few_steps(tmp_path: Path, config_dir: Path) -> None:
    """m3_ocr phải từ chối nếu số bước CTC < min_ctc_steps."""
    meta_dict = _make_m3_meta_dict()
    meta_path = tmp_path / "plate_rec.meta.json"
    meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")
    meta = load_model_meta(meta_path)
    contracts = json.loads((config_dir / "model_contracts.json").read_text(encoding="utf-8"))
    with pytest.raises(ContractMismatchError):
        # T=5 < min_ctc_steps(21)
        validate_model_contract(meta, contracts["modules"]["m3_ocr"],
                                actual_output_shape=(1, 5, 32))


def test_m3_output_shape_wrong_classes(tmp_path: Path, config_dir: Path) -> None:
    meta_dict = _make_m3_meta_dict()
    meta_path = tmp_path / "plate_rec.meta.json"
    meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")
    meta = load_model_meta(meta_path)
    contracts = json.loads((config_dir / "model_contracts.json").read_text(encoding="utf-8"))
    with pytest.raises(ContractMismatchError, match="32"):
        # 33 lớp thay vì 32
        validate_model_contract(meta, contracts["modules"]["m3_ocr"],
                                actual_output_shape=(1, 25, 33))


# ---------------------------------------------------------------------------
# §5.1: PlateObservation.__post_init__ bất biến no_plate / center_outside_vehicle
# ---------------------------------------------------------------------------


def test_plate_observation_no_plate_all_none() -> None:
    """PlateObservation với rejected_reason='no_plate' phải có tất cả trường biển = None (§5.1)."""
    obs = PlateObservation(
        track_id=1,
        ts=0.0,
        plate_box_xyxy=None,
        plate_box_rel=None,
        plate_det_conf=None,
        plate_layout=None,
        raw_text=None,
        clean=None,
        ocr_conf_mean=None,
        ocr_conf_min=None,
        sharpness=None,
        plate_color=None,
        rejected_reason="no_plate",
        timing_ms={"m2": 5.0, "m3": 0.0},
    )
    assert obs.rejected_reason == "no_plate"
    assert obs.clean is None


def test_plate_observation_no_plate_with_non_none_raises() -> None:
    """PlateObservation phải ném ValueError nếu raw_text không phải None khi no_plate."""
    with pytest.raises(ValueError, match="raw_text"):
        PlateObservation(
            track_id=1,
            ts=0.0,
            plate_box_xyxy=None,
            plate_box_rel=None,
            plate_det_conf=None,
            plate_layout=None,
            raw_text="51A12345",  # <-- phải None
            clean=None,
            ocr_conf_mean=None,
            ocr_conf_min=None,
            sharpness=None,
            plate_color=None,
            rejected_reason="no_plate",
            timing_ms={},
        )


def test_plate_observation_center_outside_vehicle_null_invariant() -> None:
    """PlateObservation với center_outside_vehicle phải có plate_box_xyxy=None."""
    with pytest.raises(ValueError, match="plate_box_xyxy"):
        PlateObservation(
            track_id=2,
            ts=1.0,
            plate_box_xyxy=(10.0, 20.0, 50.0, 40.0),  # <-- phải None
            plate_box_rel=None,
            plate_det_conf=None,
            plate_layout=None,
            raw_text=None,
            clean=None,
            ocr_conf_mean=None,
            ocr_conf_min=None,
            sharpness=None,
            plate_color=None,
            rejected_reason="center_outside_vehicle",
            timing_ms={},
        )


def test_plate_observation_other_reason_allows_values() -> None:
    """Với lý do từ chối khác, trường biển có thể có giá trị."""
    obs = PlateObservation(
        track_id=3,
        ts=2.0,
        plate_box_xyxy=(10.0, 20.0, 50.0, 40.0),
        plate_box_rel=(0.1, 0.2, 0.5, 0.8),
        plate_det_conf=0.85,
        plate_layout="plate_1line",
        raw_text="51A12345",
        clean="51A12345",
        ocr_conf_mean=0.92,
        ocr_conf_min=0.78,
        sharpness=120.5,
        plate_color="white",
        rejected_reason="quality_gate",
        timing_ms={"m2": 3.0, "m3": 8.0},
    )
    assert obs.clean == "51A12345"
    d = obs.to_dict()
    assert d["clean"] == "51A12345"
    assert d["rejected_reason"] == "quality_gate"


# ---------------------------------------------------------------------------
# §5.1: FrameAlprResult.worker_overruns là thuộc tính dẫn xuất
# ---------------------------------------------------------------------------


def test_frame_alpr_result_worker_overruns_property() -> None:
    """worker_overruns = queue_evictions + queue_rejections (§1.5)."""
    result = FrameAlprResult(
        frame_idx=0,
        timestamp_sec=0.0,
        queue_evictions=3,
        queue_rejections=7,
    )
    assert result.worker_overruns == 10

    result2 = FrameAlprResult(frame_idx=1, timestamp_sec=0.033)
    assert result2.worker_overruns == 0


def test_frame_alpr_result_to_dict_contains_worker_overruns() -> None:
    """to_dict() phải xuất worker_overruns đã được tính (§5.1)."""
    result = FrameAlprResult(
        frame_idx=5,
        timestamp_sec=0.165,
        queue_evictions=2,
        queue_rejections=1,
        plate_obs_count=0,
    )
    d = result.to_dict()
    assert d["worker_overruns"] == 3
    assert d["queue_evictions"] == 2
    assert d["queue_rejections"] == 1


def test_frame_alpr_result_timing_null_when_no_obs() -> None:
    """Khi plate_obs_count=0, không có worker timing nào được đặt (§5.1)."""
    result = FrameAlprResult(frame_idx=0, timestamp_sec=0.0, plate_obs_count=0)
    for key in WORKER_TIMING_KEYS:
        # timing_ms mặc định rỗng hoặc các key worker phải None
        assert result.timing_ms.get(key) is None


def test_frame_alpr_result_serialization() -> None:
    """to_dict() phải trả về dict JSON-serializable."""
    lock_ev = PlateLockEvent(
        track_id=1, plate_text="51A12345", lock_ts=1.5,
        lock_evidence={"votes": 5, "conf": 0.9}
    )
    result = FrameAlprResult(
        frame_idx=10,
        timestamp_sec=0.333,
        events=[lock_ev],
        dropped_frames=1,
        plate_obs_count=1,
    )
    d = result.to_dict()
    # Phải JSON-serializable
    s = json.dumps(d)
    assert "51A12345" in s
    assert d["dropped_frames"] == 1
    assert d["plate_obs_count"] == 1


# ---------------------------------------------------------------------------
# §5.1: PlateObservation.to_dict() JSON serialization
# ---------------------------------------------------------------------------


def test_plate_observation_to_dict_serializable() -> None:
    obs = PlateObservation(
        track_id=5,
        ts=3.5,
        plate_box_xyxy=(10.0, 20.0, 80.0, 50.0),
        plate_box_rel=(0.1, 0.2, 0.8, 0.9),
        plate_det_conf=0.9,
        plate_layout="plate_2line",
        raw_text="51B23456",
        clean="51B23456",
        ocr_conf_mean=0.95,
        ocr_conf_min=0.88,
        sharpness=200.0,
        plate_color="yellow",
        rejected_reason=None,
        timing_ms={"m2": 4.0, "m3": 10.0, "worker_total": 15.0},
    )
    d = obs.to_dict()
    s = json.dumps(d)
    assert "51B23456" in s
    assert d["plate_color"] == "yellow"
    assert d["plate_layout"] == "plate_2line"


# ---------------------------------------------------------------------------
# §9.2: MANIFEST.sha256 checksum
# ---------------------------------------------------------------------------


def test_manifest_sha256_mismatch_raises(tmp_path: Path) -> None:
    model_file = tmp_path / "vehicle_yolo11n.onnx"
    model_file.write_bytes(b"dummy-onnx")
    manifest = tmp_path / "MANIFEST.sha256"
    manifest.write_text(f"{'0' * 64}  vehicle_yolo11n.onnx\n", encoding="utf-8")

    with pytest.raises(ContractMismatchError):
        verify_manifest_sha256(manifest, model_file)


def test_manifest_sha256_correct(tmp_path: Path) -> None:
    """MANIFEST.sha256 với checksum đúng không ném lỗi."""
    import hashlib
    content = b"valid-onnx-content"
    digest = hashlib.sha256(content).hexdigest()
    model_file = tmp_path / "vehicle_yolo11n.onnx"
    model_file.write_bytes(content)
    manifest = tmp_path / "MANIFEST.sha256"
    manifest.write_text(f"{digest}  vehicle_yolo11n.onnx\n", encoding="utf-8")

    actual = verify_manifest_sha256(manifest, model_file)
    assert actual == digest


# ---------------------------------------------------------------------------
# §3.2D: ROI extraction
# ---------------------------------------------------------------------------


def test_extract_plate_search_roi_bounds() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi, (rx1, ry1, rx2, ry2) = extract_plate_search_roi(
        frame, (100.0, 200.0, 300.0, 400.0), top_trim_ratio=0.30, pad_ratio=0.08
    )
    assert roi.shape == (ry2 - ry1, rx2 - rx1, 3)
    assert 0 <= rx1 < rx2 <= 1280
    assert 0 <= ry1 < ry2 <= 720


def test_extract_plate_search_roi_is_copy() -> None:
    """ROI trả về phải là bản sao độc lập (§3.2D)."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
    roi, _ = extract_plate_search_roi(frame, (10.0, 10.0, 200.0, 200.0), 0.3, 0.1)
    roi[:] = 0  # thay đổi roi không ảnh hưởng frame gốc
    assert frame[50, 50, 0] == 128


def test_extract_plate_search_roi_clamps_to_frame() -> None:
    """ROI phải được clamp vào giới hạn frame kể cả khi box ở sát mép."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    roi, (rx1, ry1, rx2, ry2) = extract_plate_search_roi(
        frame, (90.0, 80.0, 110.0, 120.0), top_trim_ratio=0.0, pad_ratio=0.2
    )
    assert rx1 >= 0
    assert ry1 >= 0
    assert rx2 <= 100
    assert ry2 <= 100
    assert roi.shape[0] == ry2 - ry1
    assert roi.shape[1] == rx2 - rx1


def test_extract_plate_search_roi_top_trim() -> None:
    """top_trim_ratio=1.0 phải cắt bỏ toàn bộ phần đỉnh (ry1 ~= y2)."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi, (rx1, ry1, rx2, ry2) = extract_plate_search_roi(
        frame, (100.0, 100.0, 300.0, 400.0), top_trim_ratio=1.0, pad_ratio=0.0
    )
    # ry1 >= y2 - 1 (floor/ceil nên có thể lệch 1 pixel)
    assert ry1 >= 399


# ---------------------------------------------------------------------------
# §4.2: CLI exit codes
# ---------------------------------------------------------------------------


def test_cli_exit_codes(tmp_path: Path) -> None:
    assert cli_main([]) == EXIT_BAD_ARGS
    assert cli_main(["--source", "dummy.jpg", "--config-dir", str(tmp_path)]) == EXIT_CONFIG_OR_CONTRACT_ERROR


# ---------------------------------------------------------------------------
# §8.4: Runtime không import framework huấn luyện
# ---------------------------------------------------------------------------


def test_runtime_does_not_import_training_frameworks() -> None:
    for forbidden in ("torch", "paddle", "paddleocr", "ultralytics"):
        assert forbidden not in sys.modules


# ---------------------------------------------------------------------------
# Dữ liệu kiểm thử CSV
# ---------------------------------------------------------------------------


def test_plate_test_csv_data_present(repo_root: Path) -> None:
    pos_rows = list(csv.DictReader((repo_root / "tests" / "data" / "plates_positive.csv").open(encoding="utf-8")))
    neg_rows = list(csv.DictReader((repo_root / "tests" / "data" / "plates_negative.csv").open(encoding="utf-8")))
    assert len(pos_rows) >= 10
    assert len(neg_rows) >= 10
    assert jsonschema is not None


# ---------------------------------------------------------------------------
# Helpers — tạo meta dict mẫu cho từng module
# ---------------------------------------------------------------------------


def _make_m1_meta_dict() -> dict:
    return {
        "schema_version": 3,
        "module": "m1_vehicle",
        "framework": {"name": "ultralytics", "version": "8.3.0"},
        "base_weights": "yolo11n",
        "class_names": ["motorcycle", "car", "van_pickup", "truck", "bus", "three_wheeler"],
        "input": {
            "name": "images",
            "shape": [1, 3, 384, 640],
            "dtype": "float32",
            "resize": "letterbox",
            "pad_value": 114,
            "color_order": "RGB",
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
        "output": {
            "name": "output0",
            "shape": [1, 10, 5040],
            "layout": "yolo_cxcywh_cls",
            "score_activation": "sigmoid",
        },
        "train_meta": {
            "git_commit": "0000000",
            "config_sha256": "a" * 64,
            "dataset_manifest_sha256": "b" * 64,
            "epochs": 100,
            "created_utc": "2026-11-29T00:00:00Z",
        },
        "onnx_sha256": "d" * 64,
    }


def _make_m2_meta_dict() -> dict:
    return {
        "schema_version": 3,
        "module": "m2_plate",
        "framework": {"name": "ultralytics", "version": "8.3.0"},
        "base_weights": "yolo11n",
        "class_names": ["plate_1line", "plate_2line"],
        "input": {
            "name": "images",
            "shape": [1, 3, 320, 320],
            "dtype": "float32",
            "resize": "letterbox",
            "pad_value": 114,
            "color_order": "RGB",
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
        "output": {
            "name": "output0",
            "shape": [1, 6, 2100],
            "layout": "yolo_cxcywh_cls",
            "score_activation": "sigmoid",
        },
        "train_meta": {
            "git_commit": "0000000",
            "config_sha256": "a" * 64,
            "dataset_manifest_sha256": "b" * 64,
            "epochs": 50,
            "created_utc": "2026-11-29T00:00:00Z",
        },
        "onnx_sha256": "e" * 64,
    }


def _make_m3_meta_dict() -> dict:
    return {
        "schema_version": 3,
        "module": "m3_ocr",
        "framework": {"name": "paddleocr", "version": "3.0.0"},
        "base_weights": "latin_PP-OCRv5_mobile_rec",
        "charset": PLATE_CHARSET,
        "input": {
            "name": "x",
            "shape": [1, 3, 48, 224],
            "dtype": "float32",
            "resize": "rec_pad_right",
            "pad_value": 0,
            "color_order": "BGR",
            "scale": 1.0 / 255.0,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "output": {
            "name": "probs",
            "shape": [1, 25, 32],
            "layout": "ctc_probs_NTC",
            "score_activation": "softmax",
        },
        "ocr": {
            "rec_image_shape": [3, 48, 224],
            "ctc_steps": 25,
            "max_text_length": 10,
            "decode": "ctc_greedy",
        },
        "train_meta": {
            "git_commit": "0000000",
            "config_sha256": "a" * 64,
            "dataset_manifest_sha256": "b" * 64,
            "epochs": 100,
            "created_utc": "2026-11-29T00:00:00Z",
        },
        "onnx_sha256": "c" * 64,
    }
