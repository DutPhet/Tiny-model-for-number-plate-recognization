"""Giao diện dòng lệnh ``edge-alpr`` và mã thoát chuẩn ``0/2/3/4/5`` (§4.2).

Mã thoát:
  0 — Thành công.
  2 — Đối số sai (argparse).
  3 — Lỗi cấu hình / hợp đồng / checksum / thiếu model.
  4 — Không mở được nguồn hoặc vượt max_decode_errors.
  5 — Lỗi suy luận khi chạy / OOM (thử giải phóng cache, retry 1 lần).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from edge_alpr.config import ConfigError, load_config
from edge_alpr.contracts import ContractMismatchError
from edge_alpr.types import (
    EXIT_BAD_ARGS,
    EXIT_CONFIG_OR_CONTRACT_ERROR,
    EXIT_RUNTIME_INFERENCE_ERROR,
    EXIT_SOURCE_ERROR,
    EXIT_SUCCESS,
    MAIN_TIMING_KEYS,
    WORKER_TIMING_KEYS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edge-alpr",
        description="Hệ thống Nhận diện & Phân loại Phương tiện, Đọc Biển số Thời gian thực ở Biên (v3.0).",
    )
    # Nguồn (§4.2)
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Ảnh (.jpg/.png), video (.mp4/.avi), chỉ số webcam, URL rtsp://|http(s):// hoặc chuỗi GStreamer.",
    )
    # Mô hình (§4.2)
    parser.add_argument(
        "--models-dir", type=Path, default=Path("weights"),
        help="Thư mục chứa ONNX và MANIFEST.sha256 (mặc định: weights/).",
    )
    parser.add_argument(
        "--backend", choices=["auto", "trt", "rknn", "onnx"], default=None,
        help="Backend suy luận (ghi đè runtime.backend).",
    )
    parser.add_argument(
        "--precision", choices=["fp16", "int8", "fp32"], default=None,
        help="Độ chính xác suy luận (ghi đè runtime.precision).",
    )
    # Cấu hình (§4.2)
    parser.add_argument(
        "--config-dir", type=Path, default=Path("configs"),
        help="Thư mục cấu hình (mặc định: configs/).",
    )
    parser.add_argument(
        "--tier", choices=["A", "B", "C"], default=None,
        help="Hạng thiết bị (ghi đè tiers/<tier>.json).",
    )
    parser.add_argument(
        "--profile", type=str, default=None,
        help="device_id cho profile ghi đè (configs/profiles/<device_id>.json).",
    )
    # Đầu ra (§4.2)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports"),
        help="Thư mục lưu media đầu ra (mặc định: reports/).",
    )
    parser.add_argument(
        "--output-json", type=Path, default=None,
        help="Đường dẫn xuất JSON Lines (mỗi dòng một FrameAlprResult).",
    )
    parser.add_argument(
        "--no-video", action="store_true",
        help="Không ghi video đầu ra.",
    )
    # Hiển thị / gỡ lỗi (§4.2)
    parser.add_argument(
        "--show", action="store_true",
        help="Hiển thị cửa sổ xem trực tiếp.",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Giới hạn số khung xử lý.",
    )
    parser.add_argument(
        "--debug-draw-all", action="store_true",
        help="Vẽ cả các track chưa qua cổng hiển thị (màu xám đậm #<id>).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Mức ghi log (mặc định: INFO).",
    )
    # Hiệu năng (§4.2, §8.5)
    parser.add_argument(
        "--bench", action="store_true",
        help="Đo hiệu năng p50/p95/p99 cho từng giai đoạn, FPS và RSS bộ nhớ đỉnh (§8.5).",
    )
    # Quyền riêng tư (§4.2, §9.1)
    parser.add_argument(
        "--blur-plates", action="store_true",
        help="Làm mờ vùng biển số trên media xuất.",
    )
    parser.add_argument(
        "--no-plate-log", action="store_true",
        help="Lược bỏ chuỗi biển khỏi JSON Lines xuất ra.",
    )
    return parser


# ---------------------------------------------------------------------------
# Bench helpers
# ---------------------------------------------------------------------------

def _percentile(data: list[float], p: float) -> float:
    """Tính phân vị p (0–100) trên danh sách đã có giá trị."""
    if not data:
        return float("nan")
    s = sorted(data)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _peak_rss_mb() -> float:
    """Trả RSS bộ nhớ đỉnh (MB). Dùng psutil nếu có, fallback về resource."""
    try:
        import psutil
        import os
        proc = psutil.Process(os.getpid())
        return proc.memory_info().rss / 1024 / 1024
    except ImportError:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float("nan")


def _print_bench_report(
    timing_records: list[dict[str, float | None]],
    fps_values: list[float],
    peak_rss: float,
    n_frames: int,
) -> None:
    """In báo cáo bench theo §8.5."""
    all_keys = list(MAIN_TIMING_KEYS) + list(WORKER_TIMING_KEYS)
    print("\n========== BENCH REPORT ==========")
    print(f"{'Stage':<20} {'p50':>8} {'p95':>8} {'p99':>8}  (ms)")
    print("-" * 50)
    for key in all_keys:
        vals = [
            rec[key]
            for rec in timing_records
            if rec.get(key) is not None
        ]
        if not vals:
            print(f"  {key:<18} {'N/A':>8} {'N/A':>8} {'N/A':>8}")
        else:
            p50 = _percentile(vals, 50)
            p95 = _percentile(vals, 95)
            p99 = _percentile(vals, 99)
            print(f"  {key:<18} {p50:8.2f} {p95:8.2f} {p99:8.2f}")

    print("-" * 50)
    fps_p50 = _percentile(fps_values, 50) if fps_values else float("nan")
    fps_p5 = _percentile(fps_values, 5) if fps_values else float("nan")
    print(f"  {'FPS p50':<18} {fps_p50:8.2f}")
    print(f"  {'FPS p5':<18} {fps_p5:8.2f}")
    print(f"  {'Frames processed':<18} {n_frames:>8}")
    print(f"  {'Peak RSS (MB)':<18} {peak_rss:8.1f}")
    print("===================================\n")


# ---------------------------------------------------------------------------
# JSON Lines output helper
# ---------------------------------------------------------------------------

def _strip_plate_log(d: dict[str, Any]) -> dict[str, Any]:
    """Lược bỏ chuỗi biển trong dict FrameAlprResult (§4.2 --no-plate-log)."""
    result = dict(d)
    vehicles_out = []
    for v in result.get("vehicles", []):
        v2 = dict(v)
        v2["plate_text"] = None
        v2["plate_display"] = None
        vehicles_out.append(v2)
    result["vehicles"] = vehicles_out
    # Xóa plate_text trong events
    events_out = []
    for e in result.get("events", []):
        e2 = dict(e)
        e2["plate_text"] = None
        events_out.append(e2)
    result["events"] = events_out
    return result


def _release_inference_cache(pipeline: Any) -> None:
    """Collect Python allocations and ask available engines to release reusable caches."""
    gc.collect()
    seen: set[int] = set()
    components = [
        getattr(pipeline, "_m1_backend", None),
        getattr(pipeline, "_plate_worker", None),
        getattr(pipeline, "_plate_processor", None),
    ]
    for component in components:
        if component is None or id(component) in seen:
            continue
        seen.add(id(component))
        for method_name in ("release_cache", "clear_cache"):
            release = getattr(component, method_name, None)
            if callable(release):
                release()
                break


def _with_oom_retry(pipeline: Any, operation, *args):
    """Retry a single inference operation once after an OOM and cache release."""
    try:
        return operation(*args)
    except MemoryError:
        logger.warning("OOM: giải phóng cache và thử lại")
        _release_inference_cache(pipeline)
        return operation(*args)


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def _run_pipeline(args: argparse.Namespace, config: Any) -> int:
    """Vòng chính: đọc khung, xử lý, ghi JSON Lines, hiển thị (§4.2).

    Returns exit code.
    """
    import cv2

    from edge_alpr.runtime.capture import FrameCapture, SourceError
    from edge_alpr.runtime.pipeline import AlprPipeline
    from edge_alpr.visualize import VisualizeState, render_frame

    cfg = config.inference
    queue_size = int(cfg.get("runtime", {}).get("queue_size", 1))
    max_decode_errors = int(cfg.get("runtime", {}).get("max_decode_errors", 30))
    warmup_frames = int(cfg.get("runtime", {}).get("warmup_frames", 10))

    # Mở nguồn
    try:
        capture = FrameCapture(
            source=args.source,
            queue_size=queue_size,
            max_decode_errors=max_decode_errors,
        )
    except SourceError as exc:
        logger.error("Không mở được nguồn: %s", exc)
        return EXIT_SOURCE_ERROR

    # Khởi tạo pipeline
    pipeline = AlprPipeline(config)
    pipeline.warmup(warmup_frames)

    # Trạng thái hiển thị
    viz_state = VisualizeState()
    is_single = capture.is_single_image()

    # Mở file JSON Lines
    json_file = None
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        json_file = open(args.output_json, "w", encoding="utf-8")

    # Bench: thu thập timing records
    timing_records: list[dict[str, Any]] = []
    fps_values: list[float] = []
    bench_start_ts: float = time.monotonic()
    frame_count: int = 0
    last_frame_ts: float = -1.0
    peak_rss_start = _peak_rss_mb() if args.bench else 0.0

    exit_code = EXIT_SUCCESS
    window_name = "edge-alpr"
    video_writer = None
    video_output_path: Path | None = None

    def write_video_frame(frame: Any) -> None:
        nonlocal video_writer, video_output_path
        if args.no_video or is_single:
            return
        if video_writer is None:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            video_output_path = output_dir / "output.mp4"
            fps = float(getattr(capture, "fps_source", 30.0) or 30.0)
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(str(video_output_path), fourcc, fps, (width, height))
            if hasattr(video_writer, "isOpened") and not video_writer.isOpened():
                video_writer.release()
                video_writer = None
                raise RuntimeError(f"Không mở được video đầu ra: {video_output_path}")
        video_writer.write(frame)

    try:
        # Chế độ ảnh đơn
        if is_single:
            cf = capture.read()
            if cf is None:
                logger.error("Không đọc được ảnh đơn: %s", args.source)
                return EXIT_SOURCE_ERROR

            try:
                single_image_operation = getattr(pipeline, "run_single_image", None)
                if single_image_operation is None:
                    single_image_operation = pipeline.process_single_image
                result = _with_oom_retry(pipeline, single_image_operation, cf.frame_bgr)
            except Exception as exc:
                logger.error("Lỗi suy luận ảnh đơn: %s", exc)
                return EXIT_RUNTIME_INFERENCE_ERROR
            frame_count = 1

            # Ghi JSON Lines
            if json_file is not None:
                rd = result.to_dict()
                if args.no_plate_log:
                    rd = _strip_plate_log(rd)
                json_file.write(json.dumps(rd, ensure_ascii=False) + "\n")

            # Hiển thị
            if args.show or not args.no_video:
                # Nhúng plate_rules vào cfg tạm để render_frame dùng
                render_cfg = dict(cfg)
                render_cfg["_plate_rules"] = config.plate_rules
                frame_out = render_frame(
                    cf.frame_bgr.copy(), result, render_cfg,
                    viz_state=viz_state,
                    debug_draw_all=args.debug_draw_all,
                    blur_plates=args.blur_plates,
                    tier=args.tier,
                    single_shot=True,
                    is_live=False,
                )
                if not args.no_video:
                    output_dir = Path(args.output_dir)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    suffix = Path(args.source).suffix.lower() or ".jpg"
                    image_path = output_dir / f"{Path(args.source).stem}_annotated{suffix}"
                    if not cv2.imwrite(str(image_path), frame_out):
                        raise RuntimeError(f"Không ghi được ảnh đầu ra: {image_path}")
                if args.show:
                    cv2.imshow(window_name, frame_out)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()

        else:
            # Chế độ video / stream
            while True:
                if args.max_frames is not None and frame_count >= args.max_frames:
                    break

                try:
                    cf = capture.read()
                except SourceError as exc:
                    logger.error("Lỗi nguồn: %s", exc)
                    exit_code = EXIT_SOURCE_ERROR
                    break

                if cf is None:
                    break

                pipeline._dropped_frames = capture.dropped_frames  # type: ignore[attr-defined]

                # Xử lý khung — OOM retry (§4.2)
                try:
                    result = _with_oom_retry(
                        pipeline,
                        pipeline.process_frame,
                        cf.frame_bgr,
                        cf.frame_idx,
                        cf.timestamp_sec,
                    )
                except Exception as exc:
                    logger.error("Lỗi suy luận: %s", exc)
                    exit_code = EXIT_RUNTIME_INFERENCE_ERROR
                    break

                # FPS cho bench
                now = time.monotonic()
                if last_frame_ts > 0:
                    dt = now - last_frame_ts
                    if dt > 0:
                        fps_values.append(1.0 / dt)
                last_frame_ts = now
                frame_count += 1

                # Ghi JSON Lines
                if json_file is not None:
                    rd = result.to_dict()
                    if args.no_plate_log:
                        rd = _strip_plate_log(rd)
                    json_file.write(json.dumps(rd, ensure_ascii=False) + "\n")

                # Bench timing
                if args.bench:
                    timing_records.append(dict(result.timing_ms))

                # Hiển thị
                if args.show or not args.no_video:
                    render_cfg = dict(cfg)
                    render_cfg["_plate_rules"] = config.plate_rules
                    frame_out = render_frame(
                        cf.frame_bgr.copy(), result, render_cfg,
                        viz_state=viz_state,
                        debug_draw_all=args.debug_draw_all,
                        blur_plates=args.blur_plates,
                        tier=args.tier,
                        single_shot=False,
                        is_live=capture.is_live(),
                    )
                    write_video_frame(frame_out)
                    if args.show:
                        cv2.imshow(window_name, frame_out)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q") or key == 27:  # q hoặc ESC
                            break

    except KeyboardInterrupt:
        logger.info("Người dùng ngắt (Ctrl+C)")

    finally:
        capture.close()
        if json_file is not None:
            json_file.close()
        if video_writer is not None:
            video_writer.release()
        if args.show:
            import cv2 as _cv2
            _cv2.destroyAllWindows()
        if hasattr(pipeline, "_plate_worker") and pipeline._plate_worker is not None:
            pipeline._plate_worker.close()  # type: ignore[union-attr]

    # Báo cáo bench (§8.5)
    if args.bench and timing_records:
        peak_rss = _peak_rss_mb()
        _print_bench_report(timing_records, fps_values, peak_rss, frame_count)

    return exit_code


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_SUCCESS if exc.code == 0 else EXIT_BAD_ARGS

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Ghi đè runtime từ CLI flags
    cli_overrides: dict[str, Any] = {}
    runtime_overrides: dict[str, Any] = {}
    if args.backend is not None:
        runtime_overrides["backend"] = args.backend
    if args.precision is not None:
        runtime_overrides["precision"] = args.precision
    if runtime_overrides:
        cli_overrides["runtime"] = runtime_overrides

    # Tải cấu hình (§4.2 — mã 3 nếu lỗi)
    try:
        config = load_config(
            config_dir=args.config_dir,
            tier=args.tier,
            profile=args.profile,
            cli_overrides=cli_overrides or None,
        )
    except (ConfigError, ContractMismatchError, FileNotFoundError) as exc:
        logger.error("Lỗi cấu hình/hợp đồng: %s", exc)
        return EXIT_CONFIG_OR_CONTRACT_ERROR

    # Kiểm tra models-dir (§4.2 — mã 3 nếu thiếu)
    if not args.models_dir.exists():
        logger.error(
            "Không tìm thấy thư mục mô hình: %s — dùng --models-dir để chỉ định", args.models_dir
        )
        return EXIT_CONFIG_OR_CONTRACT_ERROR

    # Chạy pipeline
    try:
        return _run_pipeline(args, config)
    except (ConfigError, ContractMismatchError) as exc:
        logger.error("Lỗi cấu hình/hợp đồng khi chạy: %s", exc)
        return EXIT_CONFIG_OR_CONTRACT_ERROR
    except Exception as exc:  # pragma: no cover
        logger.exception("Lỗi không mong đợi: %s", exc)
        return EXIT_RUNTIME_INFERENCE_ERROR


if __name__ == "__main__":
    sys.exit(main())
