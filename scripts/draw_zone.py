"""Interactively draw normalized capture/ignore polygons into config.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def parse_points(text: str) -> list[list[float]]:
    """Parse space-separated normalized ``x,y`` points and validate a polygon."""
    points: list[list[float]] = []
    for token in text.split():
        values = token.split(",")
        if len(values) != 2:
            raise ValueError(f"Tọa độ không hợp lệ: {token!r}; dùng dạng x,y")
        try:
            x, y = (float(value) for value in values)
        except ValueError as exc:
            raise ValueError(f"Tọa độ không phải số: {token!r}") from exc
        points.append([x, y])
    validate_polygon(points)
    return [[round(x, 4), round(y, 4)] for x, y in points]


def validate_polygon(points: Sequence[Sequence[float]]) -> None:
    if len(points) < 3:
        raise ValueError("Đa giác cần tối thiểu 3 điểm")
    for index, point in enumerate(points):
        if len(point) != 2 or not np.isfinite(point).all():
            raise ValueError(f"Điểm thứ {index + 1} phải là cặp số hữu hạn")
        if any(float(value) < 0.0 or float(value) > 1.0 for value in point):
            raise ValueError(f"Tọa độ điểm thứ {index + 1} phải nằm trong [0, 1]")


def update_config(config_path: str | Path, mode: str, polygon_norm: Sequence[Sequence[float]]) -> None:
    """Write a capture/monitor polygon or append an ignore polygon to YAML."""
    validate_polygon(polygon_norm)
    path = Path(config_path).expanduser()
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy cấu hình: {path}")
    with path.open("r", encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not isinstance(config.get("camera"), dict):
        raise ValueError("config.yaml cần chứa mapping camera")
    polygon = [[round(float(x), 4), round(float(y), 4)] for x, y in polygon_norm]
    camera: dict[str, Any] = config["camera"]
    if mode == "capture":
        camera["capture_polygon"] = polygon
    elif mode == "ignore":
        ignores = camera.setdefault("ignore_polygons", [])
        if not isinstance(ignores, list):
            raise ValueError("camera.ignore_polygons phải là danh sách")
        ignores.append(polygon)
    elif mode == "monitor":
        security = config.setdefault("security", {})
        if not isinstance(security, dict):
            raise ValueError("security phải là mapping")
        security["monitor_polygon"] = polygon
    else:
        raise ValueError("mode phải là capture, ignore hoặc monitor")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    temporary.replace(path)


def _read_source(source: str) -> np.ndarray:
    source_path = Path(source)
    if source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        image = cv2.imread(source, cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Không đọc được ảnh: {source}")
        return image
    capture_source: str | int = int(source) if source.isdigit() else source
    capture = cv2.VideoCapture(capture_source)
    try:
        if not capture.isOpened():
            raise OSError(f"Không mở được nguồn video/camera: {source}")
        ok, image = capture.read()
        if not ok or image is None:
            raise OSError(f"Không đọc được frame đầu từ: {source}")
        return image
    finally:
        capture.release()


def _draw_editor(image: np.ndarray, points: list[tuple[int, int]], finished: bool, scale: float) -> np.ndarray:
    canvas = image.copy()
    if points:
        for point in points:
            cv2.circle(canvas, point, 5, (0, 255, 255), -1, cv2.LINE_AA)
        if len(points) >= 2:
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], finished, (0, 255, 0), 2, cv2.LINE_AA)
    if scale != 1.0:
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.putText(canvas, "Left click: add | Right click: finish | z: undo | r: reset | s: save | q: quit",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def _interactive(source: str, config_path: Path, mode: str) -> int:
    image = _read_source(source)
    height, width = image.shape[:2]
    scale = min(1.0, 1280.0 / width, 800.0 / height)
    points: list[tuple[int, int]] = []
    finished = False
    window = "edge-alpr-zone-editor"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        nonlocal finished
        if event == cv2.EVENT_LBUTTONDOWN:
            if finished:
                finished = False
            points.append((int(np.clip(round(x / scale), 0, width - 1)), int(np.clip(round(y / scale), 0, height - 1))))
        elif event == cv2.EVENT_RBUTTONDOWN and len(points) >= 3:
            finished = True

    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            cv2.imshow(window, _draw_editor(image, points, finished, scale))
            key = cv2.waitKey(25) & 0xFF
            if key == ord("z") and points:
                points.pop()
                finished = False
            elif key == ord("r"):
                points.clear()
                finished = False
            elif key == ord("s"):
                normalized = [[round(x / width, 4), round(y / height, 4)] for x, y in points]
                try:
                    update_config(config_path, mode, normalized)
                except (OSError, ValueError, yaml.YAMLError) as exc:
                    print(f"draw_zone: {exc}", file=sys.stderr)
                else:
                    print(f"Đã ghi {mode} polygon vào {config_path}")
            elif key in (ord("q"), 27):
                return 0
    finally:
        cv2.destroyWindow(window)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Image, video, RTSP URL, or webcam index (required for GUI mode)")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--mode", choices=("capture", "ignore", "monitor"), default="capture")
    parser.add_argument("--points", help='Example: "0.10,0.45 0.90,0.45 0.95,0.95 0.05,0.95"')
    parser.add_argument("--no-gui", action="store_true", help="Use with --points for headless mode")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.points is not None:
            if not args.no_gui:
                raise ValueError("--points cần đi cùng --no-gui")
            update_config(args.config, args.mode, parse_points(args.points))
            print(f"Đã ghi {args.mode} polygon vào {args.config}")
            return 0
        if args.no_gui:
            raise ValueError("--no-gui cần đi cùng --points")
        if not args.source:
            raise ValueError("Cần truyền --source khi vẽ vùng bằng GUI")
        return _interactive(args.source, args.config, args.mode)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"draw_zone: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
