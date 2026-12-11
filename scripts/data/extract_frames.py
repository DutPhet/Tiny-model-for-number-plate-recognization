"""Extract evenly spaced JPEG frames from source traffic videos."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def select_videos_by_scene(videos: list[Path], max_per_scene: int) -> tuple[list[Path], int]:
    """Choose a deterministic, evenly distributed subset per scene prefix."""
    if max_per_scene < 1:
        raise ValueError("max_per_scene must be positive")
    scenes: dict[str, list[Path]] = defaultdict(list)
    for video in videos:
        scenes[video.stem.rsplit("_", 1)[0]].append(video)
    selected: list[Path] = []
    for scene in sorted(scenes):
        group = sorted(scenes[scene])
        if len(group) <= max_per_scene:
            selected.extend(group)
        elif max_per_scene == 1:
            selected.append(group[len(group) // 2])
        else:
            indices = [round(i * (len(group) - 1) / (max_per_scene - 1)) for i in range(max_per_scene)]
            selected.extend(group[index] for index in dict.fromkeys(indices))
    return selected, len(scenes)


def extract_frames(
    clips_dir: Path,
    output_dir: Path,
    *,
    interval_seconds: float = 2.5,
    max_per_scene: int = 15,
    jpeg_quality: int = 95,
) -> int:
    """Extract frames without deleting existing output files."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be in [1, 100]")
    if not clips_dir.is_dir():
        raise FileNotFoundError(f"Video source directory not found: {clips_dir}")
    videos = sorted(path for path in clips_dir.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES)
    selected, scene_count = select_videos_by_scene(videos, max_per_scene)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    print(f"Selected {len(selected)}/{len(videos)} videos across {scene_count} scenes")
    for video in selected:
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            print(f"[skip] Cannot open video: {video}")
            continue
        fps = capture.get(cv2.CAP_PROP_FPS)
        step = max(1, round((fps if fps > 0 else 25.0) * interval_seconds))
        index = 0
        while True:
            if index % step:
                if not capture.grab():
                    break
                index += 1
                continue
            ok, frame = capture.read()
            if not ok:
                break
            destination = output_dir / f"{video.stem}_f{index:06d}.jpg"
            if destination.exists():
                destination = output_dir / f"{video.stem}_f{index:06d}_{saved:05d}.jpg"
            if cv2.imwrite(str(destination), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                saved += 1
            index += 1
        capture.release()
    print(f"Extracted {saved} frames to {output_dir}")
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips-dir", type=Path, default=ROOT / "data" / "Videos")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--interval-seconds", type=float, default=2.5)
    parser.add_argument("--max-per-scene", type=int, default=15)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    extract_frames(args.clips_dir.expanduser().resolve(), args.output_dir.expanduser().resolve(),
                   interval_seconds=args.interval_seconds, max_per_scene=args.max_per_scene,
                   jpeg_quality=args.jpeg_quality)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
