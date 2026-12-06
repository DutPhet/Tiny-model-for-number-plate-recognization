import shutil
from collections import defaultdict
from pathlib import Path
import cv2

CLIPS_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\Videos")
OUTPUT_DIR = CLIPS_DIR.parent / "frames"

# Công thức ước tính: 7 cảnh x 15 clip x 48 ảnh ≈ 5.040 ảnh
MAX_VIDEOS_PER_SCENE = 15  # Tăng/giảm số này nếu muốn nhiều/ít ảnh hơn
INTERVAL_SECONDS = 2.5     # 2.5s/ảnh (~48 ảnh/clip 2 phút)
JPEG_QUALITY = 95
CLEAR_OLD_FRAMES = True


def select_videos_by_scene(videos: list[Path], max_per_scene: int) -> tuple[list[Path], int]:
    scenes: dict[str, list[Path]] = defaultdict(list)
    for vid in videos:
        scene_id = vid.stem.rsplit("_", 1)[0]
        scenes[scene_id].append(vid)

    selected_videos: list[Path] = []
    for scene_id in sorted(scenes.keys()):
        scene_vids = sorted(scenes[scene_id])
        if len(scene_vids) <= max_per_scene:
            selected_videos.extend(scene_vids)
        else:
            indices = [
                round(i * (len(scene_vids) - 1) / (max_per_scene - 1))
                for i in range(max_per_scene)
            ]
            selected_videos.extend(scene_vids[idx] for idx in dict.fromkeys(indices))

    return selected_videos, len(scenes)


def extract_frames():
    if not CLIPS_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {CLIPS_DIR}")

    if CLEAR_OLD_FRAMES and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_videos = sorted(
        p for p in CLIPS_DIR.iterdir()
        if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    )
    if not all_videos:
        print("Không tìm thấy file video nào trong thư mục clips.")
        return

    videos, num_scenes = select_videos_by_scene(all_videos, MAX_VIDEOS_PER_SCENE)
    print(f"Tìm thấy {num_scenes} cảnh -> Đã chọn {len(videos)}/{len(all_videos)} clip (~{len(videos) * 48} ảnh dự kiến).\n")

    total_saved = 0
    for vid_idx, video_path in enumerate(videos, start=1):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[Bỏ qua] Không mở được video: {video_path.name}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_step = max(1, int(round(fps * INTERVAL_SECONDS)))

        frame_idx = 0
        saved_in_clip = 0
        while True:
            if frame_idx % frame_step == 0:
                ret, frame = cap.read()
                if not ret:
                    break
                out_name = f"{video_path.stem}_f{frame_idx:06d}.jpg"
                cv2.imwrite(
                    str(OUTPUT_DIR / out_name),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                saved_in_clip += 1
                total_saved += 1
            else:
                if not cap.grab():
                    break

            frame_idx += 1

        cap.release()
        if vid_idx % 10 == 0 or vid_idx == len(videos):
            print(f"Đã xử lý {vid_idx}/{len(videos)} clip (tổng {total_saved} ảnh)...")

    print(f"\nHoàn tất! Đã xuất {total_saved} ảnh vào:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    extract_frames()