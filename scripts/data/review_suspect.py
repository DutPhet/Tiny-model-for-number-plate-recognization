import shutil
from pathlib import Path
import cv2
import numpy as np

SUSPECT_ROOT = Path(r"E:\DuAn\Tiny_model_v2\data\CCTV-giao-thong-da-nang\auto_labeled\_suspects")
TRASH_DIR = SUSPECT_ROOT / "_deleted_undo_bin"

# Đổi tên thư mục bên dưới sang thư mục bạn đang duyệt
TARGET_FOLDER = "_suspect_2_sang_3"


def render_viewer_canvas(img, title_text: str):
    h, w = img.shape[:2]
    scale = 380.0 / max(h, 1)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas_w = max(780, new_w + 40)
    canvas_h = new_h + 90
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    cv2.putText(canvas, title_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    cv2.putText(
        canvas,
        "[X] Xoa (Nhan DUNG)  |  [SPACE] Giu lai (Nhan SAI)  |  [Z] Lui & Hoan tac 1 buoc  |  [Q] Thoat",
        (15, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 200, 200),
        1,
    )

    x_offset = (canvas_w - new_w) // 2
    canvas[75 : 75 + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def main():
    folder = SUSPECT_ROOT / TARGET_FOLDER
    if not folder.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {folder}")

    TRASH_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(folder.glob("*.jpg"))
    if not files:
        print("Thư mục trống, không có ảnh nào để duyệt.")
        return

    idx = 0
    deleted_count = 0
    # Lưu mọi thao tác ("delete" hoặc "keep") để Z chỉ lùi đúng 1 ảnh
    history_stack: list[tuple[str, int, Path, Path | None]] = []

    win_name = "Quick Suspect Reviewer"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    while 0 <= idx < len(files):
        cur_file = files[idx]
        if not cur_file.exists():
            idx += 1
            continue

        img = cv2.imread(str(cur_file))
        if img is None:
            idx += 1
            continue

        header = (
            f"{TARGET_FOLDER}  |  Anh: {idx + 1}/{len(files)}  |  "
            f"Da xoa: {deleted_count}  |  Con lai: {len(files) - deleted_count}"
        )
        cv2.imshow(win_name, render_viewer_canvas(img, header))

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), ord("Q"), 27):  # Q hoặc Esc để thoát
            break
        elif key in (ord("x"), ord("X"), 8):  # X hoặc Backspace: xóa 1 ảnh
            trash_path = TRASH_DIR / f"{TARGET_FOLDER}__{cur_file.name}"
            shutil.move(str(cur_file), str(trash_path))
            history_stack.append(("delete", idx, cur_file, trash_path))
            deleted_count += 1
            idx += 1
        elif key in (32, ord("d"), ord("D"), 13):  # Space, D hoặc Enter: giữ lại 1 ảnh
            history_stack.append(("keep", idx, cur_file, None))
            idx += 1
        elif key in (ord("z"), ord("Z")):  # Z: lùi đúng 1 bước (khôi phục nếu bước đó vừa xóa)
            if history_stack:
                action, prev_idx, orig_path, trash_path = history_stack.pop()
                if action == "delete" and trash_path and trash_path.exists():
                    shutil.move(str(trash_path), str(orig_path))
                    deleted_count = max(0, deleted_count - 1)
                idx = prev_idx
        elif key in (ord("a"), ord("A")):  # A: chỉ lùi 1 ảnh để xem lại, không khôi phục file
            idx = max(0, idx - 1)

    cv2.destroyAllWindows()
    print(f"Đã dừng duyệt {TARGET_FOLDER}. Số ảnh còn giữ lại: {len(list(folder.glob('*.jpg')))}")


if __name__ == "__main__":
    main()