"""Session recognition history. Only owned crop copies cross the writer queue."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
from queue import Full, Queue
import re
from threading import Lock, Thread
from uuid import uuid4

import cv2

from demo.engine import DemoFrameOutput, _crop_bounds
from edge_alpr.plate.rules import normalize_plate_text


@dataclass
class _Capture:
    key: str
    quality: float
    last_seen: float
    plate: str


@dataclass
class _PendingCapture:
    record: dict
    quality: float
    last_seen: float
    plate: str
    primary: tuple
    detail: tuple | None


def _context_box(box):
    if box is None:
        return None
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return x1 - w, y1 - 3 * h, x2 + w, y2 + h


def _snapshot(frame, box, padding, private_boxes):
    bounds = _crop_bounds(frame, box, padding)
    if bounds is None:
        return None
    x, y, r, b = bounds
    masks = [(max(x, l)-x, max(y, t)-y, min(r, right)-x, min(b, bottom)-y)
             for l, t, right, bottom in private_boxes if l < r and t < b and right > x and bottom > y]
    return frame[y:b, x:r].copy(), masks


def _redact(image, boxes):
    for x, y, r, b in boxes:
        kernel = max(15, int(min(r - x, b - y) * 0.25) | 1)
        image[y:b, x:r] = cv2.GaussianBlur(image[y:b, x:r], (kernel, kernel), 0)
    return image


class CaptureHistory:
    def __init__(self, directory: Path, limit: int = 200):
        self.directory = directory
        self._remove_orphan_jpegs()
        self.limit = limit
        self._records = OrderedDict()
        self._seen: set[int] = set()
        self._by_track: dict[int, _Capture] = {}
        self._by_plate: dict[str, _Capture] = {}
        self._pending_by_track: dict[int, _PendingCapture] = {}
        self._scope = None
        self._epoch = 0
        self._lock = Lock()
        self._jobs = Queue(maxsize=limit)
        self._thread = None
        self._closed = False
        self.revision = 0

    def _remove_orphan_jpegs(self) -> None:
        """Remove this capture store's JPEGs left behind by an older process."""
        if not self.directory.is_dir():
            return
        for path in self.directory.glob("*.jpg"):
            if not re.fullmatch(r"[0-9a-f]{32}-(?:primary|detail)\.jpg", path.name):
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logging.exception("Không thể dọn ảnh chụp cũ %s", path)

    def observe(self, scope, frame, output: DemoFrameOutput) -> None:
        """Save locked results and retain the best traffic crop until track exit."""
        with self._lock:
            if self._closed:
                return
            if scope != self._scope:
                self._scope = scope
                self._seen.clear()
                self._by_track.clear()
                self._by_plate.clear()
                self._pending_by_track.clear()
            ts = output.timestamp_sec
            self._by_plate = {p: event for p, event in self._by_plate.items() if 0 <= ts - event.last_seen <= 8}
            private_boxes = None
            if output.mode == "traffic":
                active_ids = {int(vehicle.track_id) for vehicle in output.vehicles}
                for item in output.vehicles:
                    track_id = int(item.track_id)
                    if item.is_locked:
                        self._pending_by_track.pop(track_id, None)
                        continue
                    clean = normalize_plate_text(item.plate_text or "")
                    if bool(getattr(item, "provisional_ready", False)) and clean:
                        quality = float(getattr(item, "provisional_score", 0.0))
                        previous_pending = self._pending_by_track.get(track_id)
                        if previous_pending is None or quality > previous_pending.quality:
                            if private_boxes is None:
                                private_boxes = (
                                    [bounds for vehicle in output.vehicles
                                     if (bounds := _crop_bounds(
                                         frame,
                                         vehicle.observed_plate_box_xyxy or vehicle.plate_box_xyxy,
                                         0,
                                     ))]
                                    if output.blur_plates_active else []
                                )
                            vehicle_image = _snapshot(
                                frame, item.vehicle_box_xyxy, 0.10, private_boxes
                            )
                            plate_image = _snapshot(
                                frame,
                                item.observed_plate_box_xyxy or item.plate_box_xyxy,
                                0.15,
                                private_boxes,
                            )
                            if vehicle_image is not None:
                                capture_id = uuid4().hex
                                record = dict(
                                    item.to_json_dict(),
                                    capture_id=capture_id,
                                    track_id=track_id,
                                    mode=output.mode,
                                    timestamp_sec=output.timestamp_sec,
                                    recorded_at=datetime.now(timezone.utc).isoformat(),
                                    primary_image_url=f"/api/captures/{capture_id}-primary.jpg",
                                    detail_image_url=(
                                        f"/api/captures/{capture_id}-detail.jpg"
                                        if plate_image is not None else None
                                    ),
                                )
                                self._pending_by_track[track_id] = _PendingCapture(
                                    record=record,
                                    quality=quality,
                                    last_seen=ts,
                                    plate=clean,
                                    primary=vehicle_image,
                                    detail=plate_image,
                                )
                    pending = self._pending_by_track.get(track_id)
                    if pending is not None:
                        pending.last_seen = ts

                for track_id, pending in list(self._pending_by_track.items()):
                    if track_id in active_ids:
                        continue
                    if ts - pending.last_seen < 0.6:
                        continue
                    if self._enqueue_pending_capture(scope, track_id, pending, ts):
                        self._pending_by_track.pop(track_id, None)
            else:
                self._pending_by_track.clear()

            for item in output.vehicles:
                track_id = item.track_id
                if not item.is_locked:
                    continue
                tiled = output.mode == "traffic_fullframe"
                clean = normalize_plate_text(item.plate_text or "")
                quality = item.snapshot_score if tiled else None
                previous = self._by_plate.get(clean) or self._by_track.get(track_id)
                if previous:
                    self._seen.add(track_id)
                    self._by_track[track_id] = previous
                    previous.last_seen = ts
                    if clean and clean == previous.plate:
                        self._by_plate[clean] = previous
                    if quality is None or quality < previous.quality + max(0.08, 0.15 * previous.quality):
                        continue
                elif track_id in self._seen:
                    continue
                if private_boxes is None:
                    private_boxes = ([bounds for v in output.vehicles
                                      if (bounds := _crop_bounds(frame, v.observed_plate_box_xyxy or v.plate_box_xyxy, 0))]
                                     if output.blur_plates_active else [])
                observed = item.observed_plate_box_xyxy or item.plate_box_xyxy
                context = item.vehicle_box_xyxy or (_context_box(observed) if tiled else None)
                vehicle = _snapshot(frame, context, 0.10, private_boxes)
                # Crop the same observed plate that M3 read. The smoothed display
                # box can trail a fast motorcycle by several plate widths.
                plate = _snapshot(frame, item.observed_plate_box_xyxy or item.plate_box_xyxy,
                                  0.20 if tiled else 0.15, private_boxes)
                primary, detail = (plate, vehicle) if tiled else (vehicle, plate)
                if primary is None:
                    continue
                capture_id = previous.key if previous else uuid4().hex
                image_id = uuid4().hex if previous else capture_id
                record = dict(item.to_json_dict(), capture_id=capture_id, track_id=track_id,
                              mode=output.mode, timestamp_sec=output.timestamp_sec,
                              recorded_at=datetime.now(timezone.utc).isoformat(),
                              primary_image_url=f"/api/captures/{image_id}-primary.jpg",
                              detail_image_url=f"/api/captures/{image_id}-detail.jpg" if detail is not None else None)
                if self._thread is None:
                    self._thread = Thread(target=self._write_loop, name="demo-capture-writer", daemon=True)
                    self._thread.start()
                if self._jobs.full():
                    continue  # Keep committed jobs and retry this track on its next observation.
                self._jobs.put_nowait((self._epoch, scope, record, primary, detail))
                self._seen.add(track_id)
                event = previous or _Capture(capture_id, 0.0, ts, clean)
                if event.plate != clean and self._by_plate.get(event.plate) is event:
                    del self._by_plate[event.plate]
                event.plate = clean
                event.quality = quality or 0.0
                self._by_track[track_id] = event
                if clean:
                    self._by_plate[clean] = event

    def _enqueue_pending_capture(
        self, scope, track_id: int, pending: _PendingCapture, ts: float
    ) -> bool:
        """Commit the best provisional crop after the vehicle exits the frame."""
        if pending.plate in self._by_plate or track_id in self._seen:
            return True
        if self._jobs.full():
            return False
        if self._thread is None:
            self._thread = Thread(target=self._write_loop, name="demo-capture-writer", daemon=True)
            self._thread.start()
        try:
            self._jobs.put_nowait((self._epoch, scope, pending.record, pending.primary, pending.detail))
        except Full:
            return False
        self._seen.add(track_id)
        event = _Capture(pending.record["capture_id"], pending.quality, ts, pending.plate)
        self._by_track[track_id] = event
        self._by_plate[pending.plate] = event
        return True

    def _remove_files(self, capture_id):
        for role in ("primary", "detail"):
            path = self.directory / f"{capture_id}-{role}.jpg"
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logging.exception("Không thể xóa ảnh chụp %s", path)

    def _write_loop(self):
        # Keep the disk-order index bounded for captures written in this session.
        disk_order = None
        while True:
            job = self._jobs.get()
            try:
                if job is None:
                    return
                epoch, scope, record, primary, detail = job
                key = record["capture_id"]
                image_id = Path(record["primary_image_url"]).name.split("-")[0]
                with self._lock:
                    if epoch != self._epoch:
                        continue
                self.directory.mkdir(parents=True, exist_ok=True)
                if disk_order is None:
                    files = sorted((p for p in self.directory.glob("*-primary.jpg")
                                    if re.fullmatch(r"[0-9a-f]{32}-primary\.jpg", p.name)),
                                   key=lambda p: p.stat().st_mtime_ns)
                    disk_order = OrderedDict.fromkeys(p.name.split("-")[0] for p in files)
                for role, image in (("primary", primary), ("detail", detail)):
                    if image is not None:
                        ok, data = cv2.imencode(".jpg", _redact(*image), [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if not ok:
                            raise OSError("JPEG encoding failed")
                        (self.directory / f"{image_id}-{role}.jpg").write_bytes(data.tobytes())
                with self._lock:
                    stale = epoch != self._epoch
                    expired = []
                    if not stale:
                        prior = self._records.pop(key, None)
                        if prior:
                            old_id = Path(prior["primary_image_url"]).name.split("-")[0]
                            disk_order.pop(old_id, None)
                            expired.append(old_id)
                        self._records[key] = record
                        self.revision += 1
                        disk_order[image_id] = key
                    while len(disk_order) > self.limit:
                        old, old_key = disk_order.popitem(last=False)
                        self._records.pop(old_key, None)
                        expired.append(old)
                for old in ([image_id] if stale else expired):
                    self._remove_files(old)
            except (OSError, cv2.error):
                logging.exception("Không thể ghi ảnh chụp demo")
                self._remove_files(image_id)
                with self._lock:
                    if scope == self._scope and epoch == self._epoch and key not in self._records:
                        self._seen.discard(record["track_id"])
                        for tid, event in list(self._by_track.items()):
                            if event.key == key:
                                self._seen.discard(tid)
                                del self._by_track[tid]
                                if self._by_plate.get(event.plate) is event:
                                    del self._by_plate[event.plate]
            finally:
                self._jobs.task_done()

    def snapshot(self):
        with self._lock:
            return {"revision": self.revision, "records": list(reversed(self._records.values()))}

    def get(self, key):
        with self._lock:
            return self._records.get(key)

    def image_path(self, filename):
        match = re.fullmatch(r"[0-9a-f]{32}-(primary|detail)\.jpg", filename)
        if match:
            url = f"/api/captures/{filename}"
            with self._lock:
                exists = any(row[f"{match[1]}_image_url"] == url for row in self._records.values())
            if exists:
                return self.directory / filename
        return None

    def clear(self):
        with self._lock:
            self._epoch += 1
            keys = [Path(row["primary_image_url"]).name.split("-")[0] for row in self._records.values()]
            self._records.clear()
            self._seen.clear()
            self._by_track.clear()
            self._by_plate.clear()
            self._pending_by_track.clear()
            self.revision += 1
        for key in keys:
            self._remove_files(key)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pending_by_track.clear()
            worker = self._thread
        if worker is not None:
            self._jobs.put(None)
            worker.join()
