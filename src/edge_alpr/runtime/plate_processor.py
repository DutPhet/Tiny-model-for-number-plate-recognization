"""Batched M2 → unwrap → M3 processing used by the asynchronous plate worker."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from edge_alpr.contracts import ModelMeta
from edge_alpr.detect.plate import PlateDetector
from edge_alpr.detect.vehicle import _model_color, _normalized_chw
from edge_alpr.plate.ocr import PlateOcrRecognizer
from edge_alpr.plate.ocr_preprocess import ocr_preprocess
from edge_alpr.plate.rules import normalize_plate_text, validate_vn_plate
from edge_alpr.types import PlateObservation, RoiJob

logger = logging.getLogger(__name__)


def _no_plate(job: RoiJob, timing: dict[str, float], reason: str = "no_plate") -> PlateObservation:
    return PlateObservation(
        track_id=job.track_id,
        ts=job.ts,
        plate_box_xyxy=None,
        plate_box_rel=None,
        plate_det_conf=None,
        plate_layout=None,
        raw_text=None,
        clean=None,
        ocr_conf_mean=None,
        ocr_conf_min=None,
        sharpness=None,
        rejected_reason=reason,
        timing_ms=timing,
    )


class PlateProcessor:
    """Run a batch of ROI jobs through independently owned M2 and M3 engines."""

    def __init__(
        self,
        m2_detector: PlateDetector,
        m3_backend: Any,
        m3_meta: ModelMeta,
        cfg: dict[str, Any],
        plate_rules: dict[str, Any],
    ) -> None:
        self.m2_detector = m2_detector
        self.m3_backend = m3_backend
        self.m3_meta = m3_meta
        self.cfg = cfg
        self.plate_rules = plate_rules
        m3_cfg = cfg.get("m3", {})
        voting_cfg = cfg.get("ocr_voting", {})
        charset = m3_meta.charset or ""
        if len(charset) != 31:
            raise ValueError("m3_ocr charset phải có đúng 31 ký tự theo hợp đồng")
        self.recognizer = PlateOcrRecognizer(
            charset=charset,
            decoder=str(m3_cfg.get("decoder", "greedy")),
            beam_width=int(m3_cfg.get("beam", 5)),
            is_valid_fn=lambda text: validate_vn_plate(text, plate_rules) is None,
        )
        self.min_ocr_conf = float(voting_cfg.get("min_ocr_conf_mean", 0.50))
        self.min_sharpness = float(voting_cfg.get("min_sharpness", 35.0))
        rec_shape = m3_meta.ocr["rec_image_shape"] if m3_meta.ocr else [3, 48, 224]
        self.rec_image_hw = (int(rec_shape[-2]), int(rec_shape[-1]))
        if int(rec_shape[0]) != 3 or self.rec_image_hw[0] != 48 or self.rec_image_hw[1] not in {224, 256}:
            raise ValueError(f"m3_ocr rec_image_shape phải là (3, 48, 224|256), nhận {rec_shape}")
        input_hw = (int(m3_meta.input["shape"][-2]), int(m3_meta.input["shape"][-1]))
        if input_hw != self.rec_image_hw:
            raise ValueError(f"m3_ocr input shape {input_hw} lệch rec_image_shape {self.rec_image_hw}")

    def warmup(self, n: int) -> None:
        """Warm up the dedicated M2 and M3 backends before capture begins."""
        if n < 0:
            raise ValueError("Số khung warmup không được âm")
        self.m2_detector.backend.warmup(n)
        self.m3_backend.warmup(n)

    def close(self) -> None:
        """Release M3 resources; M2/M1 ownership is held by the runtime bundle."""
        self.m3_backend.close()

    def release_cache(self) -> None:
        """Delegate optional accelerator cache release for the CLI OOM retry."""
        for backend in (self.m2_detector.backend, self.m3_backend):
            release = getattr(backend, "release_cache", None)
            if callable(release):
                release()

    def process_batch(self, jobs: list[RoiJob]) -> list[PlateObservation]:
        """Process jobs in order, isolating an invalid ROI or OCR failure to its item."""
        if not jobs:
            return []
        max_batch = max(1, int(self.cfg.get("priority", {}).get("k", len(jobs))))
        if len(jobs) > max_batch:
            combined: list[PlateObservation] = []
            for start in range(0, len(jobs), max_batch):
                combined.extend(self._process_chunk(jobs[start:start + max_batch]))
            return combined
        return self._process_chunk(jobs)

    def _process_chunk(self, jobs: list[RoiJob]) -> list[PlateObservation]:
        if not jobs:
            return []
        batch_started = time.perf_counter()
        observations: list[PlateObservation | None] = [None] * len(jobs)
        stage = {"m2": 0.0, "unwrap": 0.0, "m3": 0.0}
        detected: list[dict[str, Any] | None] = []

        t0 = time.perf_counter()
        try:
            detected = self.m2_detector.detect_batch(
                [job.roi_bgr for job in jobs],
                roi_origins=[job.roi_origin for job in jobs],
                vehicle_boxes_xyxy=[job.vehicle_box_xyxy for job in jobs],
                vehicle_y2_raw=[job.vehicle_y2_raw for job in jobs],
            )
            if len(detected) != len(jobs):
                raise RuntimeError("M2 trả số kết quả khác số ROI")
        except Exception:
            logger.exception("M2 thất bại trên batch ROI")
            detected = []
            for job in jobs:
                try:
                    one = self.m2_detector.detect_batch(
                        [job.roi_bgr], roi_origins=[job.roi_origin],
                        vehicle_boxes_xyxy=[job.vehicle_box_xyxy],
                        vehicle_y2_raw=[job.vehicle_y2_raw],
                    )
                    detected.append(one[0] if len(one) == 1 else None)
                except Exception:
                    logger.exception("Bỏ ROI M2 lỗi track_id=%s", job.track_id)
                    detected.append(None)
        stage["m2"] = (time.perf_counter() - t0) * 1000.0

        crops: list[np.ndarray] = []
        crop_indices: list[int] = []
        for index, (job, result) in enumerate(zip(jobs, detected)):
            if result is None:
                observations[index] = _no_plate(job, {"queue_wait": 0.0, **stage, "worker_total": stage["m2"]})
                continue
            reason = result.get("rejected_reason")
            if reason in {"no_plate", "center_outside_vehicle"}:
                observations[index] = _no_plate(
                    job, {"queue_wait": 0.0, **stage, "worker_total": stage["m2"]}, str(reason)
                )
                continue
            crop = result.get("plate_crop")
            if crop is None or getattr(crop, "size", 0) == 0:
                observations[index] = PlateObservation(
                    track_id=job.track_id, ts=job.ts,
                    plate_box_xyxy=result.get("plate_box_xyxy"),
                    plate_box_rel=result.get("plate_box_rel"),
                    plate_det_conf=result.get("plate_det_conf"),
                    plate_layout=result.get("plate_layout"), raw_text=None, clean=None,
                    ocr_conf_mean=None, ocr_conf_min=None, sharpness=result.get("sharpness"),
                    rejected_reason=str(reason or "quality_gate"),
                    timing_ms={"queue_wait": 0.0, **stage, "worker_total": stage["m2"]},
                )
                continue
            crops.append(crop)
            crop_indices.append(index)

        prepared: list[np.ndarray] = []
        t0 = time.perf_counter()
        m3_cfg = self.cfg.get("m3", {})
        for index in crop_indices:
            result = detected[index]
            assert result is not None
            try:
                image = ocr_preprocess(
                    result["plate_crop"], result["plate_layout"],
                    rec_image_hw=self.rec_image_hw,
                    split_band=tuple(m3_cfg.get("split_band", (0.40, 0.62))),
                    split_overlap_px=int(m3_cfg.get("split_overlap_px", 2)),
                )
                image = _model_color(image, self.m3_meta)
                prepared.append(_normalized_chw(image, self.m3_meta))
            except Exception:
                logger.exception("M3 preprocessing thất bại cho track_id=%s", jobs[index].track_id)
                prepared.append(np.zeros((3, *self.rec_image_hw), dtype=np.float32))
                result["_preprocess_failed"] = True
        stage["unwrap"] = (time.perf_counter() - t0) * 1000.0

        decoded: list[tuple[str, float, float]] = []
        decode_failed: set[int] = set()
        if prepared:
            t0 = time.perf_counter()
            try:
                batch = np.ascontiguousarray(np.stack(prepared, axis=0))
                raw = self.m3_backend.run(batch)
                decoded = self.recognizer.decode(raw, self.m3_meta.output["layout"])
                if len(decoded) != len(prepared):
                    raise RuntimeError("M3 trả số chuỗi khác số crop")
            except Exception:
                logger.exception("M3 inference/decode thất bại trên batch ROI")
                decoded = []
                for crop_pos, tensor in enumerate(prepared):
                    try:
                        raw_one = self.m3_backend.run(np.ascontiguousarray(tensor[None, ...]))
                        one = self.recognizer.decode(raw_one, self.m3_meta.output["layout"])
                        if len(one) != 1:
                            raise RuntimeError("M3 không trả đúng một kết quả khi retry ROI")
                        decoded.append(one[0])
                    except Exception:
                        logger.exception("Bỏ ROI M3 lỗi track_id=%s", jobs[crop_indices[crop_pos]].track_id)
                        decoded.append(("", 0.0, 0.0))
                        decode_failed.add(crop_pos)
            stage["m3"] = (time.perf_counter() - t0) * 1000.0

        worker_total = stage["m2"] + stage["unwrap"] + stage["m3"]
        for crop_pos, index in enumerate(crop_indices):
            job = jobs[index]
            result = detected[index]
            assert result is not None
            raw_text, conf_mean, conf_min = decoded[crop_pos]
            clean = normalize_plate_text(raw_text)
            reason = result.get("rejected_reason")
            if result.get("_preprocess_failed") or crop_pos in decode_failed:
                reason = "quality_gate"
            elif reason is None:
                if conf_mean < self.min_ocr_conf or (result.get("sharpness") is not None and result["sharpness"] < self.min_sharpness):
                    reason = "quality_gate"
                else:
                    reason = validate_vn_plate(clean, self.plate_rules)
            observations[index] = PlateObservation(
                track_id=job.track_id,
                ts=job.ts,
                plate_box_xyxy=result.get("plate_box_xyxy"),
                plate_box_rel=result.get("plate_box_rel"),
                plate_det_conf=result.get("plate_det_conf"),
                plate_layout=result.get("plate_layout"),
                raw_text=raw_text,
                clean=clean,
                ocr_conf_mean=float(conf_mean),
                ocr_conf_min=float(conf_min),
                sharpness=result.get("sharpness"),
                rejected_reason=reason,
                timing_ms={"queue_wait": 0.0, **stage, "worker_total": worker_total},
            )

        output = [
            item if item is not None else _no_plate(
                job,
                {"queue_wait": 0.0, **stage,
                 "worker_total": stage["m2"] + stage["unwrap"] + stage["m3"]},
            )
            for job, item in zip(jobs, observations)
        ]
        worker_total = max(
            stage["m2"] + stage["unwrap"] + stage["m3"],
            (time.perf_counter() - batch_started) * 1000.0,
        )
        for observation in output:
            observation.timing_ms["worker_total"] = worker_total
        return output
