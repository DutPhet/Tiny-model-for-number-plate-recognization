"""Wrapper YOLO (Ultralytics) dung chung cho Module 1 (xe) va Module 2 (bien so)."""
import numpy as np
import torch


class YoloDetector:
    """
    Ultralytics tu letterbox + chuan hoa + NMS + scale box ve anh goc, nen box tra ve da o he toa do
    cua anh dau vao (khong can nhan lai W/in_w). Nhan 0-indexed (khop nhan luc train).
    Ho tro .pt / .onnx / .engine / openvino... (chon theo duoi file).
    """

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.25, iou: float = 0.5,
                 device=None, half: bool = True, max_det: int = 30):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.half = bool(half and str(self.device).startswith("cuda"))
        self.imgsz, self.conf, self.iou, self.max_det = imgsz, conf, iou, max_det
        self.model = YOLO(self.weights)
        self.names = getattr(self.model, "names", {0: "obj"})

    def predict(self, frame_bgr: np.ndarray, conf: float = None):
        if frame_bgr is None or frame_bgr.size == 0:
            return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64))
        r = self.model.predict(
            frame_bgr, imgsz=self.imgsz, conf=self.conf if conf is None else conf, iou=self.iou,
            device=self.device, half=self.half, max_det=self.max_det, verbose=False,
        )[0]
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = r.boxes.conf.cpu().numpy().astype(np.float32)
        labels = r.boxes.cls.cpu().numpy().astype(np.int64)
        return boxes, scores, labels

    def warmup(self, shape=(480, 640, 3), n: int = 2):
        dummy = np.zeros(shape, dtype=np.uint8)
        for _ in range(n):
            self.predict(dummy)
