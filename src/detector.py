"""Детектор областей этикетки (barcode / exp-date / name / prod-date)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASS_NAMES = ["barcode", "exp-date", "name", "prod-date"]


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    xyxy: tuple   # (x1, y1, x2, y2) в пикселях


class FieldDetector:
    """Тонкая обёртка над ultralytics YOLO."""

    def __init__(self, weights: str = "runs/detect/train/weights/best.pt", conf: float = 0.25):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, image: np.ndarray) -> list[Detection]:
        res = self.model.predict(image, conf=self.conf, verbose=False)[0]
        dets = []
        for box in res.boxes:
            cid = int(box.cls.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            dets.append(
                Detection(
                    cls_id=cid,
                    cls_name=CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid),
                    conf=float(box.conf.item()),
                    xyxy=(int(x1), int(y1), int(x2), int(y2)),
                )
            )
        return dets


def crop(image: np.ndarray, xyxy: tuple, pad: int = 6) -> np.ndarray:
    """Вырезает область с небольшим запасом по краям."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = xyxy
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    return image[y1:y2, x1:x2]
