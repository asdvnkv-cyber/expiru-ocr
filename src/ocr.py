"""Обёртка над EasyOCR для корейского + латиницы.

EasyOCR умеет грузить корейский и английский одной моделью (['ko','en']),
что идеально для смешанных корейских упаковок.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_READER = None  # ленивая инициализация (модель тяжёлая)


def get_reader(langs=("ko", "en"), gpu: bool = True):
    global _READER
    if _READER is None:
        import easyocr
        _READER = easyocr.Reader(list(langs), gpu=gpu)
    return _READER


@dataclass
class OcrLine:
    text: str
    conf: float
    bbox: list  # 4 точки


def _enhance(img: np.ndarray) -> np.ndarray:
    """Лёгкий препроцессинг: серый + CLAHE. Улучшает чтение мелкого текста
    срока годности на бликующих упаковках."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def read_text(image: np.ndarray, enhance: bool = True, gpu: bool = True) -> list[OcrLine]:
    """Распознаёт текст на изображении (BGR ndarray) -> список строк."""
    reader = get_reader(gpu=gpu)
    src = _enhance(image) if enhance else image
    raw = reader.readtext(src, detail=1, paragraph=False)
    out = []
    for bbox, text, conf in raw:
        if text and text.strip():
            out.append(OcrLine(text=text.strip(), conf=float(conf), bbox=bbox))
    return out


def read_joined(image: np.ndarray, **kw) -> str:
    """Весь распознанный текст одной строкой (для парсера дат)."""
    return " ".join(l.text for l in read_text(image, **kw))
