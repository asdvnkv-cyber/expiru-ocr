"""Чтение штрихкодов (EAN-13 / EAN-8 / UPC) через pyzbar."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

try:
    from pyzbar import pyzbar
    _HAS_ZBAR = True
except Exception:  # pyzbar требует системную libzbar0
    _HAS_ZBAR = False


@dataclass
class BarcodeResult:
    data: str            # цифры штрихкода
    type: str            # 'EAN13', 'UPCA', ...
    bbox: tuple          # (x, y, w, h) в пикселях


def _preprocess_variants(img: np.ndarray):
    """Возвращает несколько вариантов изображения — повышает шанс декодирования
    смазанных/бликующих штрихкодов."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    yield gray
    # повышение контраста
    yield cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    # бинаризация Оцу
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield otsu
    # увеличение в 2x — помогает мелким кодам
    yield cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def decode_barcodes(image: np.ndarray) -> list[BarcodeResult]:
    """Находит и декодирует все штрихкоды на изображении (BGR ndarray)."""
    if not _HAS_ZBAR:
        raise RuntimeError(
            "pyzbar недоступен — установите системную libzbar0 "
            "(apt-get install -y libzbar0)."
        )
    seen: set[str] = set()
    results: list[BarcodeResult] = []
    for variant in _preprocess_variants(image):
        for b in pyzbar.decode(variant):
            data = b.data.decode("utf-8", errors="ignore")
            if data and data not in seen:
                seen.add(data)
                results.append(
                    BarcodeResult(
                        data=data,
                        type=b.type,
                        bbox=(b.rect.left, b.rect.top, b.rect.width, b.rect.height),
                    )
                )
        if results:           # нашли на первом удачном варианте — выходим
            break
    return results


def first_barcode(image: np.ndarray) -> Optional[str]:
    res = decode_barcodes(image)
    return res[0].data if res else None
