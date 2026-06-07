"""
Сквозной пайплайн: фото упаковки -> {наименование, срок годности, штрихкод}.

Логика:
  1. Детектор находит области barcode / exp-date / name / prod-date.
  2. Штрихкод: сначала pyzbar по всему фото (надёжнее), область детектора —
     как подсказка/запасной вариант.
  3. Наименование: по штрихкоду из Open Food Facts; если не нашлось —
     OCR области 'name' (она размечена редко, поэтому это именно fallback).
  4. Срок годности / дата изготовления: OCR области -> парсер дат.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional

import cv2
import numpy as np

from . import barcode as bc
from . import dates as dt
from . import ocr
from . import product_lookup as pl
from .detector import FieldDetector, crop


@dataclass
class LabelResult:
    barcode: Optional[str] = None
    product_name: Optional[str] = None
    name_source: str = "none"          # 'barcode-db' | 'ocr' | 'none'
    expiry_date: Optional[str] = None  # ISO 'YYYY-MM-DD'
    production_date: Optional[str] = None
    raw_exp_text: Optional[str] = None
    notes: list = field(default_factory=list)

    def as_dict(self):
        return asdict(self)


class LabelPipeline:
    def __init__(self, weights: str, conf: float = 0.25, gpu: bool = True,
                 lookup_product: bool = True):
        self.detector = FieldDetector(weights, conf=conf)
        self.gpu = gpu
        self.lookup_product = lookup_product

    def process(self, image: np.ndarray) -> LabelResult:
        res = LabelResult()
        dets = self.detector.detect(image)

        # --- Штрихкод: весь кадр (pyzbar надёжнее на полном изображении) ---
        try:
            res.barcode = bc.first_barcode(image)
        except RuntimeError as e:
            res.notes.append(str(e))
        # если по всему кадру не нашли — пробуем область детектора
        if not res.barcode:
            for d in dets:
                if d.cls_name == "barcode":
                    found = bc.decode_barcodes(crop(image, d.xyxy, pad=12))
                    if found:
                        res.barcode = found[0].data
                        break

        # --- Наименование ---
        if res.barcode and self.lookup_product:
            prod = pl.lookup(res.barcode)
            if prod.name:
                res.product_name = prod.name
                res.name_source = "barcode-db"
        if not res.product_name:
            for d in dets:
                if d.cls_name == "name":
                    txt = ocr.read_joined(crop(image, d.xyxy), gpu=self.gpu)
                    if txt:
                        res.product_name = txt
                        res.name_source = "ocr"
                        break

        # --- Срок годности и дата изготовления ---
        for d in dets:
            if d.cls_name not in ("exp-date", "prod-date"):
                continue
            kind = "expiry" if d.cls_name == "exp-date" else "production"
            txt = ocr.read_joined(crop(image, d.xyxy), gpu=self.gpu)
            parsed = dt.extract_dates(txt, default_kind=kind)
            if not parsed:
                continue
            p = parsed[0]
            if kind == "expiry" and not res.expiry_date:
                res.expiry_date = p.iso
                res.raw_exp_text = txt
            elif kind == "production" and not res.production_date:
                res.production_date = p.iso

        if res.barcode and res.name_source == "none":
            res.notes.append("Штрихкод не найден в Open Food Facts (типично для "
                             "корейских товаров) — наименование не определено.")
        return res


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img
