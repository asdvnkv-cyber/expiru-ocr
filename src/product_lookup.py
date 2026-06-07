"""Поиск наименования товара по штрихкоду.

Основной источник — Open Food Facts (открытая база, без ключа). Покрытие
корейских товаров неполное, поэтому функция честно возвращает None, если
товар не найден — в этом случае пайплайн использует OCR области 'name'
как запасной вариант.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import requests

OFF_URL = "https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
TIMEOUT = 6


@dataclass
class Product:
    barcode: str
    name: Optional[str]
    brand: Optional[str]
    source: str          # 'openfoodfacts' | 'none'


def lookup(barcode: str) -> Product:
    try:
        r = requests.get(
            OFF_URL.format(barcode=barcode),
            params={"fields": "product_name,product_name_en,brands"},
            timeout=TIMEOUT,
            headers={"User-Agent": "expiry-ocr-coursework/1.0"},
        )
        if r.status_code == 200:
            data = r.json()
            if data.get("status") == 1:
                p = data.get("product", {})
                name = p.get("product_name") or p.get("product_name_en")
                return Product(
                    barcode=barcode,
                    name=name or None,
                    brand=p.get("brands") or None,
                    source="openfoodfacts",
                )
    except requests.RequestException:
        pass
    return Product(barcode=barcode, name=None, brand=None, source="none")
