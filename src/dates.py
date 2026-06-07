"""
Извлечение и нормализация дат из текста, распознанного OCR на упаковках.

Особенности данных (корейский ритейл):
  - форматы: ГГГГ/ММ/ДД, ДД/ММ/ГГ, ГГ.ММ.ДД, ДД.ММ.ГГГГ и т.п.
  - разделители: '.', '/', '-', пробел
  - рядом бывает мусор: коды партий (L21820), время (07:28),
    корейские ключевые слова (유통기한 — срок годности, 까지 — «до»,
    제조 / 제조일자 — дата изготовления), английские BEST BEFORE / EXP / BB.

Модуль не зависит от сторонних библиотек (только стандартная библиотека),
поэтому его легко юнит-тестировать.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

# Ключевые слова, повышающие уверенность, что рядом именно срок годности
EXPIRY_KEYWORDS = [
    "유통기한", "소비기한", "까지",            # корейский
    "best before", "best by", "exp", "expiry", "expiration",
    "use by", "bb", "이내",
]
# Ключевые слова даты изготовления (чтобы НЕ перепутать с exp-date)
PRODUCTION_KEYWORDS = ["제조", "제조일자", "mfg", "manufactured", "prod", "포장일"]

# Триплет из трёх числовых групп с одним из разделителей . / -
#   допускаем 2 или 4 цифры в крайних группах, 1-2 в средней
_TRIPLET = re.compile(
    r"(?<!\d)(\d{2,4})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{2,4})(?!\d)"
)
# Время вида 07:28 — нужно вырезать, чтобы не путалось с датой
_TIME = re.compile(r"\b\d{1,2}\s*:\s*\d{2}(\s*:\s*\d{2})?\b")


@dataclass
class ParsedDate:
    iso: str                 # 'YYYY-MM-DD'
    value: date
    raw: str                 # исходная подстрока
    kind: str                # 'expiry' | 'production' | 'unknown'
    assumption: str          # какое допущение о порядке день/год применено


def _yy_to_yyyy(yy: int) -> int:
    """Двузначный год -> четырёхзначный (окно 2000-2069 / 1970-1999)."""
    return 2000 + yy if yy <= 69 else 1900 + yy


def _try_build(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _interpret(g1: str, g2: str, g3: str, sep: str) -> Optional[tuple[date, str]]:
    """
    Разбирает три группы цифр в дату с учётом неоднозначности.

    Логика:
      - если крайняя группа 4-значная — она и есть год;
      - если все группы 2-значные — неоднозначно (ДД/ММ/ГГ vs ГГ.ММ.ДД).
        Эвристика по данным: точка '.' => корейский ГГ.ММ.ДД;
        '/' или '-' => европейский день-первым ДД/ММ/ГГ.
        Дополнительно: если группа > 31 — это точно год;
        если средняя > 12 — порядок переставляем.
    """
    n1, n2, n3 = int(g1), int(g2), int(g3)

    # Год явно в начале (4 цифры) -> ГГГГ-ММ-ДД
    if len(g1) == 4:
        dt = _try_build(n1, n2, n3)
        if dt:
            return dt, "year-first (4-значный год в начале)"

    # Год явно в конце (4 цифры) -> ДД-ММ-ГГГГ
    if len(g3) == 4:
        dt = _try_build(n3, n2, n1)
        if dt:
            return dt, "day-first (4-значный год в конце)"

    # Все двузначные — разрешаем неоднозначность
    # 1) если какая-то крайняя группа > 31 — она год
    if n1 > 31:
        dt = _try_build(_yy_to_yyyy(n1), n2, n3)
        if dt:
            return dt, "year-first (первая группа > 31)"
    if n3 > 31:
        dt = _try_build(_yy_to_yyyy(n3), n2, n1)
        if dt:
            return dt, "day-first (последняя группа > 31)"

    # 2) эвристика по разделителю
    if sep == ".":
        # корейский стандарт ГГ.ММ.ДД
        order = [("year-first (точка => ГГ.ММ.ДД, корейский формат)", _yy_to_yyyy(n1), n2, n3),
                 ("day-first (запасной)", _yy_to_yyyy(n3), n2, n1)]
    else:
        # '/' или '-' => европейский день-первым ДД/ММ/ГГ
        order = [("day-first (слэш => ДД/ММ/ГГ, европейский формат)", _yy_to_yyyy(n3), n2, n1),
                 ("year-first (запасной)", _yy_to_yyyy(n1), n2, n3)]

    for note, y, m, d in order:
        dt = _try_build(y, m, d)
        if dt:
            return dt, note
    return None


def _classify(context: str) -> str:
    low = context.lower()
    if any(k in low for k in PRODUCTION_KEYWORDS):
        return "production"
    if any(k in low for k in EXPIRY_KEYWORDS):
        return "expiry"
    return "unknown"


def extract_dates(text: str, default_kind: str = "expiry") -> list[ParsedDate]:
    """
    Находит все даты в тексте. Возвращает список ParsedDate, отсортированный
    по правдоподобию (валидные даты с ключевыми словами — выше).

    default_kind задаёт класс по умолчанию, если детектор уже сказал, что это
    область 'exp-date' или 'prod-date'.
    """
    cleaned = _TIME.sub(" ", text)
    results: list[ParsedDate] = []
    for m in _TRIPLET.finditer(cleaned):
        sep = "." if "." in m.group(0) else ("/" if "/" in m.group(0) else "-")
        interpreted = _interpret(m.group(1), m.group(2), m.group(3), sep)
        if not interpreted:
            continue
        dt, assumption = interpreted
        # контекст вокруг находки — для классификации exp/prod
        start, end = max(0, m.start() - 25), min(len(text), m.end() + 25)
        context = text[start:end]
        kind = _classify(context)
        if kind == "unknown":
            kind = default_kind
        results.append(
            ParsedDate(iso=dt.isoformat(), value=dt, raw=m.group(0).strip(),
                       kind=kind, assumption=assumption)
        )

    # сортировка: сначала с явным ключевым словом, затем по дате
    def score(p: ParsedDate) -> tuple:
        has_kw = p.kind in ("expiry", "production")
        return (0 if has_kw else 1, p.value)
    results.sort(key=score)
    return results


def best_expiry(text: str) -> Optional[ParsedDate]:
    """Удобная обёртка: вернуть наиболее вероятный срок годности."""
    found = extract_dates(text, default_kind="expiry")
    expiry = [p for p in found if p.kind == "expiry"]
    pool = expiry or found
    return pool[0] if pool else None


if __name__ == "__main__":
    # Быстрые проверки на реальных строках из датасета
    samples = [
        "Best before: BEST BEFORE 2025/01/28",
        "L21820 07:28 05/08/25",
        "유통기한 : 22.06.30 인천B D 까지",
        "제조일자 2024.03.15",
        "EXP 2026-06-06",
        "노이즈 без даты вообще",
    ]
    for s in samples:
        p = best_expiry(s)
        print(f"{s!r:55} -> {p.iso if p else None}"
              f"  [{p.kind if p else '-'}; {p.assumption if p else '-'}]")
