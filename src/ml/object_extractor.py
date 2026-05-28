"""
Извлечение товаров из текста объявления.

Сканирует текст по ключевым словам из каждой подкатегории.
Возвращает все подкатегории, чьи ключевые слова найдены в тексте.
Одно объявление может содержать несколько товаров.
"""
from __future__ import annotations

import re

from .config import KEYWORD_MAP, SUBCATEGORY_TO_CATEGORY

# Предлоги, указывающие что ключевое слово — цель аксессуара, а не продаваемый товар.
# Например: "кобура под пистолет" — пистолет не продаётся; "trigger for Hicapa" — Hicapa тоже.
_ACCESSORY_PREPS = frozenset({
    "под", "для", "к", "от", "на", "по", "через",
    "for",
})

_LAST_WORD_RE = re.compile(r"[а-яёa-zA-Z]+$", re.IGNORECASE)


def _make_pattern(keywords: list[str]) -> re.Pattern:
    # Длинные ключевые слова имеют приоритет — "hk416" раньше "hk"
    sorted_kw = sorted(keywords, key=len, reverse=True)
    alternation = "|".join(re.escape(k.lower()) for k in sorted_kw)
    return re.compile(r"(?<![а-яёa-z0-9])(" + alternation + r")(?![а-яёa-z0-9])", re.IGNORECASE)


_COMPILED: dict[str, re.Pattern] = {
    subcat: _make_pattern(kws) for subcat, kws in KEYWORD_MAP.items()
}


def _preceded_by_prep(text: str, match_start: int) -> bool:
    """Возвращает True если слово перед совпадением является предлогом."""
    before = text[:match_start].rstrip()
    m = _LAST_WORD_RE.search(before)
    return bool(m and m.group().lower() in _ACCESSORY_PREPS)


def extract_objects_from_text(text: str) -> list[dict]:
    """
    Возвращает список найденных товаров:
        {"subcategory": str, "category": str, "confidence": float, "source": "text"}

    Уверенность зависит от длины совпавшего ключевого слова.
    """
    if not text or not text.strip():
        return []

    found: dict[str, float] = {}

    for subcat, pattern in _COMPILED.items():
        good_matches = [
            m.group() for m in pattern.finditer(text)
            if not _preceded_by_prep(text, m.start())
        ]
        if not good_matches:
            continue
        # Длинные ключевые слова дают большую уверенность
        max_len = max(len(m) for m in good_matches)
        confidence = min(0.60 + 0.04 * max_len, 1.0)
        found[subcat] = confidence

    _WEAPON_SUBCATS = {"ak", "HK", "M serias", "mashinegun", "pistol", "rifle", "shutgun"}

    # Если найдено оружие и запчасти одновременно — убираем запчасти.
    # Внутренние детали (мотор, шестерни) в тексте об оружии — это описание, а не отдельный товар.
    if "parts" in found and found.keys() & _WEAPON_SUBCATS:
        del found["parts"]

    return [
        {
            "subcategory": subcat,
            "category": SUBCATEGORY_TO_CATEGORY.get(subcat, "Аксессуары и Запчасти"),
            "confidence": round(conf, 4),
            "source": "text",
        }
        for subcat, conf in found.items()
    ]
