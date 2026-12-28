"""Language identification: self-declared `langs` first, langdetect fallback."""
from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger("shipsense")


def _detect(text: str) -> str | None:
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        return detect(text) if len(text.strip()) >= 10 else None
    except Exception:
        return None


def assign_language(df: pd.DataFrame, identify: list[str], fallback: bool = True) -> pd.DataFrame:
    """Adds `lang` (primary language code), `lang_source` (declared|detected|none)
    and `lang_group` (one of `identify` or 'other')."""
    df = df.copy()
    declared = df["langs"].map(lambda l: l[0].split("-")[0].lower() if isinstance(l, list) and l else None)
    lang, src = declared.copy(), pd.Series("declared", index=df.index).where(declared.notna(), None)
    if fallback:
        missing = declared.isna()
        if missing.any():
            log.info("langdetect fallback for %d posts", int(missing.sum()))
            det = df.loc[missing, "text"].fillna("").map(_detect)
            lang.loc[missing] = det
            src.loc[missing] = det.map(lambda x: "detected" if x else None)
    df["lang"] = lang
    df["lang_source"] = src.fillna("none")
    df["lang_group"] = lang.where(lang.isin(identify), "other")
    return df
