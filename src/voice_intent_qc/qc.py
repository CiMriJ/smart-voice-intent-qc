from __future__ import annotations

from pathlib import Path

import pandas as pd

from .dataset import INTENTS
from .text import normalize_text


def run_quality_checks(df: pd.DataFrame) -> dict[str, object]:
    work = df.copy()
    work["text_norm"] = work["text"].map(normalize_text)
    known = set(INTENTS)
    label_counts = work["intent"].fillna("").value_counts().to_dict()
    non_empty_counts = [count for label, count in label_counts.items() if label in known]
    imbalance_ratio = round(max(non_empty_counts) / min(non_empty_counts), 3) if non_empty_counts else None

    unknown_mask = ~work["intent"].fillna("").isin(known | {""})
    issues = {
        "duplicate_text_rows": int(work.duplicated("text_norm").sum()),
        "missing_text_rows": int((work["text_norm"] == "").sum()),
        "missing_intent_rows": int(work["intent"].fillna("").eq("").sum()),
        "unknown_intent_rows": int(unknown_mask.sum()),
        "too_short_rows": int(work["text_norm"].str.len().between(1, 2).sum()),
    }
    score = 100
    score -= min(30, issues["duplicate_text_rows"])
    score -= 10 * issues["missing_text_rows"]
    score -= 10 * issues["missing_intent_rows"]
    score -= 8 * issues["unknown_intent_rows"]
    score -= 3 * issues["too_short_rows"]
    if imbalance_ratio and imbalance_ratio > 1.5:
        score -= 8

    return {
        "row_count": int(len(work)),
        "valid_intents": sorted(known),
        "label_distribution": label_counts,
        "imbalance_ratio": imbalance_ratio,
        "issues": issues,
        "quality_score": max(min(score, 100), 0),
    }


def clean_dataset(raw_path: str | Path, output_path: str | Path) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(raw_path, encoding="utf-8-sig")
    before = run_quality_checks(df)
    df["text"] = df["text"].map(normalize_text)
    known = set(INTENTS)
    cleaned = df[
        (df["text"] != "")
        & (df["text"].str.len() > 2)
        & (df["intent"].fillna("").isin(known))
    ].drop_duplicates(subset=["text", "intent"])
    cleaned = cleaned.reset_index(drop=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")
    after = run_quality_checks(cleaned)
    report = {"before": before, "after": after, "removed_rows": int(len(df) - len(cleaned))}
    return cleaned, report
