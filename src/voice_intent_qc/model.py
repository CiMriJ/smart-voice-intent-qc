from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd

from .text import char_ngrams, extract_slots


def stratified_split(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_parts = []
    valid_parts = []
    test_parts = []
    for _, group in df.sample(frac=1, random_state=seed).groupby("intent"):
        n = len(group)
        train_end = int(n * 0.8)
        valid_end = int(n * 0.9)
        train_parts.append(group.iloc[:train_end])
        valid_parts.append(group.iloc[train_end:valid_end])
        test_parts.append(group.iloc[valid_end:])
    return (
        pd.concat(train_parts).sample(frac=1, random_state=seed).reset_index(drop=True),
        pd.concat(valid_parts).sample(frac=1, random_state=seed).reset_index(drop=True),
        pd.concat(test_parts).sample(frac=1, random_state=seed).reset_index(drop=True),
    )


class CharNgramNB:
    def __init__(self, alpha: float = 1.0, max_features: int = 3500):
        self.alpha = alpha
        self.max_features = max_features
        self.labels: list[str] = []
        self.vocabulary: list[str] = []
        self.class_log_prior: dict[str, float] = {}
        self.feature_log_prob: dict[str, dict[str, float]] = {}
        self.default_log_prob: dict[str, float] = {}

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "CharNgramNB":
        docs = list(texts)
        ys = list(labels)
        vocab_counter: Counter[str] = Counter()
        per_label_counts: dict[str, Counter[str]] = defaultdict(Counter)
        doc_counts: Counter[str] = Counter()

        for text, label in zip(docs, ys, strict=True):
            tokens = char_ngrams(text)
            vocab_counter.update(tokens)
            per_label_counts[label].update(tokens)
            doc_counts[label] += 1

        self.labels = sorted(doc_counts)
        self.vocabulary = [token for token, _ in vocab_counter.most_common(self.max_features)]
        vocab_set = set(self.vocabulary)
        total_docs = sum(doc_counts.values())
        vocab_size = len(self.vocabulary)

        for label in self.labels:
            self.class_log_prior[label] = math.log(doc_counts[label] / total_docs)
            total = sum(per_label_counts[label][token] for token in vocab_set)
            denom = total + self.alpha * vocab_size
            self.default_log_prob[label] = math.log(self.alpha / denom)
            self.feature_log_prob[label] = {
                token: math.log((per_label_counts[label][token] + self.alpha) / denom)
                for token in self.vocabulary
            }
        return self

    def _scores(self, text: str) -> dict[str, float]:
        counts = Counter(token for token in char_ngrams(text) if token in self.vocabulary)
        scores: dict[str, float] = {}
        for label in self.labels:
            score = self.class_log_prior[label]
            probs = self.feature_log_prob[label]
            default = self.default_log_prob[label]
            for token, count in counts.items():
                score += count * probs.get(token, default)
            scores[label] = score
        return scores

    def predict_one(self, text: str) -> dict[str, object]:
        scores = self._scores(text)
        best = max(scores, key=scores.get)
        max_score = max(scores.values())
        exps = {label: math.exp(score - max_score) for label, score in scores.items()}
        total = sum(exps.values())
        confidence = exps[best] / total if total else 0.0
        return {"intent": best, "confidence": round(confidence, 4), "slots": extract_slots(text)}

    def predict(self, texts: Iterable[str]) -> list[str]:
        return [str(self.predict_one(text)["intent"]) for text in texts]

    def to_dict(self) -> dict[str, object]:
        return {
            "alpha": self.alpha,
            "max_features": self.max_features,
            "labels": self.labels,
            "vocabulary": self.vocabulary,
            "class_log_prior": self.class_log_prior,
            "feature_log_prob": self.feature_log_prob,
            "default_log_prob": self.default_log_prob,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "CharNgramNB":
        model = cls(alpha=float(data["alpha"]), max_features=int(data["max_features"]))
        model.labels = list(data["labels"])
        model.vocabulary = list(data["vocabulary"])
        model.class_log_prior = {str(k): float(v) for k, v in dict(data["class_log_prior"]).items()}
        model.feature_log_prob = {
            str(label): {str(k): float(v) for k, v in dict(values).items()}
            for label, values in dict(data["feature_log_prob"]).items()
        }
        model.default_log_prob = {str(k): float(v) for k, v in dict(data["default_log_prob"]).items()}
        return model

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharNgramNB":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def evaluate_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, object]:
    labels = sorted(set(y_true) | set(y_pred))
    rows = []
    for label in labels:
        tp = sum(yt == label and yp == label for yt, yp in zip(y_true, y_pred, strict=True))
        fp = sum(yt != label and yp == label for yt, yp in zip(y_true, y_pred, strict=True))
        fn = sum(yt == label and yp != label for yt, yp in zip(y_true, y_pred, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"label": label, "precision": precision, "recall": recall, "f1": f1, "support": sum(yt == label for yt in y_true)})
    accuracy = sum(yt == yp for yt, yp in zip(y_true, y_pred, strict=True)) / len(y_true)
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(sum(row["f1"] for row in rows) / len(rows), 4),
        "per_label": [{**row, "precision": round(row["precision"], 4), "recall": round(row["recall"], 4), "f1": round(row["f1"], 4)} for row in rows],
    }


def train_and_evaluate(data_path: str | Path, model_path: str | Path, report_path: str | Path) -> dict[str, object]:
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    train_df, valid_df, test_df = stratified_split(df)
    model = CharNgramNB(alpha=0.7, max_features=3200).fit(train_df["text"], train_df["intent"])
    valid_pred = model.predict(valid_df["text"])
    test_pred = model.predict(test_df["text"])
    report = {
        "dataset": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df), "labels": sorted(df["intent"].unique())},
        "validation": evaluate_predictions(valid_df["intent"].tolist(), valid_pred),
        "test": evaluate_predictions(test_df["intent"].tolist(), test_pred),
        "model": {"type": "character n-gram multinomial naive bayes", "max_features": model.max_features, "alpha": model.alpha},
    }
    model.save(model_path)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
