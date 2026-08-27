from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_intent_qc.dataset import generate_raw_dataset
from voice_intent_qc.model import CharNgramNB, train_and_evaluate
from voice_intent_qc.qc import clean_dataset


def main() -> None:
    raw_path = ROOT / "data/raw/voice_commands.csv"
    clean_path = ROOT / "data/processed/voice_commands_clean.csv"
    qc_path = ROOT / "reports/data_quality_report.json"
    model_path = ROOT / "models/intent_nb.json"
    model_report_path = ROOT / "reports/model_report.json"
    examples_path = ROOT / "reports/prediction_examples.md"

    generate_raw_dataset(raw_path)
    _, qc_report = clean_dataset(raw_path, clean_path)
    qc_path.write_text(json.dumps(qc_report, ensure_ascii=False, indent=2), encoding="utf-8")
    model_report = train_and_evaluate(clean_path, model_path, model_report_path)

    model = CharNgramNB.load(model_path)
    examples = [
        "帮我查一下明天机器学习在哪里上课",
        "宿舍A的空调坏了需要报修",
        "导航到图书馆",
        "给辅导员打电话",
    ]
    lines = ["# Prediction Examples", ""]
    for text in examples:
        pred = model.predict_one(text)
        lines.append(f"- 输入：{text}")
        lines.append(f"  - 意图：{pred['intent']}，置信度：{pred['confidence']}，槽位：{json.dumps(pred['slots'], ensure_ascii=False)}")
    examples_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "raw_rows": qc_report["before"]["row_count"],
        "clean_rows": qc_report["after"]["row_count"],
        "removed_rows": qc_report["removed_rows"],
        "test_accuracy": model_report["test"]["accuracy"],
        "macro_f1": model_report["test"]["macro_f1"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
