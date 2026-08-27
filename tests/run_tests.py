from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_intent_qc.dataset import generate_raw_dataset
from voice_intent_qc.model import CharNgramNB, train_and_evaluate
from voice_intent_qc.qc import clean_dataset
from voice_intent_qc.text import extract_slots, normalize_text


def test_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw = tmp_path / "raw.csv"
        clean = tmp_path / "clean.csv"
        model = tmp_path / "model.json"
        report = tmp_path / "report.json"
        df = generate_raw_dataset(raw, rows_per_intent=12, seed=7)
        cleaned, qc_report = clean_dataset(raw, clean)
        model_report = train_and_evaluate(clean, model, report)
        clf = CharNgramNB.load(model)
        pred = clf.predict_one("宿舍A的空调坏了需要报修")
        assert len(df) > len(cleaned)
        assert qc_report["after"]["quality_score"] >= qc_report["before"]["quality_score"]
        assert model_report["test"]["accuracy"] >= 0.80
        assert pred["intent"] == "repair_report"
        assert pred["slots"].get("repair_item") == "空调"


def test_text_helpers() -> None:
    assert normalize_text("  你好，打开空调！ ") == "你好 打开空调"
    slots = extract_slots("明天下午帮我关闭实验楼的投影仪")
    assert slots["time"] == "明天"
    assert slots["location"] == "实验楼"
    assert slots["device"] == "投影仪"
    assert slots["action"] == "close"


if __name__ == "__main__":
    test_text_helpers()
    test_pipeline()
    print("all tests passed")
