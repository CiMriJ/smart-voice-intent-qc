from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import generate_raw_dataset
from .model import CharNgramNB, train_and_evaluate
from .qc import clean_dataset, run_quality_checks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chinese voice intent recognition and data quality toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_generate = sub.add_parser("generate", help="Generate a reproducible sample dataset")
    p_generate.add_argument("--out", default="data/raw/voice_commands.csv")
    p_generate.add_argument("--rows-per-intent", type=int, default=180)

    p_qc = sub.add_parser("qc", help="Clean data and write QC report")
    p_qc.add_argument("--raw", default="data/raw/voice_commands.csv")
    p_qc.add_argument("--clean", default="data/processed/voice_commands_clean.csv")
    p_qc.add_argument("--report", default="reports/data_quality_report.json")

    p_train = sub.add_parser("train", help="Train and evaluate the intent model")
    p_train.add_argument("--data", default="data/processed/voice_commands_clean.csv")
    p_train.add_argument("--model", default="models/intent_nb.json")
    p_train.add_argument("--report", default="reports/model_report.json")

    p_predict = sub.add_parser("predict", help="Predict one utterance")
    p_predict.add_argument("text")
    p_predict.add_argument("--model", default="models/intent_nb.json")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        df = generate_raw_dataset(args.out, rows_per_intent=args.rows_per_intent)
        print(json.dumps({"rows": len(df), "path": args.out}, ensure_ascii=False))
    elif args.command == "qc":
        cleaned, report = clean_dataset(args.raw, args.clean)
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"clean_rows": len(cleaned), "quality_score": report["after"]["quality_score"], "report": args.report}, ensure_ascii=False))
    elif args.command == "train":
        report = train_and_evaluate(args.data, args.model, args.report)
        print(json.dumps({"test_accuracy": report["test"]["accuracy"], "macro_f1": report["test"]["macro_f1"], "report": args.report}, ensure_ascii=False))
    elif args.command == "predict":
        model = CharNgramNB.load(args.model)
        print(json.dumps(model.predict_one(args.text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
