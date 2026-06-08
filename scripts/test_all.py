# -*- coding: UTF-8 -*-
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config import ASSESSMENT_ALGORITHMS, DATASET_ROOT, PREDICTION_ALGORITHMS, PREDICTION_DATASETS  # noqa: E402


REQUIRED_DATASET_DIRS = {
    "sifuqi": DATASET_ROOT / "sifuqi",
    "zhilengji": DATASET_ROOT / "zhilengji",
    "sensitivity": DATASET_ROOT / "sensitivity",
    "image_quality": DATASET_ROOT / "image_quality",
    "cmapss": DATASET_ROOT / "cmapss",
}

IMPORT_TARGETS = [
    "config",
    "prediction.elm",
    "prediction.svr",
    "prediction.hsmm",
    "assessment.common",
    "assessment.gmm",
    "assessment.hsmm_health",
]


def pass_line(message: str) -> None:
    print(f"[OK] {message}")


def fail_line(message: str) -> None:
    print(f"[FAIL] {message}")


def check_datasets() -> int:
    failures = 0
    for name, path in REQUIRED_DATASET_DIRS.items():
        if not path.exists():
            fail_line(f"dataset missing: {name} -> {path}")
            failures += 1
            continue
        file_count = sum(1 for item in path.rglob("*") if item.is_file())
        if file_count == 0:
            fail_line(f"dataset empty: {name} -> {path}")
            failures += 1
        else:
            pass_line(f"dataset {name}: {file_count} files")
    return failures


def check_imports(include_lstm: bool) -> int:
    failures = 0
    targets = list(IMPORT_TARGETS)
    if include_lstm:
        targets.append("prediction.lstm")
    for module_name in targets:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            fail_line(f"import {module_name}: {exc}")
            failures += 1
        else:
            pass_line(f"import {module_name}")
    if not include_lstm:
        print("[SKIP] import prediction.lstm; use --include-lstm-import to include TensorFlow import check")
    return failures


def check_cli_help() -> int:
    commands = [
        [sys.executable, "scripts/run.py", "--help"],
        [sys.executable, "scripts/run.py", "list"],
        [sys.executable, "scripts/run.py", "prediction", "--help"],
        [sys.executable, "scripts/run.py", "assessment", "--help"],
        [sys.executable, "scripts/run.py", "summarize", "--help"],
    ]
    failures = 0
    for command in commands:
        result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True)
        label = " ".join(command[1:])
        if result.returncode != 0:
            fail_line(f"cli {label}: {result.stderr.strip() or result.stdout.strip()}")
            failures += 1
        else:
            pass_line(f"cli {label}")
    return failures


def run_full(args: argparse.Namespace) -> int:
    command = [
        sys.executable,
        "scripts/run.py",
        "prediction",
        "--algorithm",
        "all",
        "--dataset",
        "all",
    ]
    if args.include_cmapss:
        command.append("--include-cmapss")
    if args.proposed_features_only:
        command.append("--proposed-features-only")
    if args.lstm_epochs is not None:
        command.extend(["--epochs", str(args.lstm_epochs)])

    print("[RUN]", " ".join(command[1:]))
    pred = subprocess.run(command, cwd=PROJECT_ROOT)
    if pred.returncode != 0:
        return pred.returncode

    command = [sys.executable, "scripts/run.py", "assessment", "--algorithm", "all"]
    print("[RUN]", " ".join(command[1:]))
    assess = subprocess.run(command, cwd=PROJECT_ROOT)
    if assess.returncode != 0:
        return assess.returncode

    command = [sys.executable, "scripts/run.py", "summarize", "--kind", "all"]
    print("[RUN]", " ".join(command[1:]))
    summary = subprocess.run(command, cwd=PROJECT_ROOT)
    return summary.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test the benchmark structure, imports, CLI, and optionally run all experiments.")
    parser.add_argument("--include-lstm-import", action="store_true", help="Also import prediction.lstm, which loads TensorFlow.")
    parser.add_argument("--full", action="store_true", help="Run all prediction and assessment experiments after quick checks.")
    parser.add_argument("--include-cmapss", action="store_true", help="Include C-MAPSS in --full prediction runs.")
    parser.add_argument("--proposed-features-only", action="store_true", help="Pass through to --full prediction runs.")
    parser.add_argument("--lstm-epochs", type=int, help="Override LSTM epochs during --full runs.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    failures = 0
    failures += check_datasets()
    failures += check_imports(include_lstm=args.include_lstm_import)
    failures += check_cli_help()

    if failures:
        raise SystemExit(1)
    pass_line("quick checks completed")

    if args.full:
        code = run_full(args)
        raise SystemExit(code)

    print("Use --full to run all prediction and assessment experiments.")


if __name__ == "__main__":
    main()
