# -*- coding: UTF-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from assessment.runner import run_assessment  # noqa: E402
from config import (  # noqa: E402
    ASSESSMENT_ALGORITHMS,
    DEGRADATION_DATASETS,
    PREDICTION_ALGORITHMS,
    PREDICTION_DATASETS,
    RESULT_ROOT as BENCHMARK_RESULT_ROOT,
    ensure_project_dirs,
)
from prediction.runner import run_prediction_many  # noqa: E402


def print_prediction_result(result) -> None:
    status = "OK" if result.returncode == 0 else f"FAILED({result.returncode})"
    print(f"{status}: prediction {result.algorithm} dataset={result.dataset} module={result.module_name}")


def run_prediction_command(args: argparse.Namespace) -> None:
    algorithms = PREDICTION_ALGORITHMS if args.algorithm == "all" else (args.algorithm,)
    failures = []
    for algorithm in algorithms:
        results = run_prediction_many(
            algorithm=algorithm,
            dataset=args.dataset,
            include_cmapss=args.include_cmapss,
            split=args.split,
            proposed_features_only=args.proposed_features_only,
            sequence_length=args.sequence_length,
            epochs=args.epochs,
            states=args.states,
        )
        for result in results:
            print_prediction_result(result)
            if result.returncode != 0:
                failures.append(result)
    if failures:
        raise SystemExit(1)


def run_assessment_command(args: argparse.Namespace) -> None:
    algorithms = ASSESSMENT_ALGORITHMS if args.algorithm == "all" else (args.algorithm,)
    failures = []
    for algorithm in algorithms:
        result = run_assessment(algorithm)
        status = "OK" if result.returncode == 0 else f"FAILED({result.returncode})"
        print(f"{status}: assessment {algorithm} module={result.module_name}")
        if result.returncode != 0:
            failures.append(result)
    if failures:
        raise SystemExit(1)


def prediction_metric_files() -> list[Path]:
    algorithm_roots = {
        "ELM": BENCHMARK_RESULT_ROOT / "prediction" / "elm_results",
        "SVR": BENCHMARK_RESULT_ROOT / "prediction" / "svr_results",
        "LSTM": BENCHMARK_RESULT_ROOT / "prediction" / "lstm_results",
        "HSMM": BENCHMARK_RESULT_ROOT / "prediction" / "hsmm_results",
    }
    files: list[Path] = []
    for prefix, root in algorithm_roots.items():
        if root.exists():
            files.extend(path for path in root.rglob(f"{prefix}_*_metrics.csv") if "_all_" not in path.name)
    return sorted(files)


def assessment_metric_files() -> list[Path]:
    roots = [
        BENCHMARK_RESULT_ROOT / "assessment" / "gmm_results",
        BENCHMARK_RESULT_ROOT / "assessment" / "hsmm_results",
    ]
    names = {
        "gmm_component_metrics.csv",
        "gmm_device_metrics.csv",
        "gmm_indicator_metrics.csv",
        "gmm_system_metrics.csv",
        "hsmm_component_metrics.csv",
        "hsmm_device_metrics.csv",
        "hsmm_indicator_metrics.csv",
        "hsmm_system_metrics.csv",
    }
    files: list[Path] = []
    for root in roots:
        if root.exists():
            files.extend(path for path in root.rglob("*_metrics.csv") if path.name.lower() in names)
    return sorted(files)


def run_summarize_command(args: argparse.Namespace) -> None:
    import pandas as pd

    files: list[Path] = []
    if args.kind in {"prediction", "all"}:
        files.extend(prediction_metric_files())
    if args.kind in {"assessment", "all"}:
        files.extend(assessment_metric_files())

    frames = []
    for path in files:
        try:
            frame = pd.read_csv(path)
        except Exception as exc:
            print(f"SKIP: {path} ({exc})")
            continue
        frame.insert(0, "source_file", str(path))
        frame.insert(1, "source_parent", path.parent.name)
        frames.append(frame)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        summary = pd.concat(frames, ignore_index=True, sort=False)
    else:
        summary = pd.DataFrame(columns=["source_file", "source_parent"])
    summary.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(summary)} metric rows from {len(files)} files to: {output}")


def run_list_command(_: argparse.Namespace) -> None:
    print("Prediction algorithms:", ", ".join(PREDICTION_ALGORITHMS))
    print("Assessment algorithms:", ", ".join(ASSESSMENT_ALGORITHMS))
    print("Prediction datasets:", ", ".join(PREDICTION_DATASETS))
    print("Default all without C-MAPSS:", ", ".join(DEGRADATION_DATASETS))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PHM fault prediction and health assessment benchmark.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prediction = subparsers.add_parser("prediction", help="Run fault/RUL/HI prediction experiments.")
    prediction.add_argument("--algorithm", choices=PREDICTION_ALGORITHMS + ("all",), required=True)
    prediction.add_argument("--dataset", default="all", help="sifuqi / zhilengji / sensitivity / image_quality / cmapss / all")
    prediction.add_argument("--split", default="random", choices=["random", "temporal"])
    prediction.add_argument("--include-cmapss", action="store_true", help="Include C-MAPSS when --dataset all is used.")
    prediction.add_argument("--proposed-features-only", action="store_true")
    prediction.add_argument("--sequence-length", type=int)
    prediction.add_argument("--epochs", type=int)
    prediction.add_argument("--states", type=int)
    prediction.set_defaults(func=run_prediction_command)

    assessment = subparsers.add_parser("assessment", help="Run subsystem/system health assessment experiments.")
    assessment.add_argument("--algorithm", choices=ASSESSMENT_ALGORITHMS + ("all",), default="all")
    assessment.set_defaults(func=run_assessment_command)

    summarize = subparsers.add_parser("summarize", help="Collect metrics CSV files into one summary table.")
    summarize.add_argument("--kind", choices=["prediction", "assessment", "all"], default="all")
    summarize.add_argument("--output", default=str(PROJECT_ROOT / "results" / "summary_metrics.csv"))
    summarize.set_defaults(func=run_summarize_command)

    list_cmd = subparsers.add_parser("list", help="List supported algorithms and datasets.")
    list_cmd.set_defaults(func=run_list_command)
    return parser


def main() -> None:
    ensure_project_dirs()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
