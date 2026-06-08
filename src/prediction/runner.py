# -*- coding: UTF-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import sys

from config import DEGRADATION_DATASETS, PREDICTION_DATASETS, PREDICTION_SCRIPTS


@dataclass
class RunResult:
    algorithm: str
    dataset: str
    returncode: int
    module_name: str


@dataclass
class PredictionRunRequest:
    algorithm: str
    dataset: str
    split: str = "random"
    proposed_features_only: bool = False
    sequence_length: int | None = None
    epochs: int | None = None
    states: int | None = None


def expand_datasets(dataset: str, include_cmapss: bool = True) -> tuple[str, ...]:
    dataset = dataset.lower()
    if dataset == "all":
        return PREDICTION_DATASETS if include_cmapss else DEGRADATION_DATASETS
    return (dataset,)


def run_prediction(request: PredictionRunRequest) -> RunResult:
    algorithm = request.algorithm.lower()
    if algorithm not in PREDICTION_SCRIPTS:
        raise ValueError(f"Unknown prediction algorithm: {request.algorithm}")
    spec = PREDICTION_SCRIPTS[algorithm]

    args = ["--dataset", request.dataset, "--split", request.split]
    if request.proposed_features_only:
        args.append("--proposed-features-only")
    if request.sequence_length is not None and algorithm in {"lstm", "hsmm"}:
        args += ["--sequence-length", str(request.sequence_length)]
    if request.epochs is not None and algorithm == "lstm":
        args += ["--epochs", str(request.epochs)]
    if request.states is not None and algorithm == "hsmm":
        args += ["--states", str(request.states)]

    old_argv = sys.argv[:]
    try:
        sys.argv = [spec.module_name, *args]
        import_module(spec.module_name).main()
        return RunResult(algorithm, request.dataset, 0, spec.module_name)
    except SystemExit as exc:
        code = int(exc.code or 0) if isinstance(exc.code, int) else 1
        return RunResult(algorithm, request.dataset, code, spec.module_name)
    finally:
        sys.argv = old_argv


def run_prediction_many(
    algorithm: str,
    dataset: str = "all",
    include_cmapss: bool = True,
    **kwargs,
) -> list[RunResult]:
    return [
        run_prediction(PredictionRunRequest(algorithm=algorithm, dataset=key, **kwargs))
        for key in expand_datasets(dataset, include_cmapss=include_cmapss)
    ]
