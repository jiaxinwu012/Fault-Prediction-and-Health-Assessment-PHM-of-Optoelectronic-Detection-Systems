# -*- coding: UTF-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_ROOT.parent
SOURCE_SCRIPT_DIR = PROJECT_ROOT
ORIGINAL_PROJECT_ROOT = SOURCE_SCRIPT_DIR.parent.parent
RESULT_ROOT = PROJECT_ROOT / "results"
LOG_DIR = RESULT_ROOT / "logs"
DATASET_ROOT = PROJECT_ROOT / "dataset"


PREDICTION_DATASETS = ("sifuqi", "zhilengji", "sensitivity", "image_quality", "cmapss")
DEGRADATION_DATASETS = ("sifuqi", "zhilengji", "sensitivity", "image_quality")
PREDICTION_ALGORITHMS = ("elm", "svr", "lstm", "hsmm")
ASSESSMENT_ALGORITHMS = ("gmm", "hsmm")


@dataclass(frozen=True)
class ScriptSpec:
    key: str
    script_name: str
    module_name: str
    result_subdir: str
    description: str


PREDICTION_SCRIPTS = {
    "elm": ScriptSpec("elm", "ELM.py", "prediction.elm", "elm_results", "Extreme Learning Machine fault/RUL/HI prediction"),
    "svr": ScriptSpec("svr", "SVR.py", "prediction.svr", "svr_results", "Support Vector Regression fault/RUL/HI prediction"),
    "lstm": ScriptSpec("lstm", "LSTM.py", "prediction.lstm", "lstm_results", "LSTM sequence fault/RUL/HI prediction"),
    "hsmm": ScriptSpec("hsmm", "HSMM.py", "prediction.hsmm", "hsmm_results", "Hidden semi-Markov fault/RUL/HI prediction"),
}

ASSESSMENT_SCRIPTS = {
    "gmm": ScriptSpec("gmm", "GMM.py", "assessment.gmm", "gmm_results", "GMM subsystem and system health assessment"),
    "hsmm": ScriptSpec("hsmm", "HSMM_FD001.py", "assessment.hsmm_health", "hsmm_results", "HSMM subsystem and system health assessment"),
}


def ensure_project_dirs() -> None:
    for path in (RESULT_ROOT, LOG_DIR, RESULT_ROOT / "prediction", RESULT_ROOT / "assessment"):
        path.mkdir(parents=True, exist_ok=True)
