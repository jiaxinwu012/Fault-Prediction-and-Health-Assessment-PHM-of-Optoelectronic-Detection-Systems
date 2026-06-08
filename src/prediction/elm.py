# -*- coding: UTF-8 -*-
from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from config import DATASET_ROOT, RESULT_ROOT as BENCHMARK_RESULT_ROOT, SOURCE_SCRIPT_DIR


warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# One-click configuration
# ============================================================
DATASET_NAME = "sifuqi"  # sifuqi / zhilengji / sensitivity / image_quality / cmapss / all
SPLIT_MODE = "random"  # random / temporal
TEST_SIZE = 0.2
RANDOM_STATE = 42
PROPOSED_FEATURES_ONLY = False

CMAPSS_SUBSET = "FD001"
CMAPSS_MAX_RUL = 125
FAULT_RUL_THRESHOLD = 30
HEALTH_FAULT_THRESHOLD = 0.7

FUTURE_STEPS = (1, 3, 5)  # Future prediction steps for RUL and HI. Not "H1"; HI means health index.
MAX_CLASSIFICATION_ROWS = 60000
MAX_REGRESSION_ROWS = 60000

HIDDEN_CANDIDATES = (256, 512, 1024)
ACTIVATION_CANDIDATES = ("sigmoid", "tanh", "relu")
REGULARIZATION_CANDIDATES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
REGRESSOR_ENSEMBLE_SEEDS = (RANDOM_STATE, RANDOM_STATE + 17, RANDOM_STATE + 43)
LOW_VARIANCE_THRESHOLD = 1e-4
ROLLING_WINDOW = 5
ROLLING_FEATURE_LIMIT = 8
SERVO_SEQUENCE_LENGTH = 600
SERVO_MAX_LIFE_HOURS = 3500.0
SERVO_FAILURE_HI_THRESHOLD = 0.2
SERVO_WARNING_HI_THRESHOLD = 0.7
COOLER_RUL_FAILURE_HI_THRESHOLD = 0.2
COOLER_WARNING_HI_THRESHOLD = 0.35

CRITICAL_FEATURE_COLUMNS = {
    "image_quality": {
        "bad_pixel_rate",
        "random_bad_pixel_rate",
        "cluster_bad_pixel_rate",
        "row_col_defect_rate",
    },
}

PROPOSED_FEATURE_COLUMNS = {
    "zhilengji": (
        "T_stable_K",
        "t_cool_hours",
        "sigma_T_K",
    ),
    "sensitivity": (
        "avg_detectivity",
        "NETD_mK",
    ),
    "image_quality": (
        "MTF50",
        "MTF_Nyquist",
        "mtf_quality",
        "response_nonuniformity",
        "PRNU",
        "DSNU",
        "FPN_index",
        "stripe_noise_index",
        "bad_pixel_rate",
        "random_bad_pixel_rate",
        "cluster_bad_pixel_rate",
        "row_col_defect_rate",
    ),
    "sifuqi": (
        "azimuth_error",
        "pitch_error",
    ),
}

DATA_VIS_MAX_COLUMNS = 6
DATA_VIS_TIME_BINS = 80

DENSE_DEMO_FILES = {
    "sensitivity": "sensitivity_degradation_dense_single_unit.csv",
    "image_quality": "image_quality_degradation_dense_single_unit.csv",
}

FAILURE_THRESHOLD_RULES = {
    "sifuqi": (
        ("azimuth_error", "abs_ge", 2.0),
        ("pitch_error", "abs_ge", 2.0),
    ),
    "zhilengji": (
        ("HI", "le", COOLER_RUL_FAILURE_HI_THRESHOLD),
    ),
    "sensitivity": (
        ("health_index", "le", HEALTH_FAULT_THRESHOLD),
    ),
    "image_quality": (
        ("health_index", "le", HEALTH_FAULT_THRESHOLD),
    ),
}

COOLER_HI_COMPONENTS = {
    "T_stable_K": {"fail": 82.0, "weight": 0.35},
    "t_cool_hours": {"fail": 1.0, "weight": 0.40},
    "sigma_T_K": {"fail": 2.0, "weight": 0.25},
}


SCRIPT_DIR = SOURCE_SCRIPT_DIR
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_ROOT = PROJECT_ROOT / "光电探测项目仿真数据集"
LOCAL_DATA_ROOT = DATASET_ROOT
RESULT_ROOT = BENCHMARK_RESULT_ROOT / "prediction" / "elm_results"


@dataclass
class DatasetConfig:
    key: str
    display_name: str
    aliases: tuple[str, ...]
    root: Path
    time_col: str
    group_col: str
    description: str
    health_col: str | None = None


DATASET_CONFIGS: dict[str, DatasetConfig] = {
    "sifuqi": DatasetConfig(
        key="sifuqi",
        display_name="指标级：伺服跟踪",
        aliases=("sifuqi", "servo", "伺服机", "伺服控制"),
        root=LOCAL_DATA_ROOT / "sifuqi",
        time_col="timestamp",
        group_col="sequence_id",
        description="二自由度伺服控制系统控制精度退化仿真数据。",
        health_col="HI",
    ),
    "zhilengji": DatasetConfig(
        key="zhilengji",
        display_name="指标级：温控性能",
        aliases=("zhilengji", "cooler", "制冷机", "温控"),
        root=LOCAL_DATA_ROOT / "zhilengji",
        time_col="work_cycle",
        group_col="group_id",
        description="斯特林制冷机稳态温度、制冷时间和温度波动退化数据。",
        health_col="HI",
    ),
    "sensitivity": DatasetConfig(
        key="sensitivity",
        display_name="指标级：灵敏度",
        aliases=("sensitivity", "灵敏度", "灵敏度下降"),
        root=LOCAL_DATA_ROOT / "sensitivity",
        time_col="day",
        group_col="unit",
        description="探测器输出电压信号对温差敏感性下降数据。",
        health_col="health_index",
    ),
    "image_quality": DatasetConfig(
        key="image_quality",
        display_name="指标级：成像质量",
        aliases=("image_quality", "image", "图像质量", "图像质量下降"),
        root=LOCAL_DATA_ROOT / "image_quality",
        time_col="day",
        group_col="unit",
        description="最终图像空间结构清晰性、均匀性、完整性下降数据。",
        health_col="health_index",
    ),
    "cmapss": DatasetConfig(
        key="cmapss",
        display_name="C-MAPSS发动机退化",
        aliases=("cmapss", "CMAPSS", "FD001", "FD002", "FD003", "FD004"),
        root=LOCAL_DATA_ROOT / "cmapss",
        time_col="cycle",
        group_col="engine_id",
        description="NASA C-MAPSS turbofan engine degradation benchmark.",
        health_col="HI",
    ),
}


TARGET_COLUMNS = {
    "label",
    "unit",
    "fault_label",
    "fault_name",
    "binary_label",
    "binary_label_name",
    "domain_label",
    "severity_level",
    "fault_mode",
    "degradation_level",
    "source_file",
    "source_dataset",
    "sequence_index",
    "RUL",
    "HI",
    "life_hours",
    "operating_hours",
    "operating_hours_dt",
    "RUL_ratio",
    "servo_degradation_index",
    "servo_observed_degradation",
    "servo_life_degradation",
    "servo_failure_hour",
    "cooler_degradation_index",
    "health_index",
    "image_quality_health",
    "sensitivity_health",
    "physical_degradation_index",
    "max_cycle",
    "life_ratio",
    "final_RUL",
}


class ELMBase:
    def __init__(self, n_hidden=256, activation="sigmoid", regularization=1e-2, random_state=42):
        self.n_hidden = int(n_hidden)
        self.activation = activation
        self.regularization = float(regularization)
        self.random_state = int(random_state)
        self.input_weights: np.ndarray | None = None
        self.biases: np.ndarray | None = None
        self.output_weights: np.ndarray | None = None

    def _activation(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        if self.activation == "tanh":
            return np.tanh(x)
        if self.activation == "relu":
            return np.maximum(x, 0.0)
        raise ValueError(f"Unsupported activation: {self.activation}")

    def _hidden(self, x: np.ndarray) -> np.ndarray:
        if self.input_weights is None or self.biases is None:
            raise RuntimeError("ELM has not been fitted.")
        return self._activation(x @ self.input_weights + self.biases)

    def _init_hidden(self, n_features: int) -> None:
        rng = np.random.default_rng(self.random_state)
        self.input_weights = rng.standard_normal(size=(n_features, self.n_hidden))
        self.biases = rng.standard_normal(size=self.n_hidden)

    def _solve_output(self, h: np.ndarray, y: np.ndarray) -> None:
        if self.regularization <= 0:
            self.output_weights = np.linalg.pinv(h) @ y
            return
        left = h.T @ h + self.regularization * np.eye(h.shape[1])
        right = h.T @ y
        self.output_weights = np.linalg.solve(left, right)


class ELMClassifier(ELMBase):
    def __init__(self, n_hidden=256, activation="sigmoid", regularization=1e-2, random_state=42):
        super().__init__(n_hidden, activation, regularization, random_state)
        self.classes_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ELMClassifier":
        self._init_hidden(x.shape[1])
        self.classes_ = np.unique(y)
        class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        y_onehot = np.zeros((len(y), len(self.classes_)))
        for row, label in enumerate(y):
            y_onehot[row, class_to_index[label]] = 1.0
        self._solve_output(self._hidden(x), y_onehot)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.output_weights is None or self.classes_ is None:
            raise RuntimeError("ELM classifier has not been fitted.")
        scores = self._hidden(x) @ self.output_weights
        return self.classes_[np.argmax(scores, axis=1)]


class ELMRegressor(ELMBase):
    def fit(self, x: np.ndarray, y: np.ndarray) -> "ELMRegressor":
        y2d = y.reshape(-1, 1) if y.ndim == 1 else y
        self._init_hidden(x.shape[1])
        self._solve_output(self._hidden(x), y2d)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.output_weights is None:
            raise RuntimeError("ELM regressor has not been fitted.")
        y = self._hidden(x) @ self.output_weights
        return y.ravel() if y.shape[1] == 1 else y


class ScaledEnsembleELMRegressor:
    def __init__(self, n_hidden=512, activation="sigmoid", regularization=1e-2, seeds=REGRESSOR_ENSEMBLE_SEEDS):
        self.n_hidden = int(n_hidden)
        self.activation = activation
        self.regularization = float(regularization)
        self.seeds = tuple(int(seed) for seed in seeds)
        self.models: list[ELMRegressor] = []
        self.y_min: np.ndarray | None = None
        self.y_scale: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ScaledEnsembleELMRegressor":
        y2d = y.reshape(-1, 1) if y.ndim == 1 else np.asarray(y, dtype=float)
        self.y_min = np.nanmin(y2d, axis=0)
        y_max = np.nanmax(y2d, axis=0)
        self.y_scale = np.where(np.abs(y_max - self.y_min) < 1e-12, 1.0, y_max - self.y_min)
        y_scaled = (y2d - self.y_min) / self.y_scale
        self.models = [
            ELMRegressor(self.n_hidden, self.activation, self.regularization, seed).fit(x, y_scaled)
            for seed in self.seeds
        ]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not self.models or self.y_min is None or self.y_scale is None:
            raise RuntimeError("Scaled ensemble ELM regressor has not been fitted.")
        preds = []
        for model in self.models:
            pred = model.predict(x)
            if pred.ndim == 1:
                pred = pred.reshape(-1, 1)
            preds.append(pred)
        y_scaled = np.mean(preds, axis=0)
        y = y_scaled * self.y_scale + self.y_min
        return y.ravel() if y.shape[1] == 1 else y


class TabularPreprocessor:
    def __init__(self, proposed_features_only: bool = False):
        self.scaler = MinMaxScaler()
        self.feature_columns: list[str] = []
        self.fill_values: pd.Series | None = None
        self.proposed_features_only = proposed_features_only

    def build_features(self, df: pd.DataFrame, config: DatasetConfig) -> pd.DataFrame:
        data = df.copy()
        data = data.replace([np.inf, -np.inf], np.nan)
        critical_features = CRITICAL_FEATURE_COLUMNS.get(config.key, set())
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            data[col] = data[col].interpolate(limit_direction="both")

        if config.time_col in data.columns and not self.proposed_features_only:
            if config.group_col in data.columns:
                min_t = data.groupby(config.group_col)[config.time_col].transform("min")
                max_t = data.groupby(config.group_col)[config.time_col].transform("max")
            else:
                min_t = data[config.time_col].min()
                max_t = data[config.time_col].max()
            denom = (max_t - min_t).replace(0, np.nan) if hasattr(max_t, "replace") else max_t - min_t
            data[f"{config.time_col}_ratio"] = ((data[config.time_col] - min_t) / denom).fillna(0.0)

        if config.group_col in data.columns and config.time_col in data.columns and not self.proposed_features_only:
            data = data.sort_values([config.group_col, config.time_col]).reset_index(drop=True)
            roll_candidates = [
                col for col in data.select_dtypes(include=[np.number]).columns
                if col not in TARGET_COLUMNS and col not in {config.time_col, config.group_col}
            ][:ROLLING_FEATURE_LIMIT]
            for col in roll_candidates:
                grouped = data.groupby(config.group_col)[col]
                data[f"{col}_rolling_mean"] = grouped.transform(lambda s: s.rolling(ROLLING_WINDOW, min_periods=1).mean())
                data[f"{col}_rolling_std"] = grouped.transform(lambda s: s.rolling(ROLLING_WINDOW, min_periods=1).std()).fillna(0.0)

        feature_columns = [
            col for col in data.select_dtypes(include=[np.number, "bool"]).columns
            if col not in TARGET_COLUMNS
        ]
        if config.group_col in feature_columns:
            feature_columns.remove(config.group_col)

        if self.proposed_features_only:
            proposed_columns = [col for col in PROPOSED_FEATURE_COLUMNS.get(config.key, ()) if col in data.columns]
            if not proposed_columns:
                raise ValueError(f"No proposed feature column mapping is available for dataset: {config.key}")
            self.feature_columns = proposed_columns
            return data[self.feature_columns].astype(float)

        variances = data[feature_columns].var(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        self.feature_columns = [
            col for col in feature_columns
            if (
                col == config.time_col
                or col in critical_features
                or any(col.startswith(f"{base}_rolling_") for base in critical_features)
                or variances.get(col, 0.0) >= LOW_VARIANCE_THRESHOLD
            )
        ]
        if not self.feature_columns:
            raise ValueError("No usable numeric feature columns were found.")
        return data[self.feature_columns].astype(float)

    def fit_transform(self, x: pd.DataFrame) -> np.ndarray:
        self.fill_values = x.median(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        x = x.replace([np.inf, -np.inf], np.nan).fillna(self.fill_values)
        return self.scaler.fit_transform(x)

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        if self.fill_values is None:
            raise RuntimeError("Preprocessor has not been fitted.")
        x = x.replace([np.inf, -np.inf], np.nan).fillna(self.fill_values)
        return self.scaler.transform(x)


def resolve_dataset(name: str) -> str:
    if name.lower() == "all":
        return "all"
    for key, cfg in DATASET_CONFIGS.items():
        aliases = {item.lower() for item in cfg.aliases} | {key.lower()}
        if name.lower() in aliases:
            return key
    raise ValueError(f"Unknown dataset: {name}. Use sifuqi, zhilengji, sensitivity, image_quality, cmapss, or all.")


def cmapss_subset_from_name(name: str) -> str:
    upper = name.upper()
    return upper if upper in {"FD001", "FD002", "FD003", "FD004"} else CMAPSS_SUBSET


def apply_failure_rule(series: pd.Series, op: str, threshold: float) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if op == "ge":
        return values >= threshold
    if op == "le":
        return values <= threshold
    if op == "abs_ge":
        return values.abs() >= threshold
    if op == "abs_le":
        return values.abs() <= threshold
    raise ValueError(f"Unsupported failure threshold operator: {op}")


def threshold_failure_mask(data: pd.DataFrame, dataset_key: str) -> pd.Series:
    mask = pd.Series(False, index=data.index)
    for col, op, threshold in FAILURE_THRESHOLD_RULES.get(dataset_key, ()):
        if col not in data.columns:
            continue
        mask = mask | apply_failure_rule(data[col], op, threshold).fillna(False)
    return mask.astype(bool)


def compute_threshold_rul(data: pd.DataFrame, config: DatasetConfig) -> tuple[pd.Series, pd.Series, dict]:
    if config.time_col not in data.columns:
        raise ValueError(f"{config.key} requires time column {config.time_col!r} for threshold RUL.")
    group_col = config.group_col if config.group_col in data.columns else "_single_group"
    work = data.copy()
    if group_col == "_single_group":
        work[group_col] = 0
    work["_failure_mask"] = threshold_failure_mask(work, config.key)
    rul = pd.Series(0.0, index=work.index)
    fault = pd.Series(0, index=work.index, dtype=int)
    failed_groups = 0
    censored_groups = 0
    first_failure_times: list[float] = []

    for _, group in work.sort_values([group_col, config.time_col]).groupby(group_col, sort=False):
        times = pd.to_numeric(group[config.time_col], errors="coerce").astype(float)
        valid_times = times.dropna()
        if valid_times.empty:
            continue
        max_time = float(valid_times.max())
        failed_rows = group.loc[group["_failure_mask"] & times.notna()]
        if failed_rows.empty:
            censored_groups += 1
            group_rul = (max_time - times).clip(lower=0.0)
            group_fault = pd.Series(0, index=group.index, dtype=int)
        else:
            failed_groups += 1
            failure_time = float(pd.to_numeric(failed_rows[config.time_col], errors="coerce").min())
            first_failure_times.append(failure_time)
            group_rul = (failure_time - times).clip(lower=0.0)
            group_fault = (times >= failure_time).astype(int)
        rul.loc[group.index] = group_rul.fillna(0.0)
        fault.loc[group.index] = group_fault.fillna(0).astype(int)

    meta = {
        "rul_definition": "Threshold RUL = first cycle/time at which a configured failure threshold is reached - current cycle/time; non-failed groups are right-censored at the last observed cycle/time.",
        "failure_threshold_rules": [
            {"column": col, "operator": op, "threshold": threshold}
            for col, op, threshold in FAILURE_THRESHOLD_RULES.get(config.key, ())
        ],
        "failed_groups": failed_groups,
        "censored_groups": censored_groups,
        "first_failure_time_min": min(first_failure_times) if first_failure_times else None,
        "first_failure_time_max": max(first_failure_times) if first_failure_times else None,
    }
    return rul.astype(float), fault.astype(int), meta


def compute_cooler_health_index(data: pd.DataFrame) -> tuple[pd.Series, pd.Series, dict]:
    work = data.sort_values(["group_id", "work_cycle"]).copy()
    degradation = pd.Series(0.0, index=work.index)
    component_meta = {}

    for col, spec in COOLER_HI_COMPONENTS.items():
        if col not in work.columns:
            continue
        values = pd.to_numeric(work[col], errors="coerce")
        start = values.groupby(work["group_id"]).transform("first")
        fail = float(spec["fail"])
        denom = (fail - start).replace(0, np.nan)
        component = ((values - start) / denom).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        component = component.clip(0.0, 1.5)
        work[f"{col}_degradation"] = component
        degradation = degradation.add(float(spec["weight"]) * component, fill_value=0.0)
        component_meta[col] = {"failure_value": fail, "weight": float(spec["weight"])}

    degradation = degradation.clip(0.0, 1.5)
    hi = (1.0 - degradation).clip(0.0, 1.0)
    meta = {
        "hi_definition": "HI = 1 - weighted normalized degradation of T_stable_K, t_cool_hours and sigma_T_K.",
        "cooler_hi_components": component_meta,
        "cooler_rul_failure_threshold": f"RUL terminal failure when HI <= {COOLER_RUL_FAILURE_HI_THRESHOLD}.",
        "cooler_warning_threshold": f"fault warning label when HI <= {COOLER_WARNING_HI_THRESHOLD}.",
    }
    return hi.reindex(data.index).astype(float), degradation.reindex(data.index).astype(float), meta


def load_dataset(dataset_key: str, requested_name: str) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, dict]:
    if dataset_key == "sifuqi":
        return load_sifuqi(DATASET_CONFIGS[dataset_key])
    if dataset_key == "zhilengji":
        return load_zhilengji(DATASET_CONFIGS[dataset_key])
    if dataset_key == "sensitivity":
        return load_domain_csv(DATASET_CONFIGS[dataset_key], "sensitivity_degradation_client_large.csv")
    if dataset_key == "image_quality":
        return load_domain_csv(DATASET_CONFIGS[dataset_key], "image_quality_degradation_client_large.csv")
    if dataset_key == "cmapss":
        return load_cmapss(DATASET_CONFIGS[dataset_key], cmapss_subset_from_name(requested_name))
    raise ValueError(dataset_key)


def load_sifuqi(config: DatasetConfig):
    files = {
        "normal": ("servo_normal.csv", 0.0, 600.0),
        "mild": ("servo_mild.csv", 600.0, 1800.0),
        "moderate": ("servo_moderate.csv", 1800.0, 3000.0),
        "severe": ("servo_severe.csv", 3000.0, SERVO_MAX_LIFE_HOURS),
    }
    frames = []
    for level, (filename, start_hours, end_hours) in files.items():
        path = config.root / filename
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        df["degradation_level"] = level
        df["source_file"] = filename
        sequence_index = np.arange(len(df)) // SERVO_SEQUENCE_LENGTH
        df["sequence_index"] = sequence_index.astype(int)
        df["sequence_id"] = [f"{level}_{int(idx):03d}" for idx in sequence_index]
        if "timestamp" in df.columns and df["timestamp"].max() > df["timestamp"].min():
            time_ratio = (df["timestamp"] - df["timestamp"].min()) / (df["timestamp"].max() - df["timestamp"].min())
        else:
            time_ratio = pd.Series(np.linspace(0.0, 1.0, len(df)), index=df.index)
        df["life_hours"] = start_hours + time_ratio * (end_hours - start_hours)
        df["operating_hours"] = df["life_hours"]
        df["operating_hours_dt"] = df["operating_hours"].diff().fillna(0.0).clip(lower=0.0)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["life_hours", "timestamp"]).reset_index(drop=True)

    normal_mask = data["degradation_level"].astype(str).str.lower().eq("normal")
    severe_mask = data["degradation_level"].astype(str).str.lower().eq("severe")

    def normalized_component(series: pd.Series, higher_is_worse: bool = True) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce")
        healthy_values = values[normal_mask & values.notna()]
        if healthy_values.empty:
            healthy_values = values.dropna()
        healthy_ref = float(healthy_values.median()) if not healthy_values.empty else 0.0

        bad_values = values[severe_mask & values.notna()]
        if bad_values.empty:
            bad_values = values.dropna()
        if bad_values.empty:
            return pd.Series(0.0, index=values.index)
        bad_ref = float(bad_values.quantile(0.90 if higher_is_worse else 0.10))
        denom = bad_ref - healthy_ref if higher_is_worse else healthy_ref - bad_ref
        if not np.isfinite(denom) or abs(denom) < 1e-9:
            spread = float(values.quantile(0.95) - values.quantile(0.05))
            denom = spread if np.isfinite(spread) and abs(spread) >= 1e-9 else 1.0
        component = (values - healthy_ref) / denom if higher_is_worse else (healthy_ref - values) / denom
        return component.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.25)

    az_error = pd.to_numeric(data.get("azimuth_error", 0.0), errors="coerce").fillna(0.0).abs()
    pitch_error = pd.to_numeric(data.get("pitch_error", 0.0), errors="coerce").fillna(0.0).abs()
    error_metric = np.sqrt((az_error.to_numpy() ** 2 + pitch_error.to_numpy() ** 2) / 2.0)
    az_current = pd.to_numeric(data.get("azimuth_current", 0.0), errors="coerce").fillna(0.0).abs()
    pitch_current = pd.to_numeric(data.get("pitch_current", 0.0), errors="coerce").fillna(0.0).abs()
    current_metric = np.sqrt((az_current.to_numpy() ** 2 + pitch_current.to_numpy() ** 2) / 2.0)

    components = {
        "tracking_error": normalized_component(pd.Series(error_metric, index=data.index), True),
        "motor_current": normalized_component(pd.Series(current_metric, index=data.index), True),
        "temperature": normalized_component(data["temperature"], True) if "temperature" in data.columns else pd.Series(0.0, index=data.index),
        "vibration": normalized_component(pd.to_numeric(data["vibration"], errors="coerce").abs(), True) if "vibration" in data.columns else pd.Series(0.0, index=data.index),
        "mtf_loss": normalized_component(data["mtf"], False) if "mtf" in data.columns else pd.Series(0.0, index=data.index),
    }
    weights = {
        "tracking_error": 0.45,
        "motor_current": 0.15,
        "temperature": 0.10,
        "vibration": 0.10,
        "mtf_loss": 0.20,
    }
    observed_degradation = sum(weights[name] * components[name] for name in components) / sum(weights.values())
    life_degradation = (pd.to_numeric(data["life_hours"], errors="coerce").fillna(0.0) / SERVO_MAX_LIFE_HOURS).clip(0.0, 1.0) ** 1.10
    raw_degradation = (0.55 * observed_degradation + 0.45 * life_degradation).clip(0.0, 1.0)
    smooth_degradation = (
        raw_degradation.groupby(data["sequence_id"], group_keys=False)
        .apply(lambda s: s.rolling(window=101, center=True, min_periods=1).median())
        .astype(float)
    )
    span = float(smooth_degradation.max() - smooth_degradation.min())
    if np.isfinite(span) and span > 1e-9:
        degradation_index = ((smooth_degradation - smooth_degradation.min()) / span).clip(0.0, 1.0)
    else:
        degradation_index = life_degradation

    data["servo_observed_degradation"] = observed_degradation.astype(float)
    data["servo_life_degradation"] = life_degradation.astype(float)
    data["servo_degradation_index"] = degradation_index.astype(float)
    data["HI"] = (1.0 - data["servo_degradation_index"]).clip(0.0, 1.0)

    failure_hour = SERVO_MAX_LIFE_HOURS
    data["servo_failure_hour"] = failure_hour
    data["servo_equivalent_age"] = (degradation_index * failure_hour).clip(0.0, failure_hour)
    data["RUL"] = (failure_hour - data["servo_equivalent_age"]).clip(lower=0.0)
    data["RUL_ratio"] = (data["RUL"] / max(failure_hour, 1.0)).clip(0.0, 1.0)
    fault = (data["HI"] <= SERVO_WARNING_HI_THRESHOLD).astype(int)
    meta = {
        "label_definition": f"Observed-health warning label: fault=1 when HI <= {SERVO_WARNING_HI_THRESHOLD}.",
        "rul_definition": f"Observation-driven equivalent-age RUL = {SERVO_MAX_LIFE_HOURS} * (1 - composite servo degradation index).",
        "hi_definition": "Servo HI = 1 - composite degradation index; degradation combines tracking error, motor current, temperature, vibration, MTF loss, and a weak continuous-life prior. Smoothing is applied within each sequence only, without global monotone stair-stepping.",
        "servo_hi_weights": weights,
        "servo_health_failure_hi_threshold": SERVO_FAILURE_HI_THRESHOLD,
        "servo_warning_hi_threshold": SERVO_WARNING_HI_THRESHOLD,
        "servo_failure_hour": failure_hour,
        "split_unit_definition": f"sifuqi has no real unit id, so each file is divided into continuous sequence_id blocks of {SERVO_SEQUENCE_LENGTH} rows.",
        "source_files": [str(config.root / values[0]) for values in files.values()],
        "state_life_hours": {
            level: {"start_hours": values[1], "end_hours": values[2]}
            for level, values in files.items()
        },
    }
    return data, fault, data["RUL"], data["HI"], meta


def load_zhilengji(config: DatasetConfig):
    path = config.root / "all_simulation.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    data = pd.read_csv(path)
    if "group_id" not in data.columns:
        data["group_id"] = 0
    data = data.sort_values(["group_id", "work_cycle"]).reset_index(drop=True)
    data["HI"], data["cooler_degradation_index"], cooler_hi_meta = compute_cooler_health_index(data)
    data["RUL"], terminal_fault, threshold_meta = compute_threshold_rul(data, config)
    fault = pd.Series(0, index=data.index, dtype=int)
    for _, group in data.sort_values(["group_id", "work_cycle"]).groupby("group_id", sort=False):
        times = pd.to_numeric(group["work_cycle"], errors="coerce").astype(float)
        warning_rows = group.loc[(group["HI"] <= COOLER_WARNING_HI_THRESHOLD) & times.notna()]
        if warning_rows.empty:
            continue
        warning_time = float(pd.to_numeric(warning_rows["work_cycle"], errors="coerce").min())
        fault.loc[group.index] = (times >= warning_time).fillna(False).astype(int)
    meta = {
        "label_definition": f"Warning fault label: 1 after composite cooler HI first drops to {COOLER_WARNING_HI_THRESHOLD}; RUL still targets terminal failure at HI <= {COOLER_RUL_FAILURE_HI_THRESHOLD}.",
        "source_files": [str(path)],
        "terminal_fault_rate": float(pd.Series(terminal_fault).mean()),
        "warning_fault_rate": float(pd.Series(fault).mean()),
        **cooler_hi_meta,
        **threshold_meta,
    }
    return data, fault, data["RUL"], data["HI"], meta


def load_domain_csv(config: DatasetConfig, filename: str):
    path = config.root / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Please create split datasets first.")
    data = pd.read_csv(path)
    data = data.sort_values([config.group_col, config.time_col]).reset_index(drop=True)
    if config.health_col and config.health_col in data.columns:
        data["HI"] = data[config.health_col].astype(float).clip(0.0, 1.0)
    else:
        max_cycle = data.groupby(config.group_col)[config.time_col].transform("max")
        data["RUL"] = max_cycle - data[config.time_col]
        data["HI"] = np.clip(data["RUL"] / data.groupby(config.group_col)["RUL"].transform("max").replace(0, np.nan), 0.0, 1.0).fillna(1.0)
    data["RUL"], fault, threshold_meta = compute_threshold_rul(data, config)
    meta = {
        "label_definition": "Threshold-based fault label: 1 after health_index first reaches the configured failure threshold.",
        "hi_definition": f"HI = {config.health_col} when available.",
        "source_files": [str(path)],
        "fault_mode_counts": data["fault_mode"].value_counts().to_dict() if "fault_mode" in data.columns else {},
        **threshold_meta,
    }
    return data, fault, data["RUL"], data["HI"], meta


def load_cmapss(config: DatasetConfig, subset: str):
    columns = ["unit", "cycle"] + [f"setting{i}" for i in range(1, 4)] + [f"sensor{i}" for i in range(1, 22)]
    train_path = config.root / f"train_{subset}.txt"
    test_path = config.root / f"test_{subset}.txt"
    rul_path = config.root / f"RUL_{subset}.txt"
    for path in (train_path, test_path, rul_path):
        if not path.exists():
            raise FileNotFoundError(path)

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=columns)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=columns)
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["final_RUL"])

    train_df["source_dataset"] = "train"
    test_df["source_dataset"] = "test"
    train_df["engine_id"] = "train_" + train_df["unit"].astype(str)
    test_df["engine_id"] = "test_" + test_df["unit"].astype(str)
    train_max = train_df.groupby("unit")["cycle"].transform("max")
    train_df["RUL"] = train_max - train_df["cycle"]

    test_max = test_df.groupby("unit")["cycle"].max().sort_index()
    final_rul = pd.Series(rul_df["final_RUL"].to_numpy(), index=test_max.index)
    test_df["RUL"] = test_df["unit"].map(final_rul) + test_df["unit"].map(test_max) - test_df["cycle"]

    data = pd.concat([train_df, test_df], ignore_index=True)
    data["RUL"] = data["RUL"].clip(lower=0, upper=CMAPSS_MAX_RUL)
    data["HI"] = (data["RUL"] / CMAPSS_MAX_RUL).clip(0.0, 1.0)
    data = data.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    fault = (data["RUL"] <= FAULT_RUL_THRESHOLD).astype(int)
    meta = {
        "label_definition": f"RUL <= {FAULT_RUL_THRESHOLD} is fault=1; otherwise normal=0.",
        "rul_definition": f"C-MAPSS official RUL, clipped at {CMAPSS_MAX_RUL}.",
        "hi_definition": f"HI = clipped RUL / {CMAPSS_MAX_RUL}.",
        "source_files": [str(train_path), str(test_path), str(rul_path)],
        "subset": subset,
    }
    return data, fault, data["RUL"], data["HI"], meta


def stratified_sample(features, fault, rul, hi, raw, max_rows):
    if len(features) <= max_rows:
        return features.reset_index(drop=True), fault.reset_index(drop=True), rul.reset_index(drop=True), hi.reset_index(drop=True), raw.reset_index(drop=True)
    idx = np.arange(len(features))
    stratify = fault if pd.Series(fault).value_counts().min() >= 2 else None
    keep, _ = train_test_split(idx, train_size=max_rows, random_state=RANDOM_STATE, stratify=stratify, shuffle=True)
    keep = np.sort(keep)
    return (
        features.iloc[keep].reset_index(drop=True),
        fault.iloc[keep].reset_index(drop=True),
        rul.iloc[keep].reset_index(drop=True),
        hi.iloc[keep].reset_index(drop=True),
        raw.iloc[keep].reset_index(drop=True),
    )


def split_indices(labels: pd.Series, raw: pd.DataFrame, config: DatasetConfig):
    labels = labels.reset_index(drop=True)
    if SPLIT_MODE.lower() == "temporal" and config.time_col in raw.columns:
        train_idx, test_idx = [], []
        if config.group_col in raw.columns:
            for _, group in raw.sort_values([config.group_col, config.time_col]).groupby(config.group_col, sort=False):
                split_at = max(1, int(len(group) * (1.0 - TEST_SIZE)))
                train_idx.extend(group.index[:split_at])
                test_idx.extend(group.index[split_at:])
        else:
            ordered = raw.sort_values(config.time_col)
            split_at = max(1, int(len(ordered) * (1.0 - TEST_SIZE)))
            train_idx = ordered.index[:split_at].tolist()
            test_idx = ordered.index[split_at:].tolist()
        return np.asarray(train_idx), np.asarray(test_idx), "temporal"

    stratify = labels if labels.value_counts().min() >= 2 else None
    train_idx, test_idx = train_test_split(
        np.arange(len(labels)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
        shuffle=True,
    )
    return train_idx, test_idx, "stratified_random" if stratify is not None else "random"


def tune_classifier(x_train, y_train):
    stratify = y_train if pd.Series(y_train).value_counts().min() >= 2 else None
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify, shuffle=True
    )
    best_score, best_params = -1.0, None
    for hidden in HIDDEN_CANDIDATES:
        for activation in ACTIVATION_CANDIDATES:
            for regularization in REGULARIZATION_CANDIDATES:
                model = ELMClassifier(hidden, activation, regularization, RANDOM_STATE).fit(x_fit, y_fit)
                pred = model.predict(x_val)
                acc = accuracy_score(y_val, pred)
                balanced_acc = balanced_accuracy_score(y_val, pred)
                macro_f1 = f1_score(y_val, pred, average="macro", zero_division=0)
                fault_f1 = f1_score(y_val, pred, pos_label=1, zero_division=0)
                score = 0.4 * balanced_acc + 0.3 * macro_f1 + 0.3 * fault_f1
                if score > best_score:
                    best_score = score
                    best_params = {
                        "hidden_nodes": hidden,
                        "activation": activation,
                        "regularization": regularization,
                        "validation_accuracy": acc,
                        "validation_balanced_accuracy": balanced_acc,
                        "validation_macro_f1": macro_f1,
                        "validation_fault_f1": fault_f1,
                    }
    model = ELMClassifier(
        best_params["hidden_nodes"], best_params["activation"], best_params["regularization"], RANDOM_STATE
    ).fit(x_train, y_train)
    best_params["search_trials"] = len(HIDDEN_CANDIDATES) * len(ACTIVATION_CANDIDATES) * len(REGULARIZATION_CANDIDATES)
    return model, best_params


def train_regressor(x_train, y_train, params):
    return ScaledEnsembleELMRegressor(
        n_hidden=params["hidden_nodes"],
        activation=params["activation"],
        regularization=params["regularization"],
        seeds=params.get("seeds", REGRESSOR_ENSEMBLE_SEEDS),
    ).fit(x_train, y_train)


def tune_regressor(x_train, y_train):
    y_array = np.asarray(y_train, dtype=float)
    if y_array.ndim == 1:
        y_array = y_array.reshape(-1, 1)
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_array, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
    )
    best_score, best_params = float("inf"), None
    for hidden in HIDDEN_CANDIDATES:
        for activation in ACTIVATION_CANDIDATES:
            for regularization in REGULARIZATION_CANDIDATES:
                model = ScaledEnsembleELMRegressor(hidden, activation, regularization).fit(x_fit, y_fit)
                pred = model.predict(x_val)
                if pred.ndim == 1:
                    pred = pred.reshape(-1, 1)
                rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
                mae = float(mean_absolute_error(y_val, pred))
                target_range = np.nanmax(y_fit, axis=0) - np.nanmin(y_fit, axis=0)
                target_range = np.where(np.abs(target_range) < 1e-12, 1.0, target_range)
                normalized_mae = float(np.mean(np.abs(pred - y_val) / target_range))
                score = normalized_mae + 0.05 * (rmse / float(np.mean(target_range)))
                if score < best_score:
                    best_score = score
                    best_params = {
                        "hidden_nodes": hidden,
                        "activation": activation,
                        "regularization": regularization,
                        "solver": "scaled_ensemble_ridge",
                        "ensemble_seeds": list(REGRESSOR_ENSEMBLE_SEEDS),
                        "validation_rmse": rmse,
                        "validation_mae": mae,
                        "validation_normalized_mae": normalized_mae,
                    }
    model = train_regressor(x_train, y_array, best_params)
    best_params["search_trials"] = len(HIDDEN_CANDIDATES) * len(ACTIVATION_CANDIDATES) * len(REGULARIZATION_CANDIDATES)
    return model, best_params


def phm08_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    diff = y_pred - y_true
    score = np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(score))


def relative_prediction_accuracy(y_true, y_pred, eps: float = 1e-8):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    valid = np.abs(y_true) > eps
    if not np.any(valid):
        return float("nan"), int(len(y_true))
    relative_error = np.abs(y_pred[valid] - y_true[valid]) / np.abs(y_true[valid])
    accuracy_percent = (1.0 - np.mean(relative_error)) * 100.0
    return float(accuracy_percent), int((~valid).sum())


def normalized_prediction_accuracy(y_true, y_pred, eps: float = 1e-8):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(valid):
        return float("nan")
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    target_range = float(np.nanmax(y_true) - np.nanmin(y_true))
    if not np.isfinite(target_range) or target_range < eps:
        target_range = max(float(np.nanmean(np.abs(y_true))), 1.0)
    normalized_error = np.abs(y_pred - y_true) / target_range
    accuracy_percent = (1.0 - np.mean(normalized_error)) * 100.0
    return float(np.clip(accuracy_percent, 0.0, 100.0))


def classification_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "fault_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fault_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fault_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
    }


def regression_metrics(y_true, y_pred):
    relative_acc, zero_true_count = relative_prediction_accuracy(y_true, y_pred)
    normalized_acc = normalized_prediction_accuracy(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float("nan"),
        "prediction_accuracy_percent": normalized_acc,
        "relative_prediction_accuracy_percent": relative_acc,
        "phm08_score": phm08_score(y_true, y_pred),
        "zero_true_count_excluded": zero_true_count,
    }


def calibrate_fault_threshold(rul: pd.Series, fault: pd.Series, dataset_key: str):
    rul_values = pd.Series(rul, dtype=float).replace([np.inf, -np.inf], np.nan)
    fault_values = pd.Series(fault).astype(int)
    valid = rul_values.notna() & fault_values.notna()
    rul_values = rul_values[valid].to_numpy()
    fault_values = fault_values[valid].to_numpy()
    if len(np.unique(fault_values)) >= 2 and len(np.unique(rul_values)) >= 2:
        unique_rul = np.unique(rul_values)
        if len(unique_rul) > 300:
            candidates = np.unique(np.quantile(unique_rul, np.linspace(0.02, 0.98, 97)))
        else:
            candidates = (unique_rul[:-1] + unique_rul[1:]) / 2.0
        best_threshold, best_score = float(np.median(rul_values)), -1.0
        for threshold in candidates:
            pred = (rul_values <= threshold).astype(int)
            score = f1_score(fault_values, pred, zero_division=0)
            if score > best_score:
                best_threshold, best_score = float(threshold), float(score)
        return best_threshold, {
            "method": "label_calibrated_rul_threshold",
            "validation_fault_f1": best_score,
        }
    if dataset_key == "cmapss":
        return float(FAULT_RUL_THRESHOLD), {"method": "cmapss_default_rul_threshold"}
    max_rul = float(np.nanmax(rul_values)) if len(rul_values) else 1.0
    return max_rul * HEALTH_FAULT_THRESHOLD, {"method": "default_health_ratio_threshold"}


def calibrate_numeric_threshold(values, labels, direction: str):
    values = np.asarray(values, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel()
    valid = np.isfinite(values) & np.isfinite(labels)
    values = values[valid]
    labels = labels[valid]
    if len(np.unique(labels)) < 2 or len(np.unique(values)) < 2:
        threshold = float(np.nanmedian(values)) if len(values) else 0.0
        return threshold, {"method": "median_fallback", "validation_fault_f1": float("nan")}
    unique_values = np.unique(values)
    if len(unique_values) > 300:
        candidates = np.unique(np.quantile(unique_values, np.linspace(0.02, 0.98, 97)))
    else:
        candidates = (unique_values[:-1] + unique_values[1:]) / 2.0
    best_threshold, best_score = float(candidates[0]), -1.0
    for threshold in candidates:
        pred = values <= threshold if direction == "le" else values >= threshold
        score = f1_score(labels, pred.astype(int), zero_division=0)
        if score > best_score:
            best_threshold, best_score = float(threshold), float(score)
    return best_threshold, {"method": f"calibrated_{direction}_threshold", "validation_fault_f1": best_score}


def split_forecast_indices(labels: pd.Series, meta: pd.DataFrame):
    labels = pd.Series(labels).reset_index(drop=True)
    if "group" not in meta.columns:
        train_idx, test_idx = train_test_split(
            np.arange(len(labels)),
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            shuffle=True,
        )
        return train_idx, test_idx, "future_rul_row_random_no_group"

    work = meta.reset_index(drop=False).rename(columns={"index": "_row_index"})
    work["_label"] = labels.to_numpy()
    group_table = work.groupby("group", sort=False).agg(
        first_row=("_row_index", "min"),
        first_time=("time", "min"),
        rows=("_row_index", "count"),
        fault_rate=("_label", "mean"),
    ).reset_index()

    stratify = None
    stratify_source = None
    for col in ("fault_mode", "domain_label", "degradation_level", "source_file", "binary_label_name", "label", "source_dataset"):
        if col not in work.columns:
            continue
        group_values = work.groupby("group", sort=False)[col].agg(lambda s: s.dropna().astype(str).iloc[0] if len(s.dropna()) else "unknown")
        candidate = group_table["group"].map(group_values)
        counts = candidate.value_counts()
        if len(counts) > 1 and counts.min() >= 2:
            stratify = candidate
            stratify_source = col
            break

    if stratify is None:
        fault_bins = pd.cut(group_table["fault_rate"], bins=[-0.01, 0.01, 0.99, 1.01], labels=["normal", "mixed", "fault"])
        counts = fault_bins.value_counts()
        if len(counts[counts > 0]) > 1 and counts[counts > 0].min() >= 2:
            stratify = fault_bins.astype(str)
            stratify_source = "fault_rate_bin"

    if SPLIT_MODE.lower() == "temporal":
        ordered_groups = group_table.sort_values(["first_time", "group"])["group"].to_numpy()
        split_at = max(1, int(len(ordered_groups) * (1.0 - TEST_SIZE)))
        train_groups = set(ordered_groups[:split_at])
        test_groups = set(ordered_groups[split_at:])
        split_name = "future_rul_group_temporal"
    else:
        train_groups_array, test_groups_array = train_test_split(
            group_table["group"].to_numpy(),
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=stratify,
            shuffle=True,
        )
        train_groups = set(train_groups_array)
        test_groups = set(test_groups_array)
        split_name = "future_rul_group_stratified_random" if stratify is not None else "future_rul_group_random"
        if stratify_source:
            split_name = f"{split_name}_by_{stratify_source}"

    train_idx = work.loc[work["group"].isin(train_groups), "_row_index"].to_numpy()
    test_idx = work.loc[work["group"].isin(test_groups), "_row_index"].to_numpy()
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Group-based split produced an empty train or test set.")
    return train_idx, test_idx, split_name


def make_future_targets(features: pd.DataFrame, raw: pd.DataFrame, target: pd.Series, config: DatasetConfig, steps=FUTURE_STEPS):
    rows, y_rows, meta_rows = [], [], []
    meta_candidates = [
        "source_file",
        "source_dataset",
        "degradation_level",
        "fault_mode",
        "severity_level",
        "domain_label",
        "binary_label_name",
        "label",
    ]
    base_cols = [config.time_col]
    if config.group_col in raw.columns:
        base_cols.insert(0, config.group_col)
    extra_cols = [col for col in meta_candidates if col in raw.columns and col not in base_cols]
    data = raw[base_cols + extra_cols].copy()
    data["_target"] = target.to_numpy()
    data["_row"] = np.arange(len(raw))
    group_key = config.group_col if config.group_col in raw.columns else "_single_group"
    if group_key == "_single_group":
        data[group_key] = 0
    for group_id, group in data.sort_values([group_key, config.time_col]).groupby(group_key, sort=False):
        row_ids = group["_row"].to_numpy()
        vals = group["_target"].to_numpy()
        times = group[config.time_col].to_numpy()
        for pos in range(len(group)):
            if pos + max(steps) >= len(group):
                continue
            rows.append(row_ids[pos])
            y_rows.append([vals[pos + step] for step in steps])
            row_meta = {"group": group_id, "time": times[pos]}
            for col in extra_cols:
                row_meta[col] = group.iloc[pos][col]
            meta_rows.append(row_meta)
    if not rows:
        raise ValueError("Not enough time-series rows to build future prediction targets.")
    x = features.iloc[rows].reset_index(drop=True)
    y = pd.DataFrame(y_rows, columns=[f"step_{step}" for step in steps])
    meta = pd.DataFrame(meta_rows)
    return x, y, meta


def save_json(path: Path, data: dict):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def route_column(raw: pd.DataFrame, config: DatasetConfig) -> str:
    for col in ("fault_mode", "degradation_level", "domain_label", "binary_label_name", "label"):
        if col in raw.columns and raw[col].nunique(dropna=True) > 1:
            return col
    return config.group_col if config.group_col in raw.columns else "_route"


def proposed_columns_for_plot(raw: pd.DataFrame, config: DatasetConfig) -> list[str]:
    mapped = [col for col in PROPOSED_FEATURE_COLUMNS.get(config.key, ()) if col in raw.columns]
    if mapped:
        return mapped
    numeric = [
        col for col in raw.select_dtypes(include=[np.number]).columns
        if col not in TARGET_COLUMNS and col not in {config.time_col, config.group_col}
    ]
    return numeric[:DATA_VIS_MAX_COLUMNS]


ROUTE_ORDER = ["all", "normal", "mild", "moderate", "severe", "degraded", "fault"]


def canonical_route(route) -> str:
    text = str(route).strip()
    lower = text.lower()
    for item in ROUTE_ORDER:
        if lower == item or lower.startswith(f"{item}_"):
            return item
    return lower


def _route_sort_key(route: str) -> int:
    route_key = canonical_route(route)
    try:
        return ROUTE_ORDER.index(route_key)
    except ValueError:
        return len(ROUTE_ORDER)


def _sort_routes(df: pd.DataFrame, route_col: str = "route") -> pd.DataFrame:
    """Sort a DataFrame by the degradation-aware route order."""
    keys = df[route_col].map(_route_sort_key)
    return df.assign(_route_sort_key=keys).sort_values(
        ["_route_sort_key", route_col], kind="stable"
    ).drop(columns=["_route_sort_key"]).reset_index(drop=True)


def iter_routes_sorted(table: pd.DataFrame, route_col: str = "route"):
    ordered_routes = _sort_routes(table[[route_col]].drop_duplicates(), route_col)[route_col].tolist()
    for route in ordered_routes:
        yield route, table.loc[table[route_col].astype(str) == str(route)]


def prepare_route_time_table(raw: pd.DataFrame, config: DatasetConfig, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame()
    route_col = route_column(raw, config)
    data = raw.copy()
    if route_col == "_route":
        data[route_col] = "all"
    min_t = data.groupby(config.group_col)[config.time_col].transform("min") if config.group_col in data.columns else data[config.time_col].min()
    max_t = data.groupby(config.group_col)[config.time_col].transform("max") if config.group_col in data.columns else data[config.time_col].max()
    denom = (max_t - min_t).replace(0, np.nan) if hasattr(max_t, "replace") else max_t - min_t
    data["_time_ratio"] = ((data[config.time_col] - min_t) / denom).fillna(0.0).clip(0.0, 1.0)
    data["_time_bin"] = np.floor(data["_time_ratio"] * (DATA_VIS_TIME_BINS - 1)).astype(int)
    keep = [route_col, "_time_bin", "_time_ratio"] + columns
    result = data[keep].groupby([route_col, "_time_bin"], as_index=False).mean(numeric_only=True).rename(columns={route_col: "route"})
    # Sort by degradation severity (not alphabetically) so plots show normal→mild→moderate→severe
    result["_sort_key"] = result["route"].apply(_route_sort_key)
    result = result.sort_values(["_sort_key", "_time_bin"]).drop(columns=["_sort_key"]).reset_index(drop=True)
    return result


def normalize_series(values: pd.Series) -> pd.Series:
    values = pd.Series(values, dtype=float)
    min_v = values.min()
    max_v = values.max()
    if pd.isna(min_v) or pd.isna(max_v) or math.isclose(float(min_v), float(max_v)):
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - min_v) / (max_v - min_v)


def display_target_name(name: str) -> str:
    mapping = {
        "RUL": "剩余寿命 RUL",
        "HI": "健康指数 HI",
        "fault_label": "故障标签",
    }
    return mapping.get(str(name), str(name))


def display_step_label(step) -> str:
    text = str(step)
    if text.startswith("step_"):
        return f"t+{text.split('_', 1)[1]}"
    return text if text.startswith("t+") else f"t+{text}"


def display_route_label(route) -> str:
    text = str(route)
    route_key = canonical_route(text)
    mapping = {
        "all": "全部样本",
        "normal": "正常",
        "mild": "轻度退化",
        "moderate": "中度退化",
        "severe": "重度退化",
        "degraded": "退化",
        "fault": "故障",
        "sensitivity_degradation": "灵敏度退化",
        "image_quality_degradation": "成像质量退化",
        "coupled_severe_fault": "复合严重故障",
        "bad_pixel_degradation": "坏点退化",
        "mtf_degradation": "MTF 退化",
        "nonuniformity_degradation": "非均匀性退化",
    }
    if route_key in mapping:
        return mapping[route_key]
    if text in mapping:
        return mapping[text]
    # Generic pattern: xxx_degradation → "xxx 退化"
    if text.endswith("_degradation"):
        base = text[: -len("_degradation")].replace("_", " ")
        return f"{base} 退化"
    if text.startswith("group_"):
        return f"仿真组 {text.split('_', 1)[1]}"
    if text.isdigit():
        return f"单元 {text}"
    return text


def display_feature_name(name: str) -> str:
    mapping = {
        "RUL": "剩余寿命 RUL",
        "HI": "健康指数 HI",
        "fault_label": "故障标签",
        "azimuth_error": "方位跟踪误差",
        "pitch_error": "俯仰跟踪误差",
        "azimuth_current": "方位轴电流",
        "pitch_current": "俯仰轴电流",
        "temperature": "温度",
        "vibration": "振动",
        "mtf": "调制传递函数 MTF",
        "T_stable_K": "稳态温度",
        "t_cool_hours": "制冷时间",
        "sigma_T_K": "温度波动",
        "avg_detectivity": "平均探测率",
        "NETD_mK": "噪声等效温差 NETD",
        "SiTF": "信号传递函数 SiTF",
        "signal_gain": "信号增益",
        "read_noise_index": "读出噪声指标",
        "sensitivity_health": "灵敏度健康指数",
        "image_quality_health": "成像质量健康指数",
        "health_index": "健康指数",
        "physical_degradation_index": "物理退化指数",
        "MTF50": "MTF50",
        "MTF_Nyquist": "奈奎斯特 MTF",
        "mtf_quality": "MTF 质量",
        "defocus_index": "离焦指标",
        "low_pass_cutoff_ratio": "低通截止比",
        "bad_pixel_rate": "坏点率",
        "random_bad_pixel_rate": "随机坏点率",
        "cluster_bad_pixel_rate": "簇状坏点率",
        "row_col_defect_rate": "行列缺陷率",
        "response_nonuniformity": "响应非均匀性",
        "PRNU": "光响应非均匀性 PRNU",
        "DSNU": "暗信号非均匀性 DSNU",
        "FPN_index": "固定图案噪声指标",
        "stripe_noise_index": "条纹噪声指标",
    }
    text = str(name)
    if text in mapping:
        return mapping[text]
    # Derived feature patterns: apply base mapping to the root column name
    for suffix, suffix_label in [
        ("_rolling_mean", "滑动均值"),
        ("_rolling_std", "滑动标准差"),
        ("_degradation", "退化度"),
        ("_ratio", "比例"),
    ]:
        if text.endswith(suffix):
            base = text[: -len(suffix)]
            base_label = mapping.get(base, base)
            return f"{base_label}{suffix_label}"
    return text


def plot_confusion_matrix(cm, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["正常", "故障"])
    ax.set_yticklabels(["正常", "故障"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(metrics, path: Path, title: str):
    names = [
        "准确率",
        "平衡\n准确率",
        "故障\n精确率",
        "故障\n召回率",
        "故障\nF1",
        "特异度",
        "宏平均\nF1",
    ]
    keys = [
        "accuracy",
        "balanced_accuracy",
        "fault_precision",
        "fault_recall",
        "fault_f1",
        "specificity",
        "macro_f1",
    ]
    values = [metrics[name] for name in keys]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    colors = ["#2F80ED", "#56CCF2", "#27AE60", "#F2994A", "#EB5757", "#9B51E0", "#4F4F4F"]
    ax.bar(names, values, color=colors, alpha=0.88)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for i, val in enumerate(values):
        ax.text(i, min(val + 0.018, 1.02), f"{val:.4f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices_by_step(metrics_by_step: dict, path: Path, title: str) -> None:
    steps = list(metrics_by_step.keys())
    if not steps:
        return
    fig, axes = plt.subplots(1, len(steps), figsize=(5.0 * len(steps), 4.5), squeeze=False)
    for idx, step in enumerate(steps):
        ax = axes[0][idx]
        cm = np.asarray(metrics_by_step[step]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"预测步长 {display_step_label(step)}")
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["正常", "故障"])
        ax.set_yticklabels(["正常", "故障"])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fault_metrics_by_step(metrics_by_step: dict, path: Path, title: str) -> None:
    if not metrics_by_step:
        return
    metric_keys = ["accuracy", "balanced_accuracy", "fault_precision", "fault_recall", "fault_f1", "specificity", "macro_f1"]
    labels = ["准确率", "平衡准确率", "故障精确率", "故障召回率", "故障F1", "特异度", "宏平均F1"]
    steps = list(metrics_by_step.keys())
    x = np.arange(len(steps))
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6"]
    for key, label, color in zip(metric_keys, labels, colors):
        vals = [metrics_by_step[step][key] for step in steps]
        ax.plot(x, vals, marker="o", lw=2.0, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([display_step_label(step) for step in steps])
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("预测步长")
    ax.set_ylabel("指标得分")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_regression_scatter(y_true, y_pred, path: Path, title: str, ylabel: str):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_true, y_pred, s=14, alpha=0.5, color="#2F80ED")
    min_v = float(min(y_true.min(), y_pred.min()))
    max_v = float(max(y_true.max(), y_pred.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "k--", lw=1.5)
    axes[0].set_xlabel(f"真实{display_target_name(ylabel)}")
    axes[0].set_ylabel(f"预测{display_target_name(ylabel)}")
    axes[0].set_title("预测值与真实值对比")
    axes[0].grid(alpha=0.25)
    err = y_pred - y_true
    axes[1].hist(err, bins=36, color="#4C78A8", alpha=0.8, edgecolor="white")
    axes[1].axvline(0, color="#D62728", linestyle="--", lw=1.6)
    axes[1].set_title(f"预测误差分布，MAE={mean_absolute_error(y_true, y_pred):.3f}")
    axes[1].set_xlabel("预测误差")
    axes[1].set_ylabel("样本数")
    axes[1].grid(alpha=0.25)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_dual_target_scatter_error(targets: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str) -> None:
    if not targets:
        return
    fig, axes = plt.subplots(len(targets), 2, figsize=(13.5, 4.7 * len(targets)), squeeze=False)
    for row, (target_name, (y_true, y_pred)) in enumerate(targets.items()):
        y_true = np.asarray(y_true, dtype=float).ravel()
        y_pred = np.asarray(y_pred, dtype=float).ravel()
        axes[row][0].scatter(y_true, y_pred, s=14, alpha=0.48, color="#4C78A8")
        min_v = float(min(y_true.min(), y_pred.min()))
        max_v = float(max(y_true.max(), y_pred.max()))
        if math.isclose(min_v, max_v):
            min_v -= 1.0
            max_v += 1.0
        axes[row][0].plot([min_v, max_v], [min_v, max_v], "k--", lw=1.5)
        target_label = display_target_name(target_name)
        axes[row][0].set_title(f"{target_label}：预测值与真实值对比")
        axes[row][0].set_xlabel(f"真实{target_label}")
        axes[row][0].set_ylabel(f"预测{target_label}")
        axes[row][0].grid(alpha=0.25)
        err = y_pred - y_true
        axes[row][1].hist(err, bins=36, color="#72B7B2", alpha=0.85, edgecolor="white")
        axes[row][1].axvline(0, color="#E45756", linestyle="--", lw=1.6)
        axes[row][1].set_title(f"{target_label}：预测误差分布，MAE={mean_absolute_error(y_true, y_pred):.3f}")
        axes[row][1].set_xlabel("预测误差")
        axes[row][1].set_ylabel("样本数")
        axes[row][1].grid(alpha=0.25)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_multistep_predictions_original_style(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: Path,
    target_name: str,
    steps=FUTURE_STEPS,
    n_samples: int = 100,
) -> None:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    rng = np.random.default_rng(RANDOM_STATE)
    sample_count = min(n_samples, len(y_true))
    indices = rng.choice(len(y_true), sample_count, replace=False)
    indices = np.sort(indices)

    fig, axes = plt.subplots(len(steps), 2, figsize=(12, 5 * len(steps)), squeeze=False)
    for col_idx, step in enumerate(steps):
        true_step = y_true[indices, col_idx]
        pred_step = y_pred[indices, col_idx]
        errors = pred_step - true_step

        ax_scatter = axes[col_idx][0]
        ax_scatter.scatter(true_step, pred_step, alpha=0.5)
        min_v = float(min(np.min(true_step), np.min(pred_step)))
        max_v = float(max(np.max(true_step), np.max(pred_step)))
        if math.isclose(min_v, max_v):
            min_v -= 1.0
            max_v += 1.0
        ax_scatter.plot([min_v, max_v], [min_v, max_v], "r--", lw=2)
        target_label = display_target_name(target_name)
        ax_scatter.set_xlabel(f"真实{target_label}")
        ax_scatter.set_ylabel(f"预测{target_label}")
        ax_scatter.set_title(f"预测值与真实值对比（t+{step}）")
        ax_scatter.grid(True, alpha=0.3)

        ax_hist = axes[col_idx][1]
        ax_hist.hist(errors, bins=30, edgecolor="black", alpha=0.7)
        ax_hist.set_xlabel("预测误差")
        ax_hist.set_ylabel("样本数")
        ax_hist.set_title(f"预测误差分布（t+{step}）")
        ax_hist.axvline(x=0, color="r", linestyle="--", lw=2)
        ax_hist.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_original_style_prediction_table(
    meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_name: str,
    steps=FUTURE_STEPS,
) -> pd.DataFrame:
    table = meta.reset_index(drop=True).copy()
    if "group" in table.columns:
        table = table.rename(columns={"group": "unit"})
    for col_idx, step in enumerate(steps):
        table[f"true_{target_name}_step_{step}"] = y_true[:, col_idx]
        table[f"predicted_{target_name}_step_{step}"] = y_pred[:, col_idx]
        table[f"error_step_{step}"] = y_pred[:, col_idx] - y_true[:, col_idx]
    return table


def plot_trajectories(meta: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str, ylabel: str):
    work = meta.copy()
    work["true"] = np.asarray(y_true).ravel()
    work["pred"] = np.asarray(y_pred).ravel()
    groups = work["group"].drop_duplicates().head(6).tolist()
    n = len(groups)
    if n == 0:
        return
    cols = 3 if n > 2 else n
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.9 * rows), squeeze=False)
    palette = ["#2F80ED", "#EB5757", "#00A6A6", "#7E57C2", "#D99A00", "#2D9CDB"]
    for idx, group in enumerate(groups):
        ax = axes[idx // cols][idx % cols]
        one = work[work["group"] == group].sort_values("time")
        ax.plot(one["time"], one["true"], color="#222222", lw=1.8, label="真实值")
        ax.plot(one["time"], one["pred"], color=palette[idx % len(palette)], lw=1.8, label="预测值")
        ax.set_title(display_route_label(group), fontsize=11, fontweight="bold")
        ax.set_xlabel("时间/循环")
        ax.set_ylabel(display_target_name(ylabel))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_dual_target_trajectories(
    meta: pd.DataFrame,
    targets: dict[str, tuple[np.ndarray, np.ndarray]],
    path: Path,
    title: str,
    max_groups: int = 3,
) -> None:
    if "group" not in meta.columns or not targets:
        return
    work = meta.reset_index(drop=True).copy()
    groups = work["group"].drop_duplicates().head(max_groups).tolist()
    if not groups:
        return
    fig, axes = plt.subplots(len(targets), len(groups), figsize=(5.0 * len(groups), 3.8 * len(targets)), squeeze=False)
    palette = {"true": "#222222", "pred": "#4C78A8"}
    for row, (target_name, (y_true, y_pred)) in enumerate(targets.items()):
        one_target = work.copy()
        one_target["true"] = np.asarray(y_true, dtype=float).ravel()
        one_target["pred"] = np.asarray(y_pred, dtype=float).ravel()
        for col, group in enumerate(groups):
            ax = axes[row][col]
            one = one_target[one_target["group"] == group].sort_values("time")
            ax.plot(one["time"], one["true"], color=palette["true"], lw=1.8, label="真实值")
            ax.plot(one["time"], one["pred"], color=palette["pred"], lw=1.8, label="预测值")
            target_label = display_target_name(target_name)
            ax.set_title(f"{target_label} - {display_route_label(group)}", fontsize=10, fontweight="bold")
            ax.set_xlabel("时间/循环")
            ax.set_ylabel(target_label)
            ax.grid(alpha=0.25)
            if row == 0 and col == 0:
                ax.legend(fontsize=9)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_mode_prediction_metrics(
    meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: Path,
    title: str,
    target_name: str,
) -> None:
    work = meta.reset_index(drop=True).copy()
    mode_col = next((col for col in ("fault_mode", "degradation_level", "domain_label", "binary_label_name", "label") if col in work.columns), None)
    if mode_col is None:
        mode_col = "group"
    work["_mode"] = work[mode_col].astype(str)
    work["_true"] = np.asarray(y_true, dtype=float).ravel()
    work["_pred"] = np.asarray(y_pred, dtype=float).ravel()
    work["_abs_error"] = np.abs(work["_pred"] - work["_true"])
    denom = work["_true"].abs().replace(0, np.nan)
    work["_within_10pct"] = ((work["_abs_error"] / denom) <= 0.1).fillna(False).astype(float)
    agg = work.groupby("_mode", as_index=False).agg(mae=("_abs_error", "mean"), within_10pct=("_within_10pct", "mean"))
    if agg.empty:
        return
    agg["_mode_display"] = agg["_mode"].map(display_route_label)
    agg = _sort_routes(agg, "_mode")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.8, 0.42 * len(agg) + 2.5)))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6"]
    axes[0].barh(agg["_mode_display"], agg["mae"], color=colors[: len(agg)], alpha=0.9)
    axes[0].set_title(f"{display_target_name(target_name)}分模式 MAE")
    axes[0].set_xlabel("MAE")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(agg["_mode_display"], agg["within_10pct"], color=colors[: len(agg)], alpha=0.9)
    axes[1].set_xlim(0, 1.05)
    axes[1].set_title("10%误差范围内比例")
    axes[1].set_xlabel("比例")
    axes[1].grid(axis="x", alpha=0.25)
    for ax in axes:
        ax.invert_yaxis()
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_dual_target_mode_metrics(
    meta: pd.DataFrame,
    targets: dict[str, tuple[np.ndarray, np.ndarray]],
    path: Path,
    title: str,
) -> None:
    if not targets:
        return
    work_base = meta.reset_index(drop=True).copy()
    mode_col = next((col for col in ("fault_mode", "degradation_level", "domain_label", "binary_label_name", "label") if col in work_base.columns), None)
    if mode_col is None:
        mode_col = "group"
    fig, axes = plt.subplots(len(targets), 2, figsize=(13.5, max(4.6, 3.8 * len(targets))), squeeze=False)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6"]
    for row, (target_name, (y_true, y_pred)) in enumerate(targets.items()):
        work = work_base.copy()
        work["_mode"] = work[mode_col].astype(str)
        work["_true"] = np.asarray(y_true, dtype=float).ravel()
        work["_pred"] = np.asarray(y_pred, dtype=float).ravel()
        work["_abs_error"] = np.abs(work["_pred"] - work["_true"])
        denom = work["_true"].abs().replace(0, np.nan)
        work["_within_10pct"] = ((work["_abs_error"] / denom) <= 0.1).fillna(False).astype(float)
        agg = work.groupby("_mode", as_index=False).agg(mae=("_abs_error", "mean"), within_10pct=("_within_10pct", "mean"))
        agg["_mode_display"] = agg["_mode"].map(display_route_label)
        agg = _sort_routes(agg, "_mode")
        axes[row][0].barh(agg["_mode_display"], agg["mae"], color=colors[: len(agg)], alpha=0.9)
        target_label = display_target_name(target_name)
        axes[row][0].set_title(f"{target_label}分模式 MAE")
        axes[row][0].set_xlabel("MAE")
        axes[row][0].grid(axis="x", alpha=0.25)
        axes[row][1].barh(agg["_mode_display"], agg["within_10pct"], color=colors[: len(agg)], alpha=0.9)
        axes[row][1].set_xlim(0, 1.05)
        axes[row][1].set_title(f"{target_label} 10%误差范围内比例")
        axes[row][1].set_xlabel("比例")
        axes[row][1].grid(axis="x", alpha=0.25)
        axes[row][0].invert_yaxis()
        axes[row][1].invert_yaxis()
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_data_direct_sources(raw: pd.DataFrame, config: DatasetConfig, out_dir: Path) -> list[str]:
    columns = proposed_columns_for_plot(raw, config)[:DATA_VIS_MAX_COLUMNS]
    table = prepare_route_time_table(raw, config, columns)
    if table.empty:
        return []
    cols = min(3, len(columns))
    rows = int(math.ceil(len(columns) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.4 * rows), squeeze=False)
    for idx, col in enumerate(columns):
        ax = axes[idx // cols][idx % cols]
        for route, one in iter_routes_sorted(table):
            ax.plot(one["_time_ratio"], one[col], lw=1.6, label=display_route_label(route))
        ax.set_title(display_feature_name(col))
        ax.set_xlabel("退化进程")
        ax.grid(alpha=0.25)
    for idx in range(len(columns), rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    axes[0][0].legend(fontsize=8, title="路径/模式")
    fig.suptitle(f"{config.display_name} 输入指标变化", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path = out_dir / f"figure_1_{config.key}_direct_sources_by_route.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [path.name]


def plot_data_derived_outputs(raw: pd.DataFrame, rul: pd.Series, hi: pd.Series, fault: pd.Series, config: DatasetConfig, out_dir: Path) -> list[str]:
    data = raw.copy()
    data["RUL"] = pd.Series(rul).to_numpy()
    data["HI"] = pd.Series(hi).to_numpy()
    data["fault_label"] = pd.Series(fault).to_numpy()
    columns = ["RUL", "HI", "fault_label"]
    table = prepare_route_time_table(data, config, columns)
    if table.empty:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), squeeze=False)
    for idx, col in enumerate(columns):
        ax = axes[0][idx]
        for route, one in iter_routes_sorted(table):
            ax.plot(one["_time_ratio"], one[col], lw=1.8, label=display_route_label(route))
        ax.set_title(display_feature_name(col))
        ax.set_xlabel("退化进程")
        ax.grid(alpha=0.25)
    axes[0][0].legend(fontsize=8, title="路径/模式")
    fig.suptitle(f"{config.display_name} 预测目标变化", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path = out_dir / f"figure_2_{config.key}_derived_outputs_by_route.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [path.name]


def plot_data_route_process(raw: pd.DataFrame, config: DatasetConfig, out_dir: Path) -> list[str]:
    columns = proposed_columns_for_plot(raw, config)
    table = prepare_route_time_table(raw, config, columns)
    if table.empty:
        return []
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for route, one in iter_routes_sorted(table):
        norm = pd.concat([normalize_series(one[col]) for col in columns], axis=1).mean(axis=1)
        ax.plot(one["_time_ratio"], norm, lw=2.0, label=display_route_label(route))
    ax.set_title(f"{config.display_name} 指标退化过程")
    ax.set_xlabel("退化进程")
    ax.set_ylabel("平均归一化指标")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, title="路径/模式")
    fig.tight_layout()
    path = out_dir / f"figure_3_{config.key}_route_indicators_process.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [path.name]


def plot_data_final_route_indicators(raw: pd.DataFrame, config: DatasetConfig, out_dir: Path) -> list[str]:
    columns = proposed_columns_for_plot(raw, config)[:DATA_VIS_MAX_COLUMNS]
    table = prepare_route_time_table(raw, config, columns)
    if table.empty:
        return []
    final = table.sort_values("_time_ratio").groupby("route", sort=False, as_index=False).tail(1)
    final = _sort_routes(final, "route")
    plot_data = final.set_index("route")[columns].apply(normalize_series)
    fig, ax = plt.subplots(figsize=(12, max(4.8, 0.55 * len(plot_data) + 2.5)))
    plot_data = plot_data.rename(columns={col: display_feature_name(col) for col in plot_data.columns})
    plot_data.index = [display_route_label(idx) for idx in plot_data.index]
    plot_data.plot(kind="barh", ax=ax, width=0.82)
    ax.set_title(f"{config.display_name} 末端指标对比")
    ax.set_xlabel("归一化末端值")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, ncol=2, title="指标")
    fig.tight_layout()
    path = out_dir / f"figure_4_{config.key}_final_route_indicators.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [path.name]


def plot_data_overall_degradation(raw: pd.DataFrame, hi: pd.Series, config: DatasetConfig, out_dir: Path) -> list[str]:
    data = raw.copy()
    data["_overall_degradation"] = 1.0 - pd.Series(hi).astype(float).to_numpy()
    table = prepare_route_time_table(data, config, ["_overall_degradation"])
    if table.empty:
        return []
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for route, one in iter_routes_sorted(table):
        ax.plot(one["_time_ratio"], one["_overall_degradation"], lw=2.0, label=display_route_label(route))
    ax.set_title(f"{config.display_name} 综合退化指数")
    ax.set_xlabel("退化进程")
    ax.set_ylabel("退化指数 1 - HI")
    ax.set_ylim(-0.04, 1.04)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, title="路径/模式")
    fig.tight_layout()
    path = out_dir / f"figure_5_{config.key}_overall_degradation_index.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [path.name]


def plot_dataset_visualizations(raw: pd.DataFrame, rul: pd.Series, hi: pd.Series, fault: pd.Series, config: DatasetConfig, out_dir: Path) -> list[str]:
    created = []
    created += plot_data_direct_sources(raw, config, out_dir)
    created += plot_data_derived_outputs(raw, rul, hi, fault, config, out_dir)
    created += plot_data_route_process(raw, config, out_dir)
    created += plot_data_final_route_indicators(raw, config, out_dir)
    created += plot_data_overall_degradation(raw, hi, config, out_dir)
    return created


def run_dense_single_unit_demo(
    dataset_key: str,
    config: DatasetConfig,
    out_dir: Path,
    preprocessor: TabularPreprocessor,
    forecast_pre: TabularPreprocessor,
    rul_model: ScaledEnsembleELMRegressor,
    hi_model: ScaledEnsembleELMRegressor,
    fault_model_params: dict[str, dict],
) -> list[str]:
    dense_file = DENSE_DEMO_FILES.get(dataset_key)
    if not dense_file:
        return []

    dense_path = config.root / dense_file
    if not dense_path.exists():
        return []

    dense_dir = out_dir / "dense_single_unit_demo"
    dense_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    dense_raw, dense_fault, dense_rul, dense_hi, dense_meta = load_domain_csv(config, dense_file)
    dense_raw = dense_raw.sort_values([config.group_col, config.time_col]).reset_index(drop=True)
    dense_fault = pd.Series(dense_fault).reset_index(drop=True)
    dense_rul = pd.Series(dense_rul).astype(float).reset_index(drop=True)
    dense_hi = pd.Series(dense_hi).astype(float).reset_index(drop=True)

    for filename in plot_dataset_visualizations(dense_raw, dense_rul, dense_hi, dense_fault, config, dense_dir):
        created.append(f"dense_single_unit_demo/{filename}")

    dense_pre = TabularPreprocessor(proposed_features_only=PROPOSED_FEATURES_ONLY)
    dense_features = dense_pre.build_features(dense_raw, config)
    for col in preprocessor.feature_columns:
        if col not in dense_features.columns:
            dense_features[col] = 0.0
    dense_features = dense_features[preprocessor.feature_columns]

    dense_x, dense_rul_y, dense_future_meta = make_future_targets(dense_features, dense_raw, dense_rul, config, FUTURE_STEPS)
    _, dense_hi_y, _ = make_future_targets(dense_features, dense_raw, dense_hi, config, FUTURE_STEPS)
    _, dense_fault_y, _ = make_future_targets(dense_features, dense_raw, dense_fault.astype(int), config, FUTURE_STEPS)

    x_dense = forecast_pre.transform(dense_x)
    dense_rul_pred = rul_model.predict(x_dense)
    if dense_rul_pred.ndim == 1:
        dense_rul_pred = dense_rul_pred.reshape(-1, 1)
    dense_rul_pred = np.clip(dense_rul_pred, 0.0, float(np.nanmax(dense_rul)))

    dense_hi_pred = hi_model.predict(x_dense)
    if dense_hi_pred.ndim == 1:
        dense_hi_pred = dense_hi_pred.reshape(-1, 1)
    dense_hi_pred = np.clip(dense_hi_pred, 0.0, 1.0)

    dense_fault_table = dense_future_meta.reset_index(drop=True).copy()
    dense_fault_metrics = {}
    for col_idx, step in enumerate(FUTURE_STEPS):
        true_fault = dense_fault_y[f"step_{step}"].astype(int).to_numpy()
        fault_params = fault_model_params.get(f"step_{step}", {})
        threshold = float(fault_params.get("threshold", HEALTH_FAULT_THRESHOLD))
        if str(fault_params.get("model_type", "")).startswith("rul_threshold"):
            pred_fault = (dense_rul_pred[:, col_idx] <= threshold).astype(int)
        else:
            pred_fault = (dense_hi_pred[:, col_idx] <= threshold).astype(int)
        step_metrics = classification_metrics(true_fault, pred_fault)
        dense_fault_metrics[f"step_{step}"] = step_metrics
        dense_fault_table[f"true_fault_step_{step}"] = true_fault
        dense_fault_table[f"pred_fault_step_{step}"] = pred_fault
        dense_fault_table[f"true_RUL_step_{step}"] = dense_rul_y[f"step_{step}"].to_numpy(dtype=float)
        dense_fault_table[f"pred_RUL_step_{step}"] = dense_rul_pred[:, col_idx]

    dense_cm_name = f"dense_ELM_{dataset_key}_fault_confusion_matrices.png"
    plot_confusion_matrices_by_step(
        dense_fault_metrics,
        dense_dir / dense_cm_name,
        f"{config.display_name} 密集样本故障预测混淆矩阵",
    )
    created.append(f"dense_single_unit_demo/{dense_cm_name}")
    dense_metrics_name = f"dense_ELM_{dataset_key}_fault_metrics_by_step.png"
    plot_fault_metrics_by_step(
        dense_fault_metrics,
        dense_dir / dense_metrics_name,
        f"{config.display_name} 密集样本故障预测分步指标",
    )
    created.append(f"dense_single_unit_demo/{dense_metrics_name}")
    dense_fault_table.to_csv(dense_dir / f"dense_ELM_{dataset_key}_fault_future_predictions.csv", index=False, encoding="utf-8-sig")

    dense_reg_metrics = {"RUL": {}, "HI": {}}
    dense_reg_tables = []
    for col_idx, step in enumerate(FUTURE_STEPS):
        dense_reg_metrics["RUL"][f"step_{step}"] = regression_metrics(dense_rul_y[f"step_{step}"].to_numpy(dtype=float), dense_rul_pred[:, col_idx])
        dense_reg_metrics["HI"][f"step_{step}"] = regression_metrics(dense_hi_y[f"step_{step}"].to_numpy(dtype=float), dense_hi_pred[:, col_idx])

    for target_name, y_true_df, y_pred in (("RUL", dense_rul_y, dense_rul_pred), ("HI", dense_hi_y, dense_hi_pred)):
        y_true = y_true_df.to_numpy(dtype=float)
        table = build_original_style_prediction_table(dense_future_meta, y_true, y_pred, target_name, FUTURE_STEPS)
        table["target"] = target_name
        dense_reg_tables.append(table)

        multistep_name = f"dense_elm_{target_name.lower()}_prediction_{dataset_key}_multistep.png"
        plot_multistep_predictions_original_style(
            y_true,
            y_pred,
            dense_dir / multistep_name,
            target_name,
            FUTURE_STEPS,
            n_samples=min(120, len(y_true)),
        )
        created.append(f"dense_single_unit_demo/{multistep_name}")

    pd.concat(dense_reg_tables, ignore_index=True).to_csv(
        dense_dir / f"dense_ELM_{dataset_key}_RUL_HI_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dense_primary_targets = {
        "RUL": (dense_rul_y[f"step_{FUTURE_STEPS[0]}"].to_numpy(dtype=float), dense_rul_pred[:, 0]),
        "HI": (dense_hi_y[f"step_{FUTURE_STEPS[0]}"].to_numpy(dtype=float), dense_hi_pred[:, 0]),
    }
    dense_scatter_name = "dense_elm_rul_hi_prediction_scatter_error.png"
    plot_dual_target_scatter_error(
        dense_primary_targets,
        dense_dir / dense_scatter_name,
        f"{config.display_name} 密集样本 RUL 与 HI 预测误差，t+{FUTURE_STEPS[0]}",
    )
    created.append(f"dense_single_unit_demo/{dense_scatter_name}")
    dense_trajectory_name = "dense_elm_rul_hi_prediction_trajectories.png"
    plot_dual_target_trajectories(
        dense_future_meta,
        dense_primary_targets,
        dense_dir / dense_trajectory_name,
        f"{config.display_name} 密集样本 RUL 与 HI 代表性预测轨迹，t+{FUTURE_STEPS[0]}",
    )
    created.append(f"dense_single_unit_demo/{dense_trajectory_name}")
    dense_mode_name = "dense_elm_rul_hi_prediction_mode_metrics.png"
    plot_dual_target_mode_metrics(
        dense_future_meta,
        dense_primary_targets,
        dense_dir / dense_mode_name,
        f"{config.display_name} 密集样本 RUL 与 HI 分模式指标，t+{FUTURE_STEPS[0]}",
    )
    created.append(f"dense_single_unit_demo/{dense_mode_name}")
    save_json(
        dense_dir / f"dense_ELM_{dataset_key}_demo_summary.json",
        {
            "dataset": dataset_key,
            "dense_file": str(dense_path),
            "rows": int(len(dense_raw)),
            "groups": int(dense_raw[config.group_col].nunique()) if config.group_col in dense_raw.columns else 1,
            "fault_metrics": dense_fault_metrics,
            "RUL_HI_metrics": dense_reg_metrics,
            "plot_files": created,
            "note": "Dense single-unit data is used for visualization and post-training demonstration only; it is not added to the training split.",
        },
    )
    return created


def run_dataset(dataset_key: str, requested_name: str = DATASET_NAME) -> dict:
    config = DATASET_CONFIGS[dataset_key]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = RESULT_ROOT / f"ELM_{dataset_key}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Dataset: {dataset_key} - {config.display_name}")
    print("=" * 80)

    raw, fault, rul, hi, meta = load_dataset(dataset_key, requested_name)
    raw = raw.sort_values([config.group_col, config.time_col]).reset_index(drop=True) if config.group_col in raw.columns else raw.reset_index(drop=True)
    # Extract targets from the sorted raw DataFrame to avoid index misalignment.
    # The old code used fault/rul/hi from before the re-sort, causing RUL and HI
    # values to be assigned to wrong degradation levels (e.g. normal showing RUL≈0).
    rul = raw["RUL"].astype(float)
    hi = raw["HI"].astype(float)
    if dataset_key in {"sensitivity", "image_quality"}:
        # Keep the dynamic threshold-based fault label returned by load_domain_csv.
        # binary_label is a route-level normal/degraded flag and would become a flat line.
        fault = pd.Series(fault).astype(int).reset_index(drop=True)
    elif dataset_key == "sifuqi":
        fault = (raw["HI"] <= SERVO_WARNING_HI_THRESHOLD).astype(int)
    elif dataset_key == "zhilengji":
        fault = (raw["HI"] <= COOLER_WARNING_HI_THRESHOLD).astype(int)
    elif dataset_key == "cmapss":
        fault = (raw["RUL"] <= FAULT_RUL_THRESHOLD).astype(int)
    else:
        fault = pd.Series(0, index=raw.index, dtype=int)

    preprocessor = TabularPreprocessor(proposed_features_only=PROPOSED_FEATURES_ONLY)
    features = preprocessor.build_features(raw, config)
    created_plot_files = plot_dataset_visualizations(raw, rul, hi, fault, config, out_dir)

    future_x, future_rul_y, future_meta = make_future_targets(features, raw, rul, config, FUTURE_STEPS)
    _, future_hi_y, _ = make_future_targets(features, raw, hi, config, FUTURE_STEPS)
    _, future_fault_y, _ = make_future_targets(features, raw, fault.astype(int), config, FUTURE_STEPS)
    if len(future_x) > MAX_REGRESSION_ROWS:
        sample_idx = np.linspace(0, len(future_x) - 1, MAX_REGRESSION_ROWS).astype(int)
        future_x = future_x.iloc[sample_idx].reset_index(drop=True)
        future_rul_y = future_rul_y.iloc[sample_idx].reset_index(drop=True)
        future_hi_y = future_hi_y.iloc[sample_idx].reset_index(drop=True)
        future_fault_y = future_fault_y.iloc[sample_idx].reset_index(drop=True)
        future_meta = future_meta.iloc[sample_idx].reset_index(drop=True)

    split_labels = future_fault_y[f"step_{FUTURE_STEPS[0]}"].astype(int)
    train_idx, test_idx, split_name = split_forecast_indices(split_labels, future_meta)
    train_groups = set(future_meta.iloc[train_idx]["group"].astype(str)) if "group" in future_meta.columns else set()
    test_groups = set(future_meta.iloc[test_idx]["group"].astype(str)) if "group" in future_meta.columns else set()
    split_meta = {
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_groups": int(len(train_groups)),
        "test_groups": int(len(test_groups)),
        "group_overlap": int(len(train_groups & test_groups)),
    }

    forecast_pre = TabularPreprocessor(proposed_features_only=PROPOSED_FEATURES_ONLY)
    forecast_pre.feature_columns = preprocessor.feature_columns
    x_train = forecast_pre.fit_transform(future_x.iloc[train_idx])
    x_test = forecast_pre.transform(future_x.iloc[test_idx])

    y_rul_train = future_rul_y.iloc[train_idx].to_numpy(dtype=float)
    y_rul_test = future_rul_y.iloc[test_idx].to_numpy(dtype=float)
    rul_model, rul_params = tune_regressor(x_train, y_rul_train)
    rul_pred = rul_model.predict(x_test)
    if rul_pred.ndim == 1:
        rul_pred = rul_pred.reshape(-1, 1)
    rul_pred = np.clip(rul_pred, 0.0, float(np.nanmax(rul)))
    rul_train_pred = rul_model.predict(x_train)
    if rul_train_pred.ndim == 1:
        rul_train_pred = rul_train_pred.reshape(-1, 1)
    rul_train_pred = np.clip(rul_train_pred, 0.0, float(np.nanmax(rul)))

    y_hi_train = future_hi_y.iloc[train_idx].to_numpy(dtype=float)
    y_hi_test = future_hi_y.iloc[test_idx].to_numpy(dtype=float)
    hi_model, hi_params = tune_regressor(x_train, y_hi_train)
    hi_pred = hi_model.predict(x_test)
    if hi_pred.ndim == 1:
        hi_pred = hi_pred.reshape(-1, 1)
    hi_pred = np.clip(hi_pred, 0.0, 1.0)
    hi_train_pred = hi_model.predict(x_train)
    if hi_train_pred.ndim == 1:
        hi_train_pred = hi_train_pred.reshape(-1, 1)
    hi_train_pred = np.clip(hi_train_pred, 0.0, 1.0)

    fault_models: dict[str, ELMClassifier] = {}
    fault_model_params: dict[str, dict] = {}
    fault_prediction_metrics = {}
    fault_prediction_table = future_meta.iloc[test_idx].reset_index(drop=True).copy()
    for col_idx, step in enumerate(FUTURE_STEPS):
        y_fault_train = future_fault_y.iloc[train_idx][f"step_{step}"].astype(int).to_numpy()
        true_fault = future_fault_y.iloc[test_idx][f"step_{step}"].astype(int).to_numpy()
        if dataset_key == "cmapss":
            threshold, threshold_meta = calibrate_numeric_threshold(
                rul_train_pred[:, col_idx],
                y_fault_train,
                direction="le",
            )
            pred_fault = (rul_pred[:, col_idx] <= threshold).astype(int)
            fault_params = {"model_type": "rul_threshold_from_elm_regression", "threshold": threshold, **threshold_meta}
        else:
            threshold, threshold_meta = calibrate_numeric_threshold(
                hi_train_pred[:, col_idx],
                y_fault_train,
                direction="le",
            )
            pred_fault = (hi_pred[:, col_idx] <= threshold).astype(int)
            fault_params = {"model_type": "hi_threshold_from_elm_regression", "threshold": threshold, **threshold_meta}
        fault_model_params[f"step_{step}"] = fault_params
        step_metrics = classification_metrics(true_fault, pred_fault)
        fault_prediction_metrics[f"step_{step}"] = step_metrics
        fault_prediction_table[f"true_fault_step_{step}"] = true_fault
        fault_prediction_table[f"pred_fault_step_{step}"] = pred_fault
        fault_prediction_table[f"true_RUL_step_{step}"] = y_rul_test[:, col_idx]
        fault_prediction_table[f"pred_RUL_step_{step}"] = rul_pred[:, col_idx]

    cls_metrics = fault_prediction_metrics[f"step_{FUTURE_STEPS[0]}"]
    fault_cm_name = f"ELM_{dataset_key}_fault_confusion_matrices.png"
    plot_confusion_matrices_by_step(
        fault_prediction_metrics,
        out_dir / fault_cm_name,
        f"{config.display_name} 故障预测混淆矩阵",
    )
    created_plot_files.append(fault_cm_name)
    fault_metrics_name = f"ELM_{dataset_key}_fault_metrics_by_step.png"
    plot_fault_metrics_by_step(
        fault_prediction_metrics,
        out_dir / fault_metrics_name,
        f"{config.display_name} 故障预测分步指标",
    )
    created_plot_files.append(fault_metrics_name)
    fault_prediction_table.to_csv(out_dir / f"ELM_{dataset_key}_fault_future_predictions.csv", index=False, encoding="utf-8-sig")

    reg_results = {"RUL": {}, "HI": {}}
    reg_prediction_tables = []
    for col_idx, step in enumerate(FUTURE_STEPS):
        reg_results["RUL"][f"step_{step}"] = regression_metrics(y_rul_test[:, col_idx], rul_pred[:, col_idx])
        reg_results["HI"][f"step_{step}"] = regression_metrics(y_hi_test[:, col_idx], hi_pred[:, col_idx])

    for target_name, y_true, y_pred in (("RUL", y_rul_test, rul_pred), ("HI", y_hi_test, hi_pred)):
        original_table = build_original_style_prediction_table(
            future_meta.iloc[test_idx],
            y_true,
            y_pred,
            target_name,
            FUTURE_STEPS,
        )
        original_table.to_csv(
            out_dir / f"elm_predictions_{dataset_key}_{target_name}_multistep.csv",
            index=False,
            encoding="utf-8-sig",
        )
        long_table = original_table.copy()
        long_table["target"] = target_name
        reg_prediction_tables.append(long_table)

        plot_multistep_predictions_original_style(
            y_true,
            y_pred,
            out_dir / f"elm_{target_name.lower()}_prediction_{dataset_key}_multistep.png",
            target_name,
            FUTURE_STEPS,
        )
        created_plot_files.append(f"elm_{target_name.lower()}_prediction_{dataset_key}_multistep.png")


    primary_step = FUTURE_STEPS[0]
    primary_targets = {
        "RUL": (y_rul_test[:, 0], rul_pred[:, 0]),
        "HI": (y_hi_test[:, 0], hi_pred[:, 0]),
    }
    paired_scatter_name = "elm_rul_hi_prediction_scatter_error.png"
    plot_dual_target_scatter_error(
        primary_targets,
        out_dir / paired_scatter_name,
        f"{config.display_name} RUL 与 HI 预测误差，t+{primary_step}",
    )
    created_plot_files.append(paired_scatter_name)
    paired_trajectory_name = "elm_rul_hi_prediction_trajectories.png"
    plot_dual_target_trajectories(
        future_meta.iloc[test_idx].reset_index(drop=True),
        primary_targets,
        out_dir / paired_trajectory_name,
        f"{config.display_name} RUL 与 HI 代表性预测轨迹，t+{primary_step}",
    )
    created_plot_files.append(paired_trajectory_name)
    paired_mode_name = "elm_rul_hi_prediction_mode_metrics.png"
    plot_dual_target_mode_metrics(
        future_meta.iloc[test_idx].reset_index(drop=True),
        primary_targets,
        out_dir / paired_mode_name,
        f"{config.display_name} RUL 与 HI 分模式预测指标，t+{primary_step}",
    )
    created_plot_files.append(paired_mode_name)

    pd.concat(reg_prediction_tables, ignore_index=True).to_csv(
        out_dir / f"ELM_{dataset_key}_RUL_HI_predictions.csv", index=False, encoding="utf-8-sig"
    )

    created_plot_files += run_dense_single_unit_demo(
        dataset_key,
        config,
        out_dir,
        preprocessor,
        forecast_pre,
        rul_model,
        hi_model,
        fault_model_params,
    )

    model_params = {
        "rul_model": rul_params,
        "hi_model": hi_params,
        "fault_models": fault_model_params,
    }
    primary_step_key = f"step_{FUTURE_STEPS[0]}"
    primary_rul_prediction_accuracy = reg_results["RUL"][primary_step_key]["prediction_accuracy_percent"]
    primary_hi_prediction_accuracy = reg_results["HI"][primary_step_key]["prediction_accuracy_percent"]

    summary = {
        "dataset": dataset_key,
        "display_name": config.display_name,
        "description": config.description,
        "rows_used": int(len(features)),
        "feature_count": int(len(preprocessor.feature_columns)),
        "proposed_features_only": bool(PROPOSED_FEATURES_ONLY),
        "plot_files": created_plot_files,
        "split_mode": split_name,
        "split_meta": split_meta,
        "test_size": TEST_SIZE,
        "fault_metrics": cls_metrics,
        "future_fault_metrics": fault_prediction_metrics,
        "RUL_HI_metrics": reg_results,
        "model_params": model_params,
        "future_fault_model_params": model_params["fault_models"],
        "dataset_meta": meta,
        "feature_columns": preprocessor.feature_columns,
        "prediction_accuracy_formula": "(1 - mean(abs(y_pred - y_true) / (max(y_true) - min(y_true)))) * 100%",
        "relative_prediction_accuracy_formula": "(1 - mean(abs(y_pred - y_true) / abs(y_true))) * 100%, excluding zero true values",
        "primary_RUL_prediction_accuracy_percent": primary_rul_prediction_accuracy,
        "primary_HI_prediction_accuracy_percent": primary_hi_prediction_accuracy,
        "fault_classification_accuracy": cls_metrics["accuracy"],
        "HI_prediction_accuracy_requirement_met": bool(primary_hi_prediction_accuracy >= 90.0),
        "RUL_prediction_accuracy_requirement_met": bool(primary_rul_prediction_accuracy >= 90.0),
    }
    save_json(out_dir / f"ELM_{dataset_key}_summary.json", summary)

    txt_lines = [
        "ELM unified fault prediction, RUL prediction and HI estimation",
        "=" * 72,
        f"Dataset: {dataset_key} ({config.display_name})",
        f"Rows used: {len(features)}",
        f"Feature count: {len(preprocessor.feature_columns)}",
        f"Proposed features only: {PROPOSED_FEATURES_ONLY}",
        f"Split: {split_name}, train/test={1 - TEST_SIZE:.2f}/{TEST_SIZE:.2f}",
        f"Group split: train_groups={split_meta['train_groups']}, test_groups={split_meta['test_groups']}, overlap={split_meta['group_overlap']}",
        "",
        f"Formula-based Prediction Accuracy, primary horizon t+{FUTURE_STEPS[0]}:",
        "Accuracy = (1 - mean(abs(pred - true) / abs(true))) * 100%",
        f"RUL Prediction Accuracy: {primary_rul_prediction_accuracy:.4f}%",
        f"HI Prediction Accuracy: {primary_hi_prediction_accuracy:.4f}%",
        "",
        f"Fault Prediction Metrics, primary horizon t+{FUTURE_STEPS[0]}:",
        f"Fault Classification Accuracy: {cls_metrics['accuracy']:.4f}",
        f"Balanced Accuracy: {cls_metrics['balanced_accuracy']:.4f}",
        f"Precision: {cls_metrics['precision']:.4f}",
        f"Recall: {cls_metrics['recall']:.4f}",
        f"F1: {cls_metrics['f1']:.4f}",
        f"Fault Precision: {cls_metrics['fault_precision']:.4f}",
        f"Fault Recall: {cls_metrics['fault_recall']:.4f}",
        f"Fault F1: {cls_metrics['fault_f1']:.4f}",
        f"Specificity: {cls_metrics['specificity']:.4f}",
        f"Macro F1: {cls_metrics['macro_f1']:.4f}",
        f"HI Prediction Accuracy >= 90%: {primary_hi_prediction_accuracy >= 90.0}",
        f"RUL Prediction Accuracy >= 90%: {primary_rul_prediction_accuracy >= 90.0}",
        "Fault Model: independent ELM classifiers for each future horizon",
        "",
        "RUL and HI Future Prediction Metrics:",
        json.dumps(reg_results, ensure_ascii=False, indent=2),
        "",
        "All Future Fault Prediction Metrics:",
        json.dumps(fault_prediction_metrics, ensure_ascii=False, indent=2),
        "",
        "Model Parameters:",
        json.dumps(model_params, ensure_ascii=False, indent=2),
        "",
        "Dataset Metadata:",
        json.dumps(meta, ensure_ascii=False, indent=2),
        "",
        "Classification Report:",
        cls_metrics["classification_report"],
    ]
    (out_dir / f"ELM_{dataset_key}_report.txt").write_text("\n".join(txt_lines), encoding="utf-8")

    one_row = {
        "dataset": dataset_key,
        "RUL_prediction_accuracy_percent": primary_rul_prediction_accuracy,
        "HI_prediction_accuracy_percent": primary_hi_prediction_accuracy,
        "fault_classification_accuracy": cls_metrics["accuracy"],
        "fault_balanced_accuracy": cls_metrics["balanced_accuracy"],
        "fault_weighted_precision": cls_metrics["precision"],
        "fault_weighted_recall": cls_metrics["recall"],
        "fault_weighted_f1": cls_metrics["f1"],
        "fault_precision": cls_metrics["fault_precision"],
        "fault_recall": cls_metrics["fault_recall"],
        "fault_f1": cls_metrics["fault_f1"],
        "specificity": cls_metrics["specificity"],
        "macro_f1": cls_metrics["macro_f1"],
        "HI_prediction_accuracy_requirement_met": primary_hi_prediction_accuracy >= 90.0,
        "RUL_prediction_accuracy_requirement_met": primary_rul_prediction_accuracy >= 90.0,
        "feature_count": len(preprocessor.feature_columns),
        "rows_used": len(features),
        "train_groups": split_meta["train_groups"],
        "test_groups": split_meta["test_groups"],
        "group_overlap": split_meta["group_overlap"],
        "hidden_nodes": rul_params["hidden_nodes"],
        "activation": rul_params["activation"],
        "regularization": rul_params["regularization"],
        "fault_model_type": "threshold_on_elm_regression_forecast",
        "result_dir": str(out_dir),
    }
    for target_name, target_metrics in reg_results.items():
        for step, vals in target_metrics.items():
            for metric_name, val in vals.items():
                one_row[f"{target_name}_{step}_{metric_name}"] = val
    for step, vals in fault_prediction_metrics.items():
        for metric_name, val in vals.items():
            if metric_name in {"confusion_matrix", "classification_report"}:
                continue
            one_row[f"fault_{step}_{metric_name}"] = val
    pd.DataFrame([one_row]).to_csv(out_dir / f"ELM_{dataset_key}_metrics.csv", index=False, encoding="utf-8-sig")

    print(f"RUL Prediction Accuracy: {primary_rul_prediction_accuracy:.4f}%")
    print(f"HI Prediction Accuracy: {primary_hi_prediction_accuracy:.4f}%")
    print(f"Fault Classification Accuracy: {cls_metrics['accuracy']:.4f}")
    print(f"Fault F1: {cls_metrics['fault_f1']:.4f}")
    print(f"Result directory: {out_dir}")
    return one_row


def elm(
    dataset=DATASET_NAME,
    split=SPLIT_MODE,
    proposed_features_only=PROPOSED_FEATURES_ONLY,
    **kwargs,
) -> dict:
    """
    按算法平台规范运行ELM故障预测、RUL预测和HI预测。
    :param dataset: 数据集名称，支持sifuqi、zhilengji、sensitivity、image_quality、cmapss或all
    :param split: 数据划分方式，random表示随机划分，temporal表示按时间划分
    :param proposed_features_only: 是否只使用预设退化指标特征
    :param kwargs: 算法平台保留扩展参数
    :return: 包含compute_res计算结果和summary_path汇总文件路径的字典
    """
    global SPLIT_MODE, PROPOSED_FEATURES_ONLY

    # %% 通用设置
    SPLIT_MODE = split
    PROPOSED_FEATURES_ONLY = proposed_features_only

    if "elm_core" in globals():
        elm_core.SPLIT_MODE = split
        elm_core.PROPOSED_FEATURES_ONLY = proposed_features_only

    # %% 数据集选择与算法执行
    selected = resolve_dataset(dataset)
    if selected == "all":
        rows = []
        dataset_keys = ("sifuqi", "zhilengji", "sensitivity", "image_quality")
        if not PROPOSED_FEATURES_ONLY:
            dataset_keys = dataset_keys + ("cmapss",)
        for key in dataset_keys:
            rows.append(run_dataset(key, dataset))
        RESULT_ROOT.mkdir(parents=True, exist_ok=True)
        summary_path = RESULT_ROOT / f"ELM_all_{datetime.now().strftime('%Y%m%d_%H%M')}_metrics.csv"
        pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"All-dataset summary saved to: {summary_path}")
        return {"compute_res": rows, "summary_path": str(summary_path)}

    compute_res = run_dataset(selected, dataset)
    return {"compute_res": compute_res, "summary_path": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified ELM for multi-step HI, RUL and independent fault forecasting.")
    parser.add_argument("--dataset", default=DATASET_NAME, help="sifuqi / zhilengji / sensitivity / image_quality / cmapss / all")
    parser.add_argument("--split", default=SPLIT_MODE, choices=["random", "temporal"])
    parser.add_argument(
        "--proposed-features-only",
        action="store_true",
        help="Use only the proposed degradation indicators as input features.",
    )
    args = parser.parse_args()

    # %% 平台入口复用
    elm(**vars(args))


if __name__ == "__main__":
    main()
