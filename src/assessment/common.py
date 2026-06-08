# -*- coding: UTF-8 -*-
from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from config import DATASET_ROOT, SOURCE_SCRIPT_DIR


SCRIPT_DIR = SOURCE_SCRIPT_DIR
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_ROOT = PROJECT_ROOT / "光电探测项目仿真数据集"
LOCAL_DATA_ROOT = DATASET_ROOT

LEVEL_NAMES = {
    1: "I_健康",
    2: "II_轻度退化",
    3: "III_中度退化",
    4: "IV_重度退化",
    5: "V_失效或近失效",
}

LEVEL_CENTER_G = {1: 0.05, 2: 0.175, 3: 0.325, 4: 0.50, 5: 0.80}
STATE_NAMES = ["healthy", "mild", "moderate", "severe", "failure"]

COMPONENT_WEIGHTS = {
    "temperature_control": 0.20,
    "sensitivity": 0.30,
    "image_quality": 0.25,
    "servo_tracking": 0.25,
}
COMPONENT_DISPLAY_NAMES = {
    "temperature_control": "探测器",
    "sensitivity": "信号处理机",
    "image_quality": "缓冲驱动器",
    "servo_tracking": "伺服控制器",
}
METRIC_DISPLAY_NAMES = {
    "temperature_control": "温控性能",
    "sensitivity": "灵敏度",
    "image_quality": "成像质量",
    "servo_tracking": "伺服跟踪",
}
CORE_COMPONENTS = ["sensitivity", "image_quality", "servo_tracking"]
COOLER_HI_COMPONENTS = {
    "T_stable_K": {"fail": 82.0, "weight": 0.40},
    "t_cool_hours": {"fail": 1.0, "weight": 0.35},
    "sigma_T_K": {"fail": 2.0, "weight": 0.25},
}
HI_DEFINITIONS = {
    "temperature_control": "探测器-温控性能：HI = 100 * (1 - G)，G 由 T_stable_K、t_cool_hours、sigma_T_K 加权归一化得到。",
    "sensitivity": "信号处理机-灵敏度：HI = 100 * health_index 或 sensitivity_health，G = 1 - HI/100。",
    "image_quality": "缓冲驱动器-成像质量：HI = 100 * health_index 或 image_quality_health，G = 1 - HI/100。",
    "servo_tracking": "伺服控制器-伺服跟踪：HI = 100 * (1 - target_degradation)。",
    "system": "系统级：由四类设备级指标退化度加权融合，并结合故障链规则得到系统退化度；系统 HI = 100 * (1 - 系统退化度)。",
}

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class ComponentData:
    name: str
    frame: pd.DataFrame
    feature_cols: list[str]
    baseline_mask: pd.Series


def component_display_name(component: str) -> str:
    return COMPONENT_DISPLAY_NAMES.get(component, component)


def metric_display_name(component: str) -> str:
    return METRIC_DISPLAY_NAMES.get(component, component)


def device_metric_label(component: str) -> str:
    return f"{component_display_name(component)}（{metric_display_name(component)}）"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_pickle(path: Path, obj) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def add_normalized_time(df: pd.DataFrame, unit_col: str = "unit", time_col: str = "time") -> pd.DataFrame:
    out = df.sort_values([unit_col, time_col]).copy()
    parts = []
    for _, g in out.groupby(unit_col, sort=False):
        g = g.copy()
        t = g[time_col].to_numpy(dtype=float)
        span = float(t.max() - t.min()) if len(t) > 1 else 0.0
        if span <= 0:
            g["time_norm"] = np.linspace(0.0, 1.0, len(g)) if len(g) > 1 else 0.0
        else:
            g["time_norm"] = (t - t.min()) / span
        parts.append(g)
    return pd.concat(parts, axis=0).reset_index(drop=True)


def degradation_to_level(g: float) -> int:
    g = float(np.clip(g, 0.0, 1.0))
    if g < 0.10:
        return 1
    if g < 0.25:
        return 2
    if g < 0.40:
        return 3
    if g < 0.60:
        return 4
    return 5


def level_to_degradation(level: int) -> float:
    return LEVEL_CENTER_G[int(level)]


def calibrate_component_degradation(component: str, df: pd.DataFrame, model_degradation: np.ndarray) -> np.ndarray:
    model_g = pd.Series(model_degradation, index=df.index).astype(float).clip(0.0, 1.0)
    domain_g = component_domain_degradation(component, df)
    if domain_g is None:
        return model_g.to_numpy(dtype=float)

    domain_g = pd.Series(domain_g, index=df.index).astype(float).clip(0.0, 1.0)
    if component in {"sensitivity", "image_quality"}:
        calibrated = 0.15 * model_g + 0.85 * domain_g
    elif component == "temperature_control":
        calibrated = 0.25 * model_g + 0.75 * domain_g
    elif component == "servo_tracking":
        calibrated = 0.30 * model_g + 0.70 * domain_g
    else:
        calibrated = model_g
    return calibrated.clip(0.0, 1.0).to_numpy(dtype=float)


def health_to_degradation(hi: pd.Series | np.ndarray) -> pd.Series:
    values = pd.Series(hi).astype(float).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    if values.max() > 1.5:
        values = values / 100.0
    return (1.0 - values.clip(0.0, 1.0)).clip(0.0, 1.0)


def compute_temperature_degradation(df: pd.DataFrame) -> np.ndarray | None:
    if not all(col in df.columns for col in COOLER_HI_COMPONENTS):
        return None
    work = df.sort_values(["unit", "time"]).copy()
    degradation = pd.Series(0.0, index=work.index, dtype=float)
    for col, spec in COOLER_HI_COMPONENTS.items():
        values = pd.to_numeric(work[col], errors="coerce")
        start = values.groupby(work["unit"]).transform("first")
        denom = (float(spec["fail"]) - start).replace(0, np.nan)
        component_g = ((values - start) / denom).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        degradation = degradation.add(float(spec["weight"]) * component_g.clip(0.0, 1.5), fill_value=0.0)
    return degradation.clip(0.0, 1.0).reindex(df.index).to_numpy(dtype=float)


def component_domain_degradation(component: str, df: pd.DataFrame) -> np.ndarray | None:
    if component == "temperature_control":
        return compute_temperature_degradation(df)
    if component == "sensitivity":
        if "sensitivity_health" in df.columns:
            return health_to_degradation(df["sensitivity_health"]).reindex(df.index).to_numpy(dtype=float)
        if "health_index" in df.columns:
            return health_to_degradation(df["health_index"]).reindex(df.index).to_numpy(dtype=float)
    if component == "image_quality":
        if "image_quality_health" in df.columns:
            return health_to_degradation(df["image_quality_health"]).reindex(df.index).to_numpy(dtype=float)
        if "health_index" in df.columns:
            return health_to_degradation(df["health_index"]).reindex(df.index).to_numpy(dtype=float)
        if "physical_degradation_index" in df.columns:
            return pd.to_numeric(df["physical_degradation_index"], errors="coerce").fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=float)
    return None


def component_truth_degradation(component: str, df: pd.DataFrame) -> np.ndarray | None:
    if component == "servo_tracking" and "target_degradation" in df.columns:
        return pd.to_numeric(df["target_degradation"], errors="coerce").fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=float)
    return component_domain_degradation(component, df)


def compute_servo_tracking_degradation(df: pd.DataFrame) -> np.ndarray | None:
    az_col = "azimuth_error_abs_mean" if "azimuth_error_abs_mean" in df.columns else "azimuth_error_rms"
    pitch_col = "pitch_error_abs_mean" if "pitch_error_abs_mean" in df.columns else "pitch_error_rms"
    if az_col not in df.columns or pitch_col not in df.columns:
        return None
    az = pd.to_numeric(df[az_col], errors="coerce").abs().fillna(0.0)
    pitch = pd.to_numeric(df[pitch_col], errors="coerce").abs().fillna(0.0)
    az_g = (az / 2.0).clip(0.0, 1.0)
    pitch_g = (pitch / 2.0).clip(0.0, 1.0)
    tracking_g = np.maximum(az_g, pitch_g)
    if "vibration_std" in df.columns:
        vib = pd.to_numeric(df["vibration_std"], errors="coerce").fillna(0.0)
        vib_span = float(vib.quantile(0.95) - vib.quantile(0.05))
        if vib_span > 0:
            vib_g = ((vib - vib.quantile(0.05)) / vib_span).clip(0.0, 1.0)
            tracking_g = 0.85 * tracking_g + 0.15 * vib_g
    return pd.Series(tracking_g, index=df.index).clip(0.0, 1.0).to_numpy(dtype=float)


def prepare_component_truth(component: str, df: pd.DataFrame) -> pd.DataFrame:
    domain_g = component_truth_degradation(component, df)
    if domain_g is None:
        return df.copy()
    return add_health_truth(df, domain_g)


def add_health_truth(df: pd.DataFrame, degradation: pd.Series | np.ndarray) -> pd.DataFrame:
    out = df.copy()
    out["true_degradation"] = pd.Series(degradation, index=out.index).astype(float).clip(0.0, 1.0)
    out["true_health_index"] = 100.0 * (1.0 - out["true_degradation"])
    out["true_level"] = out["true_degradation"].map(degradation_to_level).astype(int)
    out["true_state"] = out["true_level"].map(LEVEL_NAMES)
    return out


def sanitize_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median())
        if out[col].isna().any():
            out[col] = out[col].fillna(0.0)
    return out


def aggregate_servo_file(path: Path, stage: str, stage_index: int, window_seconds: float = 1.0) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["bucket"] = np.floor(df["timestamp"] / window_seconds).astype(int)
    df["azimuth_error_abs"] = df["azimuth_error"].abs()
    df["pitch_error_abs"] = df["pitch_error"].abs()
    df["azimuth_error_sq"] = df["azimuth_error"] ** 2
    df["pitch_error_sq"] = df["pitch_error"] ** 2
    agg = (
        df.groupby("bucket")
        .agg(
            azimuth_error_abs_mean=("azimuth_error_abs", "mean"),
            pitch_error_abs_mean=("pitch_error_abs", "mean"),
            azimuth_error_rms=("azimuth_error_sq", lambda x: float(np.sqrt(np.mean(x)))),
            pitch_error_rms=("pitch_error_sq", lambda x: float(np.sqrt(np.mean(x)))),
            azimuth_current_mean=("azimuth_current", "mean"),
            pitch_current_mean=("pitch_current", "mean"),
            temperature_mean=("temperature", "mean"),
            vibration_mean=("vibration", "mean"),
            vibration_std=("vibration", "std"),
            mtf_mean=("mtf", "mean"),
        )
        .reset_index()
    )
    agg["vibration_std"] = agg["vibration_std"].fillna(0.0)
    agg["stage"] = stage
    agg["stage_index"] = stage_index
    return agg


def load_servo_component(window_seconds: float = 1.0) -> ComponentData:
    base = LOCAL_DATA_ROOT / "sifuqi"
    files = [
        ("servo_normal.csv", "normal", 0, 0.00),
        ("servo_mild.csv", "mild", 1, 0.18),
        ("servo_moderate.csv", "moderate", 2, 0.52),
        ("servo_severe.csv", "severe", 3, 0.82),
    ]
    parts = []
    offset = 0
    for filename, stage, stage_index, g_value in files:
        part = aggregate_servo_file(base / filename, stage, stage_index, window_seconds)
        part["time"] = np.arange(offset, offset + len(part))
        part["unit"] = "servo_001"
        part["target_degradation"] = g_value
        offset += len(part)
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df = add_normalized_time(df)
    df = add_health_truth(df, df["target_degradation"])
    features = [
        "azimuth_error_abs_mean",
        "pitch_error_abs_mean",
        "azimuth_error_rms",
        "pitch_error_rms",
        "azimuth_current_mean",
        "pitch_current_mean",
        "temperature_mean",
        "vibration_mean",
        "vibration_std",
        "mtf_mean",
    ]
    return ComponentData("servo_tracking", df, features, df["stage_index"] == 0)


def load_temperature_component() -> ComponentData:
    path = LOCAL_DATA_ROOT / "zhilengji" / "all_simulation.csv"
    df = pd.read_csv(path).rename(columns={"group_id": "unit", "work_cycle": "time"})
    df["unit"] = df["unit"].map(lambda x: f"cooler_{int(x):02d}")
    df = add_normalized_time(df)
    degradation = compute_temperature_degradation(df)
    if degradation is None:
        degradation = df["time_norm"]
    df = add_health_truth(df, degradation)
    features = ["T_stable_K", "t_cool_hours", "sigma_T_K"]
    return ComponentData("temperature_control", df, features, df["time_norm"] <= 0.10)


def load_sensitivity_component() -> ComponentData:
    path = LOCAL_DATA_ROOT / "sensitivity" / "sensitivity_degradation_client_large.csv"
    df = pd.read_csv(path).rename(columns={"cycle": "time"})
    df = add_normalized_time(df)
    degradation = component_domain_degradation("sensitivity", df)
    if degradation is None:
        degradation = health_to_degradation(df["health_index"])
    df = add_health_truth(df, degradation)
    features = [
        "avg_detectivity",
        "NETD_mK",
        "SiTF",
        "signal_gain",
        "read_noise_index",
        "sensitivity_health",
        "physical_degradation_index",
    ]
    baseline = (df["fault_mode"] == "normal") | (df["severity_level"] == "normal")
    return ComponentData("sensitivity", df, features, baseline)


def load_image_quality_component() -> ComponentData:
    path = LOCAL_DATA_ROOT / "image_quality" / "image_quality_degradation_client_large.csv"
    df = pd.read_csv(path).rename(columns={"cycle": "time"})
    df = add_normalized_time(df)
    degradation = component_domain_degradation("image_quality", df)
    if degradation is None:
        degradation = health_to_degradation(df["health_index"])
    df = add_health_truth(df, degradation)
    features = [
        "MTF50",
        "MTF_Nyquist",
        "mtf_quality",
        "defocus_index",
        "low_pass_cutoff_ratio",
        "bad_pixel_rate",
        "random_bad_pixel_rate",
        "cluster_bad_pixel_rate",
        "row_col_defect_rate",
        "response_nonuniformity",
        "PRNU",
        "DSNU",
        "FPN_index",
        "stripe_noise_index",
        "image_quality_health",
        "physical_degradation_index",
    ]
    baseline = (df["fault_mode"] == "normal") | (df["severity_level"] == "normal")
    return ComponentData("image_quality", df, features, baseline)


def load_all_components() -> list[ComponentData]:
    return [
        load_temperature_component(),
        load_sensitivity_component(),
        load_image_quality_component(),
        load_servo_component(),
    ]


def downsample_component(component: ComponentData, max_rows: int = 60000) -> ComponentData:
    df = component.frame
    if len(df) <= max_rows:
        return component
    pieces = []
    per_unit = max(10, max_rows // max(1, df["unit"].nunique()))
    for _, group in df.groupby("unit", sort=False):
        if len(group) <= per_unit:
            pieces.append(group)
        else:
            pieces.append(group.iloc[np.linspace(0, len(group) - 1, per_unit).astype(int)])
    out = pd.concat(pieces, ignore_index=True)
    baseline = component.baseline_mask.reindex(out.index).fillna(False) if len(out) == len(df) else out["true_level"] == 1
    return ComponentData(component.name, out, component.feature_cols, baseline)


def component_train_test_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    y = df["true_level"].astype(int)
    stratify = y if y.value_counts().min() >= 2 else None
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=stratify)
    return train_idx, test_idx


def output_health_frame(
    df: pd.DataFrame,
    component: str,
    method: str,
    degradation: np.ndarray,
    pred_level: np.ndarray,
) -> pd.DataFrame:
    out = df[["unit", "time", "time_norm", "true_degradation", "true_health_index", "true_level", "true_state"]].copy()
    out["component"] = component
    out["device"] = component_display_name(component)
    out["indicator"] = metric_display_name(component)
    out["method"] = method
    out["degradation"] = np.clip(degradation, 0.0, 1.0)
    out["health_index"] = 100.0 * (1.0 - out["degradation"])
    out["health_level"] = pred_level.astype(int)
    out["health_state"] = out["health_level"].map(LEVEL_NAMES)
    return out


def evaluate_levels(df: pd.DataFrame) -> dict:
    y_true = df["true_level"].astype(int)
    y_pred = df["health_level"].astype(int)
    labels = [1, 2, 3, 4, 5]
    return {
        "samples": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def component_curves(component_health: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    rows = []
    for component, comp_df in component_health.groupby("component", sort=False):
        curves = []
        truth_curves = []
        for _, unit_df in comp_df.groupby("unit", sort=False):
            unit_df = unit_df.sort_values("time_norm")
            x = unit_df["time_norm"].to_numpy(dtype=float)
            ux, idx = np.unique(x, return_index=True)
            pred = unit_df["degradation"].to_numpy(dtype=float)[idx]
            truth = unit_df["true_degradation"].to_numpy(dtype=float)[idx]
            curves.append(np.interp(grid, ux, pred) if len(ux) > 1 else np.full_like(grid, pred[0]))
            truth_curves.append(np.interp(grid, ux, truth) if len(ux) > 1 else np.full_like(grid, truth[0]))
        mean_curve = np.mean(np.vstack(curves), axis=0)
        truth_curve = np.mean(np.vstack(truth_curves), axis=0)
        for t, g, gt in zip(grid, mean_curve, truth_curve):
            rows.append({"time_norm": float(t), "component": component, "degradation": float(g), "true_degradation": float(gt)})
    return pd.DataFrame(rows)


def apply_system_rules(values: dict[str, float], raw_g: float) -> tuple[float, list[str]]:
    final_g = float(np.clip(raw_g, 0.0, 1.0))
    rules = []
    core_max = max(values[c] for c in CORE_COMPONENTS)
    if core_max >= 0.80:
        final_g = max(final_g, 0.60)
        rules.append("core_near_failure_to_level_V")
    elif core_max >= 0.60:
        final_g = max(final_g, 0.40)
        rules.append("core_severe_to_level_IV")
    if sum(v >= 0.25 for v in values.values()) >= 2:
        final_g = max(final_g, 0.25)
        rules.append("multi_component_moderate_to_level_III")
    if sum(v >= 0.40 for v in values.values()) >= 2:
        final_g = max(final_g, 0.40)
        rules.append("multi_component_severe_to_level_IV")
    if values["temperature_control"] >= 0.60 and max(values["sensitivity"], values["image_quality"]) >= 0.25:
        final_g = max(final_g, 0.40)
        rules.append("cooling_detector_chain_to_level_IV")
    return float(np.clip(final_g, 0.0, 1.0)), rules


def apply_hysteresis(levels: Iterable[int], upgrade_n: int = 3, downgrade_n: int = 5) -> list[int]:
    levels = list(map(int, levels))
    if not levels:
        return []
    stable = levels[0]
    up_count = 0
    down_count = 0
    out = []
    for level in levels:
        if level > stable:
            up_count += 1
            down_count = 0
            if up_count >= upgrade_n:
                stable = level
                up_count = 0
        elif level < stable:
            down_count += 1
            up_count = 0
            if down_count >= downgrade_n:
                stable = level
                down_count = 0
        else:
            up_count = 0
            down_count = 0
        out.append(stable)
    return out


def system_fusion(component_health: pd.DataFrame, method: str, beta: float = 0.7, grid_size: int = 101) -> pd.DataFrame:
    grid = np.linspace(0.0, 1.0, grid_size)
    curves = component_curves(component_health, grid)
    pred_wide = curves.pivot(index="time_norm", columns="component", values="degradation").reset_index()
    true_wide = curves.pivot(index="time_norm", columns="component", values="true_degradation").reset_index()
    for component in COMPONENT_WEIGHTS:
        if component not in pred_wide.columns:
            pred_wide[component] = 0.0
        if component not in true_wide.columns:
            true_wide[component] = 0.0
    weights = COMPONENT_WEIGHTS.copy()
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    rows = []
    for _, row in pred_wide.sort_values("time_norm").iterrows():
        values = {component: float(row[component]) for component in COMPONENT_WEIGHTS}
        weighted = sum(weights[c] * values[c] for c in COMPONENT_WEIGHTS)
        raw_g = beta * weighted + (1.0 - beta) * max(values.values())
        final_g, rules = apply_system_rules(values, raw_g)
        truth_row = true_wide[true_wide["time_norm"] == row["time_norm"]].iloc[0]
        true_values = {component: float(truth_row[component]) for component in COMPONENT_WEIGHTS}
        true_weighted = sum(weights[c] * true_values[c] for c in COMPONENT_WEIGHTS)
        true_raw = beta * true_weighted + (1.0 - beta) * max(true_values.values())
        true_g, _ = apply_system_rules(true_values, true_raw)
        level = degradation_to_level(final_g)
        true_level = degradation_to_level(true_g)
        rows.append(
            {
                "time_norm": float(row["time_norm"]),
                "method": method,
                "G_temperature_control": values["temperature_control"],
                "G_sensitivity": values["sensitivity"],
                "G_image_quality": values["image_quality"],
                "G_servo_tracking": values["servo_tracking"],
                "G_system_raw": float(np.clip(raw_g, 0.0, 1.0)),
                "G_system": final_g,
                "HI_system": 100.0 * (1.0 - final_g),
                "system_level": level,
                "system_state": LEVEL_NAMES[level],
                "dominant_component": max(values, key=values.get),
                "triggered_rules": ";".join(rules) if rules else "none",
                "true_G_system": true_g,
                "true_HI_system": 100.0 * (1.0 - true_g),
                "true_system_level": true_level,
                "true_system_state": LEVEL_NAMES[true_level],
            }
        )
    out = pd.DataFrame(rows)
    out["stable_system_level"] = apply_hysteresis(out["system_level"], 3, 5)
    out["stable_system_state"] = out["stable_system_level"].map(LEVEL_NAMES)
    return out


def evaluate_system(system_health: pd.DataFrame) -> dict:
    y_true = system_health["true_system_level"].astype(int)
    y_pred = system_health["system_level"].astype(int)
    labels = [1, 2, 3, 4, 5]
    return {
        "samples": int(len(system_health)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion(cm: list[list[int]] | np.ndarray, title: str, path: Path) -> None:
    cm = np.asarray(cm)
    labels = [1, 2, 3, 4, 5]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("预测健康等级")
    ax.set_ylabel("真实健康等级")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_component_curves(component_health: pd.DataFrame, method: str, path: Path) -> None:
    grid = np.linspace(0, 1, 101)
    curves = component_curves(component_health, grid)
    components = list(COMPONENT_WEIGHTS)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, component in zip(axes, components):
        one = curves[curves["component"] == component]
        device = component_display_name(component)
        ax.plot(one["time_norm"], one["degradation"], label=f"预测{device}退化度 G", lw=2)
        ax.plot(one["time_norm"], one["true_degradation"], "--", label=f"真实/弱标签{device}退化度 G", lw=2)
        ax.set_title(device)
        ax.set_xlabel("退化进程")
        ax.set_ylabel("设备级退化度 G")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{method} 设备级健康退化曲线", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_indicator_curves(component_health: pd.DataFrame, method: str, path: Path) -> None:
    grid = np.linspace(0, 1, 101)
    curves = component_curves(component_health, grid)
    components = list(COMPONENT_WEIGHTS)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, component in zip(axes, components):
        one = curves[curves["component"] == component]
        indicator = metric_display_name(component)
        ax.plot(one["time_norm"], one["degradation"], label=f"预测{indicator}退化度 G", lw=2)
        ax.plot(one["time_norm"], one["true_degradation"], "--", label=f"真实/弱标签{indicator}退化度 G", lw=2)
        ax.set_title(indicator)
        ax.set_xlabel("退化进程")
        ax.set_ylabel("指标级退化度 G")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{method} 指标级退化曲线", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_system_curves(system_health: pd.DataFrame, method: str, path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    x = system_health["time_norm"]
    for col in ["G_temperature_control", "G_sensitivity", "G_image_quality", "G_servo_tracking"]:
        axes[0].plot(x, system_health[col], label=device_metric_label(col.replace("G_", "")))
    axes[0].set_ylabel("设备级指标退化度 G")
    axes[0].grid(alpha=0.3)
    axes[0].legend(ncol=2)
    axes[1].plot(x, system_health["G_system"], label="预测系统退化度 G", lw=2)
    axes[1].plot(x, system_health["true_G_system"], "--", label="真实/弱标签系统退化度 G", lw=2)
    axes[1].set_ylabel("系统退化度 G")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    axes[2].step(x, system_health["system_level"], where="post", label="预测健康等级", lw=2)
    axes[2].step(x, system_health["stable_system_level"], where="post", label="平滑健康等级", lw=2)
    axes[2].step(x, system_health["true_system_level"], "--", where="post", label="真实/弱标签健康等级", lw=2)
    axes[2].set_xlabel("退化进程")
    axes[2].set_ylabel("系统级健康等级")
    axes[2].set_yticks([1, 2, 3, 4, 5])
    axes[2].set_yticklabels([LEVEL_NAMES[i].replace("_", " ") for i in range(1, 6)], fontsize=8)
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    fig.suptitle(f"{method} 系统级健康融合结果", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_component_hi_curves(component_health: pd.DataFrame, method: str, path: Path) -> None:
    grid = np.linspace(0, 1, 101)
    curves = component_curves(component_health, grid)
    components = list(COMPONENT_WEIGHTS)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, component in zip(axes, components):
        one = curves[curves["component"] == component]
        device = component_display_name(component)
        ax.plot(one["time_norm"], 100 * (1 - one["degradation"]), label=f"预测{device}健康指数 HI", lw=2)
        ax.plot(one["time_norm"], 100 * (1 - one["true_degradation"]), "--", label=f"真实/弱标签{device}健康指数 HI", lw=2)
        ax.set_title(device)
        ax.set_xlabel("退化进程")
        ax.set_ylabel("设备级健康指数 HI")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{method} 设备级健康指数曲线", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_indicator_hi_curves(component_health: pd.DataFrame, method: str, path: Path) -> None:
    grid = np.linspace(0, 1, 101)
    curves = component_curves(component_health, grid)
    components = list(COMPONENT_WEIGHTS)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, component in zip(axes, components):
        one = curves[curves["component"] == component]
        indicator = metric_display_name(component)
        ax.plot(one["time_norm"], 100 * (1 - one["degradation"]), label=f"预测{indicator}健康指数 HI", lw=2)
        ax.plot(one["time_norm"], 100 * (1 - one["true_degradation"]), "--", label=f"真实/弱标签{indicator}健康指数 HI", lw=2)
        ax.set_title(indicator)
        ax.set_xlabel("退化进程")
        ax.set_ylabel("指标级健康指数 HI")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{method} 指标级健康指数曲线", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_system_hi_curves(system_health: pd.DataFrame, method: str, path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    x = system_health["time_norm"]
    for col in ["G_temperature_control", "G_sensitivity", "G_image_quality", "G_servo_tracking"]:
        axes[0].plot(x, 100 * (1 - system_health[col]), label=device_metric_label(col.replace("G_", "")))
    axes[0].set_ylabel("设备级指标健康指数 HI")
    axes[0].set_ylim(-2, 102)
    axes[0].grid(alpha=0.3)
    axes[0].legend(ncol=2)
    axes[1].plot(x, system_health["HI_system"], label="预测系统健康指数 HI", lw=2)
    axes[1].plot(x, system_health["true_HI_system"], "--", label="真实/弱标签系统健康指数 HI", lw=2)
    axes[1].set_ylabel("系统健康指数 HI")
    axes[1].set_ylim(-2, 102)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    axes[2].step(x, system_health["system_level"], where="post", label="预测健康等级", lw=2)
    axes[2].step(x, system_health["stable_system_level"], where="post", label="平滑健康等级", lw=2)
    axes[2].step(x, system_health["true_system_level"], "--", where="post", label="真实/弱标签健康等级", lw=2)
    axes[2].set_xlabel("退化进程")
    axes[2].set_ylabel("系统级健康等级")
    axes[2].set_yticks([1, 2, 3, 4, 5])
    axes[2].set_yticklabels([LEVEL_NAMES[i].replace("_", " ") for i in range(1, 6)], fontsize=8)
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    fig.suptitle(f"{method} 系统级健康指数融合结果", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_report(path: Path, title: str, component_metrics: dict, system_metrics: dict, output_dir: Path) -> None:
    lines = [
        title,
        "=" * 72,
        f"输出目录: {output_dir}",
        "",
        "设备级/指标级明细:",
        json.dumps(component_metrics, ensure_ascii=False, indent=2),
        "",
        "系统级指标:",
        json.dumps(system_metrics, ensure_ascii=False, indent=2),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
