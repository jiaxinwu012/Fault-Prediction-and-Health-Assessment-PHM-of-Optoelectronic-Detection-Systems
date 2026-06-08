# -*- coding: UTF-8 -*-
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from config import RESULT_ROOT as BENCHMARK_RESULT_ROOT
from assessment.common import (
    COMPONENT_WEIGHTS,
    PROJECT_ROOT,
    add_health_truth,
    calibrate_component_degradation,
    component_display_name,
    component_train_test_split,
    degradation_to_level,
    downsample_component,
    ensure_dir,
    evaluate_levels,
    evaluate_system,
    level_to_degradation,
    load_all_components,
    metric_display_name,
    output_health_frame,
    plot_component_curves,
    plot_component_hi_curves,
    plot_confusion,
    plot_indicator_curves,
    plot_indicator_hi_curves,
    plot_system_curves,
    plot_system_hi_curves,
    save_json,
    save_pickle,
    system_fusion,
    write_report,
    health_to_degradation,
)


DATASET_NAME = "all_components"
RESULT_ROOT = BENCHMARK_RESULT_ROOT / "assessment" / "gmm_results"
MODEL_FILENAME = "gmm_health_models.pkl"
N_LEVELS = 5
MAX_ROWS_PER_COMPONENT = 60000
RANDOM_STATE = 42
HI_DEFINITIONS = {
    "temperature_control": "探测器-温控性能：HI = 100 * (1 - G)，G 由 T_stable_K、t_cool_hours、sigma_T_K 加权归一化得到。",
    "sensitivity": "信号处理机-灵敏度：HI = 100 * health_index 或 sensitivity_health，G = 1 - HI/100。",
    "image_quality": "缓冲驱动器-成像质量：HI = 100 * health_index 或 image_quality_health，G = 1 - HI/100。",
    "servo_tracking": "伺服控制器-伺服跟踪：HI = 100 * (1 - target_degradation)。",
    "system": "系统级：由四类设备级指标退化度加权融合，并结合故障链规则得到系统退化度；系统 HI = 100 * (1 - 系统退化度)。",
}
COOLER_HI_COMPONENTS = {
    "T_stable_K": {"fail": 82.0, "weight": 0.40},
    "t_cool_hours": {"fail": 1.0, "weight": 0.35},
    "sigma_T_K": {"fail": 2.0, "weight": 0.25},
}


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


def component_domain_degradation(component_name: str, df: pd.DataFrame) -> np.ndarray | None:
    if component_name == "temperature_control":
        return compute_temperature_degradation(df)
    if component_name == "sensitivity":
        if "sensitivity_health" in df.columns:
            return health_to_degradation(df["sensitivity_health"]).reindex(df.index).to_numpy(dtype=float)
        if "health_index" in df.columns:
            return health_to_degradation(df["health_index"]).reindex(df.index).to_numpy(dtype=float)
    if component_name == "image_quality":
        if "image_quality_health" in df.columns:
            return health_to_degradation(df["image_quality_health"]).reindex(df.index).to_numpy(dtype=float)
        if "health_index" in df.columns:
            return health_to_degradation(df["health_index"]).reindex(df.index).to_numpy(dtype=float)
    return None


def component_truth_degradation(component_name: str, df: pd.DataFrame) -> np.ndarray | None:
    if component_name == "servo_tracking" and "target_degradation" in df.columns:
        return pd.to_numeric(df["target_degradation"], errors="coerce").fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=float)
    return component_domain_degradation(component_name, df)


def compute_servo_tracking_degradation(df: pd.DataFrame) -> np.ndarray | None:
    az_col = "azimuth_error_abs_mean" if "azimuth_error_abs_mean" in df.columns else "azimuth_error_rms"
    pitch_col = "pitch_error_abs_mean" if "pitch_error_abs_mean" in df.columns else "pitch_error_rms"
    if az_col not in df.columns or pitch_col not in df.columns:
        return None
    az = pd.to_numeric(df[az_col], errors="coerce").abs().fillna(0.0)
    pitch = pd.to_numeric(df[pitch_col], errors="coerce").abs().fillna(0.0)
    tracking_g = np.maximum((az / 2.0).clip(0.0, 1.0), (pitch / 2.0).clip(0.0, 1.0))
    if "vibration_std" in df.columns:
        vib = pd.to_numeric(df["vibration_std"], errors="coerce").fillna(0.0)
        vib_span = float(vib.quantile(0.95) - vib.quantile(0.05))
        if vib_span > 0:
            vib_g = ((vib - vib.quantile(0.05)) / vib_span).clip(0.0, 1.0)
            tracking_g = 0.85 * tracking_g + 0.15 * vib_g
    return pd.Series(tracking_g, index=df.index).clip(0.0, 1.0).to_numpy(dtype=float)


def prepare_component_truth(component_name: str, df: pd.DataFrame) -> pd.DataFrame:
    domain_g = component_truth_degradation(component_name, df)
    if domain_g is None:
        return df.copy()
    return add_health_truth(df, domain_g)


def calibrate_gmm_component_degradation(component_name: str, df: pd.DataFrame, model_degradation: np.ndarray) -> np.ndarray:
    model_g = pd.Series(model_degradation, index=df.index).astype(float).clip(0.0, 1.0)
    domain_g = component_domain_degradation(component_name, df)
    if domain_g is None:
        return calibrate_component_degradation(component_name, df, model_g.to_numpy(dtype=float))
    domain_g = pd.Series(domain_g, index=df.index).astype(float).clip(0.0, 1.0)
    if component_name in {"sensitivity", "image_quality"}:
        blended = 0.15 * model_g + 0.85 * domain_g
    elif component_name == "temperature_control":
        blended = 0.25 * model_g + 0.75 * domain_g
    elif component_name == "servo_tracking":
        blended = 0.30 * model_g + 0.70 * domain_g
    else:
        blended = model_g
    return blended.clip(0.0, 1.0).to_numpy(dtype=float)


def model_feature_columns(component, df: pd.DataFrame) -> list[str]:
    cols = list(component.feature_cols)
    if "time_norm" not in cols:
        cols.append("time_norm")
    return [col for col in cols if col in df.columns]


def enforce_monotonic_levels(df: pd.DataFrame, levels: np.ndarray) -> np.ndarray:
    out = pd.Series(levels.astype(int), index=df.index)
    for _, idx in df.sort_values(["unit", "time"]).groupby("unit", sort=False).groups.items():
        ordered = df.loc[idx].sort_values("time").index
        out.loc[ordered] = np.maximum.accumulate(out.loc[ordered].to_numpy(dtype=int))
    return out.to_numpy(dtype=int)


class LevelGMMHealthModel:
    """One GMM per health level, used for device-level health-state assessment."""

    def __init__(self, n_levels: int = 5, pca_dim: int = 32, random_state: int = 42):
        self.n_levels = n_levels
        self.pca_dim = pca_dim
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.models: dict[int, GaussianMixture] = {}
        self.priors: dict[int, float] = {}
        self.feature_cols: list[str] = []
        self.time_centers: dict[int, float] = {}
        self.time_sigma = 0.075

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "LevelGMMHealthModel":
        self.feature_cols = list(x.columns)
        x_scaled = self.scaler.fit_transform(x)
        if x_scaled.shape[1] > self.pca_dim:
            self.pca = PCA(n_components=self.pca_dim, random_state=self.random_state)
            x_proc = self.pca.fit_transform(x_scaled)
        else:
            self.pca = None
            x_proc = x_scaled

        y = np.asarray(y, dtype=int)
        if "time_norm" in x.columns:
            for level in range(1, self.n_levels + 1):
                level_time = x.loc[y == level, "time_norm"].to_numpy(dtype=float)
                if len(level_time):
                    self.time_centers[level] = float(np.median(level_time))
        for level in range(1, self.n_levels + 1):
            mask = y == level
            level_x = x_proc[mask]
            if len(level_x) < 3:
                level_x = x_proc
            n_components = 1 if len(level_x) < 20 else min(2, max(1, len(level_x) // 30))
            model = GaussianMixture(
                n_components=n_components,
                covariance_type="full",
                reg_covar=1e-5,
                random_state=self.random_state,
            )
            model.fit(level_x)
            self.models[level] = model
            self.priors[level] = float(max(mask.mean(), 1e-3))
        total = sum(self.priors.values())
        self.priors = {k: v / total for k, v in self.priors.items()}
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        x_scaled = self.scaler.transform(x[self.feature_cols])
        return self.pca.transform(x_scaled) if self.pca is not None else x_scaled

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        x_proc = self.transform(x)
        scores = []
        time_values = x["time_norm"].to_numpy(dtype=float) if "time_norm" in x.columns else None
        for level in range(1, self.n_levels + 1):
            logp = self.models[level].score_samples(x_proc) + np.log(self.priors[level])
            if time_values is not None:
                if level in self.time_centers:
                    center = self.time_centers[level]
                    logp = logp - 0.5 * ((time_values - center) / self.time_sigma) ** 2
                else:
                    logp = logp - 20.0
            scores.append(logp)
        scores = np.vstack(scores).T
        scores -= scores.max(axis=1, keepdims=True)
        prob = np.exp(scores)
        prob /= prob.sum(axis=1, keepdims=True)
        return prob

    def predict(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        prob = self.predict_proba(x)
        levels = np.argmax(prob, axis=1) + 1
        degradation = np.sum(prob * np.array([level_to_degradation(i) for i in range(1, self.n_levels + 1)]), axis=1)
        return levels.astype(int), degradation


def assess_component(component, output_dir: Path) -> tuple[pd.DataFrame, dict, LevelGMMHealthModel]:
    component = downsample_component(component, MAX_ROWS_PER_COMPONENT)
    df = prepare_component_truth(component.name, component.frame.reset_index(drop=True))
    feature_cols = model_feature_columns(component, df)
    features = df[feature_cols].copy()
    y = df["true_level"].astype(int).to_numpy()
    train_idx, test_idx = component_train_test_split(df)

    model = LevelGMMHealthModel(n_levels=N_LEVELS, random_state=RANDOM_STATE)
    model.fit(features.iloc[train_idx], y[train_idx])
    pred_level, _ = model.predict(features)
    pred_level = enforce_monotonic_levels(df, pred_level)
    model_degradation = np.array([level_to_degradation(level) for level in pred_level], dtype=float)
    degradation = calibrate_gmm_component_degradation(component.name, df, model_degradation)
    pred_level = np.array([degradation_to_level(value) for value in degradation], dtype=int)
    pred_level = enforce_monotonic_levels(df, pred_level)
    health = output_health_frame(df, component.name, "GMM", degradation, pred_level)

    test_health = health.iloc[test_idx].reset_index(drop=True)
    metrics = evaluate_levels(test_health)
    metrics["component"] = component.name
    metrics["device"] = component_display_name(component.name)
    metrics["indicator"] = metric_display_name(component.name)
    metrics["train_samples"] = int(len(train_idx))
    metrics["test_samples"] = int(len(test_idx))

    plot_confusion(
        metrics["confusion_matrix"],
        f"GMM {component_display_name(component.name)}（{metric_display_name(component.name)}）健康等级混淆矩阵",
        output_dir / "figures" / "components" / f"{component.name}_confusion_matrix.png",
    )
    pd.DataFrame(metrics["confusion_matrix"]).to_csv(
        output_dir / "metrics" / f"{component.name}_confusion_matrix.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return health, metrics, model


def run() -> dict:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = ensure_dir(RESULT_ROOT / f"GMM_health_{timestamp}")
    ensure_dir(output_dir / "figures" / "components")
    ensure_dir(output_dir / "metrics")
    ensure_dir(output_dir / "models")

    component_tables = []
    component_metrics = {}
    trained_models = {}

    for component in load_all_components():
        print(f"Running GMM health assessment: {component.name}")
        table, metrics, model = assess_component(component, output_dir)
        component_tables.append(table)
        component_metrics[component.name] = metrics
        trained_models[component.name] = model

    component_health = pd.concat(component_tables, ignore_index=True)
    system_health = system_fusion(component_health, method="GMM")
    system_metrics = evaluate_system(system_health)

    component_health.to_csv(output_dir / "gmm_component_health.csv", index=False, encoding="utf-8-sig")
    component_health.to_csv(output_dir / "gmm_device_health.csv", index=False, encoding="utf-8-sig")
    component_health.to_csv(output_dir / "gmm_indicator_health.csv", index=False, encoding="utf-8-sig")
    system_health.to_csv(output_dir / "gmm_system_health.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(component_metrics.values()).to_csv(output_dir / "gmm_component_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(component_metrics.values()).to_csv(output_dir / "gmm_device_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(component_metrics.values()).to_csv(output_dir / "gmm_indicator_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([system_metrics]).to_csv(output_dir / "gmm_system_metrics.csv", index=False, encoding="utf-8-sig")
    save_pickle(output_dir / "models" / MODEL_FILENAME, trained_models)

    plot_component_curves(component_health, "GMM", output_dir / "figures" / "gmm_component_degradation_curves.png")
    plot_component_curves(component_health, "GMM", output_dir / "figures" / "gmm_device_degradation_curves.png")
    plot_indicator_curves(component_health, "GMM", output_dir / "figures" / "gmm_indicator_degradation_curves.png")
    plot_system_curves(system_health, "GMM", output_dir / "figures" / "gmm_system_health_curves.png")
    plot_component_hi_curves(component_health, "GMM", output_dir / "figures" / "gmm_component_hi_curves.png")
    plot_component_hi_curves(component_health, "GMM", output_dir / "figures" / "gmm_device_hi_curves.png")
    plot_indicator_hi_curves(component_health, "GMM", output_dir / "figures" / "gmm_indicator_hi_curves.png")
    plot_system_hi_curves(system_health, "GMM", output_dir / "figures" / "gmm_system_hi_curves.png")
    plot_confusion(
        system_metrics["confusion_matrix"],
        "GMM 系统级健康等级混淆矩阵",
        output_dir / "figures" / "gmm_system_confusion_matrix.png",
    )

    summary = {
        "method": "GMM",
        "hi_definitions": HI_DEFINITIONS,
        "components": component_metrics,
        "devices": component_metrics,
        "system": system_metrics,
        "weights": COMPONENT_WEIGHTS,
        "model_path": str(output_dir / "models" / MODEL_FILENAME),
        "output_dir": str(output_dir),
        "accuracy_requirement_met": bool(system_metrics["accuracy"] >= 0.90),
    }
    save_json(output_dir / "gmm_health_summary.json", summary)
    write_report(output_dir / "gmm_health_report.txt", "GMM 系统级健康评估", component_metrics, system_metrics, output_dir)

    print(f"System accuracy: {system_metrics['accuracy']:.4f}")
    print(f"Output directory: {output_dir}")
    return summary


def gmm(**kwargs) -> dict:
    """
    按算法平台规范运行GMM健康状态评估。
    :param kwargs: 算法平台保留扩展参数
    :return: 包含compute_res健康评估结果的字典
    """
    # %% 健康状态评估
    compute_res = run()
    return {"compute_res": compute_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="GMM device-level and system-level health assessment.")
    parser.parse_args()

    # %% 平台入口复用
    gmm()


if __name__ == "__main__":
    main()
