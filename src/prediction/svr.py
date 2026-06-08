# -*- coding: UTF-8 -*-
from __future__ import annotations

import argparse
import json
import math
import warnings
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
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR

from config import RESULT_ROOT as BENCHMARK_RESULT_ROOT
from prediction import elm as elm_core
from prediction.elm import (
    DATASET_CONFIGS,
    FUTURE_STEPS,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    TabularPreprocessor,
    build_original_style_prediction_table,
    classification_metrics,
    load_dataset,
    make_future_targets,
    plot_confusion_matrices_by_step,
    plot_dataset_visualizations,
    plot_fault_metrics_by_step,
    plot_multistep_predictions_original_style,
    regression_metrics,
    resolve_dataset,
    run_dense_single_unit_demo,
    split_forecast_indices,
)


warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# One-click configuration
# ============================================================
DATASET_NAME = "sifuqi"  # sifuqi / zhilengji / sensitivity / image_quality / cmapss / all
SPLIT_MODE = "random"  # random / temporal
PROPOSED_FEATURES_ONLY = False
RESULT_ROOT = BENCHMARK_RESULT_ROOT / "prediction" / "svr_results"

MAX_REGRESSION_ROWS = 4000
CMAPSS_MAX_REGRESSION_ROWS = 3000
SVR_TUNING_MAX_ROWS = 2500

SVR_C_CANDIDATES = (10.0, 50.0)
SVR_EPSILON_CANDIDATES = (0.03, 0.05)
SVR_GAMMA_CANDIDATES = ("scale",)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def regression_metrics(y_true, y_pred) -> dict:
    return elm_core.regression_metrics(y_true, y_pred)


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_confusion_matrix(cm: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(cm, cmap="Purples")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["正常", "故障"])
    ax.set_yticklabels(["正常", "故障"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(metrics: dict, path: Path, title: str) -> None:
    keys = ["accuracy", "precision", "recall", "f1"]
    names = ["准确率", "精确率", "召回率", "F1"]
    values = [metrics[name] for name in keys]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    colors = ["#7E57C2", "#26A69A", "#F2C94C", "#EB5757"]
    ax.bar(names, values, color=colors, alpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for i, val in enumerate(values):
        ax.text(i, val + 0.025, f"{val:.3f}", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fault_scores(scores: np.ndarray, y_true: np.ndarray, threshold: float, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    normal_scores = scores[y_true == 0]
    fault_scores = scores[y_true == 1]
    axes[0].hist(normal_scores, bins=35, alpha=0.72, color="#2F80ED", label="正常")
    axes[0].hist(fault_scores, bins=35, alpha=0.72, color="#EB5757", label="故障")
    axes[0].axvline(threshold, color="#111111", linestyle="--", lw=1.8, label=f"阈值={threshold:.3f}")
    axes[0].set_xlabel("SVR 故障得分")
    axes[0].set_ylabel("样本数")
    axes[0].set_title("故障得分分布")
    axes[0].legend()
    axes[0].grid(alpha=0.22)

    order = np.argsort(scores)
    axes[1].scatter(np.arange(len(scores)), scores[order], c=y_true[order], cmap="coolwarm", s=9, alpha=0.7)
    axes[1].axhline(threshold, color="#111111", linestyle="--", lw=1.8)
    axes[1].set_xlabel("排序样本")
    axes[1].set_ylabel("SVR 故障得分")
    axes[1].set_title("故障得分区分效果")
    axes[1].grid(alpha=0.22)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_svr_scatter_error(y_true, y_pred, epsilon: float, path: Path, title: str, ylabel: str) -> None:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    err = y_pred - y_true
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    axes[0].scatter(y_true, y_pred, s=14, alpha=0.45, color="#7E57C2")
    min_v = float(min(y_true.min(), y_pred.min()))
    max_v = float(max(y_true.max(), y_pred.max()))
    xs = np.linspace(min_v, max_v, 100)
    axes[0].plot(xs, xs, color="#111111", linestyle="--", lw=1.5, label="理想预测")
    axes[0].fill_between(xs, xs - epsilon, xs + epsilon, color="#7E57C2", alpha=0.12, label=f"不敏感区间 ±{epsilon}")
    axes[0].set_xlabel(f"真实{elm_core.display_target_name(ylabel)}")
    axes[0].set_ylabel(f"预测{elm_core.display_target_name(ylabel)}")
    axes[0].set_title("SVR 预测值与真实值对比")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(err, bins=38, color="#4C78A8", alpha=0.82, edgecolor="white")
    axes[1].axvline(0, color="#111111", linestyle="--", lw=1.6)
    axes[1].axvspan(-epsilon, epsilon, color="#7E57C2", alpha=0.14, label="不敏感损失区间")
    axes[1].set_xlabel("预测误差")
    axes[1].set_ylabel("样本数")
    axes[1].set_title(f"残差分布：MAE={mean_absolute_error(y_true, y_pred):.3f}, RMSE={rmse(y_true, y_pred):.3f}")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(meta: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str, ylabel: str) -> None:
    work = meta.copy()
    work["true"] = np.asarray(y_true).ravel()
    work["pred"] = np.asarray(y_pred).ravel()
    groups = work["group"].drop_duplicates().head(6).tolist()
    if not groups:
        return
    cols = 3 if len(groups) > 2 else len(groups)
    rows = int(math.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.9 * rows), squeeze=False)
    palette = ["#7E57C2", "#00A6A6", "#D99A00", "#EB5757", "#2F80ED", "#27AE60"]
    for idx, group in enumerate(groups):
        ax = axes[idx // cols][idx % cols]
        one = work[work["group"] == group].sort_values("time")
        ax.plot(one["time"], one["true"], color="#222222", lw=1.8, label="真实值")
        ax.plot(one["time"], one["pred"], color=palette[idx % len(palette)], lw=1.8, label="SVR 预测值")
        ax.set_title(elm_core.display_route_label(group), fontsize=11, fontweight="bold")
        ax.set_xlabel("时间/循环")
        ax.set_ylabel(elm_core.display_target_name(ylabel))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    for idx in range(len(groups), rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_support_vectors(rows: list[dict], path: Path, title: str) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(df["task_step"], df["support_ratio"], color="#7E57C2", alpha=0.84)
    ax.set_ylabel("支持向量比例")
    ax.set_ylim(0, min(1.05, max(0.1, df["support_ratio"].max() * 1.2)))
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=35)
    for i, val in enumerate(df["support_ratio"]):
        ax.text(i, val + 0.01, f"{val:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    candidates = np.linspace(float(np.percentile(scores, 5)), float(np.percentile(scores, 95)), 81)
    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        score = f1_score(y_true, pred, pos_label=1, zero_division=0)
        if len(np.unique(y_true)) > 1:
            score = 0.5 * score + 0.5 * balanced_accuracy_score(y_true, pred)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, float(best_score)


def tune_fault_svr(x_train: np.ndarray, y_train: np.ndarray) -> tuple[SVR, dict]:
    stratify = y_train if pd.Series(y_train).value_counts().min() >= 2 else None
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train,
        y_train,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=stratify,
        shuffle=True,
    )

    best = None
    for c_value in SVR_C_CANDIDATES:
        for epsilon in SVR_EPSILON_CANDIDATES:
            for gamma in SVR_GAMMA_CANDIDATES:
                model = SVR(kernel="rbf", C=c_value, epsilon=epsilon, gamma=gamma, cache_size=800)
                model.fit(x_fit, y_fit.astype(float))
                scores = model.predict(x_val)
                threshold, selection_score = choose_threshold(y_val, scores)
                pred = (scores >= threshold).astype(int)
                val_acc = accuracy_score(y_val, pred)
                val_balanced = balanced_accuracy_score(y_val, pred)
                val_fault_f1 = f1_score(y_val, pred, pos_label=1, zero_division=0)
                row = {
                    "C": c_value,
                    "epsilon": epsilon,
                    "gamma": gamma,
                    "threshold": threshold,
                    "validation_accuracy": float(val_acc),
                    "validation_balanced_accuracy": float(val_balanced),
                    "validation_fault_f1": float(val_fault_f1),
                    "selection_score": float(selection_score),
                    "support_vectors": int(len(model.support_)),
                    "support_ratio": float(len(model.support_) / len(x_fit)),
                }
                if best is None or selection_score > best["selection_score"]:
                    best = row

    final_model = SVR(
        kernel="rbf",
        C=best["C"],
        epsilon=best["epsilon"],
        gamma=best["gamma"],
        cache_size=1000,
    )
    final_model.fit(x_train, y_train.astype(float))
    best["support_vectors_final"] = int(len(final_model.support_))
    best["support_ratio_final"] = float(len(final_model.support_) / len(x_train))
    best["search_trials"] = len(SVR_C_CANDIDATES) * len(SVR_EPSILON_CANDIDATES) * len(SVR_GAMMA_CANDIDATES)
    return final_model, best


def tune_regressor_svr(x_train: np.ndarray, y_train: np.ndarray) -> dict:
    if len(x_train) > SVR_TUNING_MAX_ROWS:
        tune_idx = np.linspace(0, len(x_train) - 1, SVR_TUNING_MAX_ROWS).astype(int)
        x_tune = x_train[tune_idx]
        y_tune = y_train[tune_idx]
    else:
        x_tune = x_train
        y_tune = y_train

    y_min = np.nanmin(y_train, axis=0)
    y_max = np.nanmax(y_train, axis=0)
    y_scale = np.where(np.abs(y_max - y_min) < 1e-12, 1.0, y_max - y_min)
    y_scaled = (y_tune - y_min) / y_scale
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_tune,
        y_scaled,
        test_size=0.25,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    best = None
    for c_value in SVR_C_CANDIDATES:
        for epsilon in SVR_EPSILON_CANDIDATES:
            for gamma in SVR_GAMMA_CANDIDATES:
                preds = []
                support_ratios = []
                for col in range(y_scaled.shape[1]):
                    model = SVR(kernel="rbf", C=c_value, epsilon=epsilon, gamma=gamma, cache_size=800)
                    model.fit(x_fit, y_fit[:, col])
                    preds.append(model.predict(x_val))
                    support_ratios.append(len(model.support_) / len(x_fit))
                pred = np.column_stack(preds)
                score = float(np.mean(np.abs(pred - y_val)))
                val_rmse = float(np.mean([rmse(y_val[:, col], pred[:, col]) for col in range(y_scaled.shape[1])]))
                row = {
                    "C": c_value,
                    "epsilon": epsilon,
                    "gamma": gamma,
                    "validation_rmse": val_rmse,
                    "validation_normalized_mae": score,
                    "validation_support_ratio": float(np.mean(support_ratios)),
                    "tuning_rows": int(len(x_tune)),
                    "search_trials": len(SVR_C_CANDIDATES) * len(SVR_EPSILON_CANDIDATES) * len(SVR_GAMMA_CANDIDATES),
                }
                if best is None or score < best["validation_normalized_mae"]:
                    best = row
    best["target_min"] = y_min.tolist()
    best["target_scale"] = y_scale.tolist()
    return best


def train_step_svrs(x_train: np.ndarray, y_train: np.ndarray, params: dict) -> list[SVR]:
    y_min = np.asarray(params["target_min"], dtype=float)
    y_scale = np.asarray(params["target_scale"], dtype=float)
    y_scaled = (y_train - y_min) / y_scale
    models = []
    for col in range(y_scaled.shape[1]):
        model = SVR(
            kernel="rbf",
            C=params["C"],
            epsilon=params["epsilon"],
            gamma=params["gamma"],
            cache_size=1000,
        )
        model.fit(x_train, y_scaled[:, col])
        models.append(model)
    return models


def predict_step_svrs(models: list[SVR], x_test: np.ndarray) -> np.ndarray:
    return np.column_stack([model.predict(x_test) for model in models])


class MultiStepSVRRegressor:
    def __init__(self, models: list[SVR], params: dict):
        self.models = models
        self.y_min = np.asarray(params["target_min"], dtype=float)
        self.y_scale = np.asarray(params["target_scale"], dtype=float)

    def predict(self, x: np.ndarray) -> np.ndarray:
        scaled = predict_step_svrs(self.models, x)
        return scaled * self.y_scale + self.y_min


class ThresholdedSVRFaultClassifier:
    def __init__(self, model: SVR, threshold: float):
        self.model = model
        self.threshold = threshold

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.model.predict(x) >= self.threshold).astype(int)


def run_dataset(dataset_key: str, requested_name: str = DATASET_NAME) -> dict:
    elm_core.SPLIT_MODE = SPLIT_MODE
    elm_core.PROPOSED_FEATURES_ONLY = PROPOSED_FEATURES_ONLY

    config = DATASET_CONFIGS[dataset_key]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = RESULT_ROOT / f"SVR_{dataset_key}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Dataset: {dataset_key} - {config.display_name}")
    print("=" * 80)

    raw, fault, rul, hi, meta = load_dataset(dataset_key, requested_name)
    raw = raw.sort_values([config.group_col, config.time_col]).reset_index(drop=True) if config.group_col in raw.columns else raw.reset_index(drop=True)
    # Extract targets from sorted raw to avoid index misalignment
    rul = raw["RUL"].astype(float)
    hi = raw["HI"].astype(float)
    if dataset_key in {"sensitivity", "image_quality"}:
        # Keep the dynamic threshold-based fault label returned by load_domain_csv.
        # binary_label is a route-level normal/degraded flag and would become a flat line.
        fault = pd.Series(fault).astype(int).reset_index(drop=True)
    elif dataset_key == "sifuqi":
        fault = (raw["HI"] <= elm_core.SERVO_WARNING_HI_THRESHOLD).astype(int)
    elif dataset_key == "zhilengji":
        fault = (raw["HI"] <= elm_core.COOLER_WARNING_HI_THRESHOLD).astype(int)
    elif dataset_key == "cmapss":
        fault = (raw["RUL"] <= elm_core.FAULT_RUL_THRESHOLD).astype(int)
    else:
        fault = pd.Series(0, index=raw.index, dtype=int)

    preprocessor = TabularPreprocessor(proposed_features_only=PROPOSED_FEATURES_ONLY)
    features = preprocessor.build_features(raw, config)
    created_plot_files = plot_dataset_visualizations(raw, rul, hi, fault, config, out_dir)

    future_x, future_rul_y, future_meta = make_future_targets(features, raw, rul, config, FUTURE_STEPS)
    _, future_hi_y, _ = make_future_targets(features, raw, hi, config, FUTURE_STEPS)
    _, future_fault_y, _ = make_future_targets(features, raw, fault.astype(int), config, FUTURE_STEPS)

    regression_limit = CMAPSS_MAX_REGRESSION_ROWS if dataset_key == "cmapss" else MAX_REGRESSION_ROWS
    if len(future_x) > regression_limit:
        sample_idx = np.linspace(0, len(future_x) - 1, regression_limit).astype(int)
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

    support_rows: list[dict] = []

    y_rul_train = future_rul_y.iloc[train_idx].to_numpy(dtype=float)
    y_rul_test = future_rul_y.iloc[test_idx].to_numpy(dtype=float)
    rul_params = tune_regressor_svr(x_train, y_rul_train)
    rul_models = train_step_svrs(x_train, y_rul_train, rul_params)
    rul_model = MultiStepSVRRegressor(rul_models, rul_params)
    rul_pred = np.clip(rul_model.predict(x_test), 0.0, float(np.nanmax(rul)))
    rul_train_pred = np.clip(rul_model.predict(x_train), 0.0, float(np.nanmax(rul)))
    for col_idx, step in enumerate(FUTURE_STEPS):
        support_rows.append(
            {
                "task_step": f"RUL_step_{step}",
                "support_vectors": int(len(rul_models[col_idx].support_)),
                "support_ratio": float(len(rul_models[col_idx].support_) / len(x_train)),
            }
        )

    y_hi_train = future_hi_y.iloc[train_idx].to_numpy(dtype=float)
    y_hi_test = future_hi_y.iloc[test_idx].to_numpy(dtype=float)
    hi_params = tune_regressor_svr(x_train, y_hi_train)
    hi_models = train_step_svrs(x_train, y_hi_train, hi_params)
    hi_model = MultiStepSVRRegressor(hi_models, hi_params)
    hi_pred = np.clip(hi_model.predict(x_test), 0.0, 1.0)
    hi_train_pred = np.clip(hi_model.predict(x_train), 0.0, 1.0)
    for col_idx, step in enumerate(FUTURE_STEPS):
        support_rows.append(
            {
                "task_step": f"HI_step_{step}",
                "support_vectors": int(len(hi_models[col_idx].support_)),
                "support_ratio": float(len(hi_models[col_idx].support_) / len(x_train)),
            }
        )

    fault_model_params: dict[str, dict] = {}
    fault_prediction_metrics = {}
    fault_prediction_table = future_meta.iloc[test_idx].reset_index(drop=True).copy()
    for col_idx, step in enumerate(FUTURE_STEPS):
        y_fault_train = future_fault_y.iloc[train_idx][f"step_{step}"].astype(int).to_numpy()
        true_fault = future_fault_y.iloc[test_idx][f"step_{step}"].astype(int).to_numpy()
        if dataset_key == "cmapss":
            threshold, threshold_meta = elm_core.calibrate_numeric_threshold(
                rul_train_pred[:, col_idx],
                y_fault_train,
                direction="le",
            )
            fault_score = rul_pred[:, col_idx]
            pred_fault = (fault_score <= threshold).astype(int)
            fault_params = {"model_type": "rul_threshold_from_svr_regression", "threshold": threshold, **threshold_meta}
        else:
            threshold, threshold_meta = elm_core.calibrate_numeric_threshold(
                hi_train_pred[:, col_idx],
                y_fault_train,
                direction="le",
            )
            fault_score = hi_pred[:, col_idx]
            pred_fault = (fault_score <= threshold).astype(int)
            fault_params = {"model_type": "hi_threshold_from_svr_regression", "threshold": threshold, **threshold_meta}
        fault_model_params[f"step_{step}"] = fault_params
        step_metrics = classification_metrics(true_fault, pred_fault)
        fault_prediction_metrics[f"step_{step}"] = step_metrics
        fault_prediction_table[f"true_fault_step_{step}"] = true_fault
        fault_prediction_table[f"pred_fault_step_{step}"] = pred_fault
        fault_prediction_table[f"svr_fault_score_step_{step}"] = fault_score
        fault_prediction_table[f"fault_threshold_step_{step}"] = fault_params["threshold"]
        fault_prediction_table[f"true_RUL_step_{step}"] = y_rul_test[:, col_idx]
        fault_prediction_table[f"pred_RUL_step_{step}"] = rul_pred[:, col_idx]

    cls_metrics = fault_prediction_metrics[f"step_{FUTURE_STEPS[0]}"]
    fault_cm_name = f"SVR_{dataset_key}_fault_confusion_matrices.png"
    plot_confusion_matrices_by_step(
        fault_prediction_metrics,
        out_dir / fault_cm_name,
        f"{config.display_name} SVR 故障预测混淆矩阵",
    )
    created_plot_files.append(fault_cm_name)
    fault_metrics_name = f"SVR_{dataset_key}_fault_metrics_by_step.png"
    plot_fault_metrics_by_step(
        fault_prediction_metrics,
        out_dir / fault_metrics_name,
        f"{config.display_name} SVR 故障预测分步指标",
    )
    created_plot_files.append(fault_metrics_name)
    fault_prediction_table.to_csv(out_dir / f"SVR_{dataset_key}_fault_future_predictions.csv", index=False, encoding="utf-8-sig")

    reg_results = {"RUL": {}, "HI": {}}
    for col_idx, step in enumerate(FUTURE_STEPS):
        reg_results["RUL"][f"step_{step}"] = regression_metrics(y_rul_test[:, col_idx], rul_pred[:, col_idx])
        reg_results["HI"][f"step_{step}"] = regression_metrics(y_hi_test[:, col_idx], hi_pred[:, col_idx])

    reg_prediction_tables = []
    for target_name, y_true, y_pred, params in (
        ("RUL", y_rul_test, rul_pred, rul_params),
        ("HI", y_hi_test, hi_pred, hi_params),
    ):
        table = build_original_style_prediction_table(
            future_meta.iloc[test_idx],
            y_true,
            y_pred,
            target_name,
            FUTURE_STEPS,
        )
        table.to_csv(
            out_dir / f"svr_predictions_{dataset_key}_{target_name}_multistep.csv",
            index=False,
            encoding="utf-8-sig",
        )
        long_table = table.copy()
        long_table["target"] = target_name
        reg_prediction_tables.append(long_table)

        multistep_name = f"svr_{target_name.lower()}_prediction_{dataset_key}_multistep.png"
        plot_multistep_predictions_original_style(
            y_true,
            y_pred,
            out_dir / multistep_name,
            target_name,
            FUTURE_STEPS,
        )
        created_plot_files.append(multistep_name)

        scatter_name = f"SVR_{dataset_key}_{target_name}_scatter_error.png"
        plot_svr_scatter_error(
            y_true[:, 0],
            y_pred[:, 0],
            float(params["epsilon"] * params.get("target_scale", [1.0])[0]),
            out_dir / scatter_name,
            f"{config.display_name} SVR {target_name} 预测误差，t+{FUTURE_STEPS[0]}",
            target_name,
        )
        created_plot_files.append(scatter_name)

        trajectory_name = f"SVR_{dataset_key}_{target_name}_trajectories.png"
        plot_trajectories(
            future_meta.iloc[test_idx].reset_index(drop=True),
            y_true[:, 0],
            y_pred[:, 0],
            out_dir / trajectory_name,
            f"{config.display_name} SVR {target_name} 代表性预测轨迹，t+{FUTURE_STEPS[0]}",
            target_name,
        )
        created_plot_files.append(trajectory_name)

    primary_step = FUTURE_STEPS[0]
    primary_targets = {
        "RUL": (y_rul_test[:, 0], rul_pred[:, 0]),
        "HI": (y_hi_test[:, 0], hi_pred[:, 0]),
    }
    paired_scatter_name = "svr_rul_hi_prediction_scatter_error.png"
    elm_core.plot_dual_target_scatter_error(
        primary_targets,
        out_dir / paired_scatter_name,
        f"{config.display_name} RUL 与 HI 预测误差，t+{primary_step}",
    )
    created_plot_files.append(paired_scatter_name)
    paired_trajectory_name = "svr_rul_hi_prediction_trajectories.png"
    elm_core.plot_dual_target_trajectories(
        future_meta.iloc[test_idx].reset_index(drop=True),
        primary_targets,
        out_dir / paired_trajectory_name,
        f"{config.display_name} RUL 与 HI 代表性预测轨迹，t+{primary_step}",
    )
    created_plot_files.append(paired_trajectory_name)
    paired_mode_name = "svr_rul_hi_prediction_mode_metrics.png"
    elm_core.plot_dual_target_mode_metrics(
        future_meta.iloc[test_idx].reset_index(drop=True),
        primary_targets,
        out_dir / paired_mode_name,
        f"{config.display_name} RUL 与 HI 分模式预测指标，t+{primary_step}",
    )
    created_plot_files.append(paired_mode_name)

    pd.concat(reg_prediction_tables, ignore_index=True).to_csv(
        out_dir / f"SVR_{dataset_key}_RUL_HI_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(support_rows).to_csv(out_dir / f"SVR_{dataset_key}_support_vectors.csv", index=False, encoding="utf-8-sig")
    support_plot_name = f"SVR_{dataset_key}_support_vectors.png"
    plot_support_vectors(support_rows, out_dir / support_plot_name, f"{config.display_name} SVR 支持向量比例")
    created_plot_files.append(support_plot_name)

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
        "forecast_rows_used": int(len(future_x)),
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
    save_json(out_dir / f"SVR_{dataset_key}_summary.json", summary)

    txt_lines = [
        "SVR unified multi-step fault prediction, RUL prediction and HI estimation",
        "=" * 72,
        f"Dataset: {dataset_key} ({config.display_name})",
        f"Rows used: {len(features)}",
        f"Forecast rows used: {len(future_x)}",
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
        "Fault Model: calibrated threshold on SVR RUL/HI regression forecasts",
        "",
        "RUL and HI Future Prediction Metrics:",
        json.dumps(reg_results, ensure_ascii=False, indent=2),
        "",
        "All Future Fault Prediction Metrics:",
        json.dumps(fault_prediction_metrics, ensure_ascii=False, indent=2),
        "",
        "SVR Parameters:",
        json.dumps(model_params, ensure_ascii=False, indent=2),
        "",
        "Dataset Metadata:",
        json.dumps(meta, ensure_ascii=False, indent=2),
        "",
        "Classification Report:",
        cls_metrics["classification_report"],
    ]
    (out_dir / f"SVR_{dataset_key}_report.txt").write_text("\n".join(txt_lines), encoding="utf-8")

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
        "forecast_rows_used": len(future_x),
        "train_groups": split_meta["train_groups"],
        "test_groups": split_meta["test_groups"],
        "group_overlap": split_meta["group_overlap"],
        "rul_C": rul_params["C"],
        "rul_epsilon": rul_params["epsilon"],
        "rul_gamma": rul_params["gamma"],
        "hi_C": hi_params["C"],
        "hi_epsilon": hi_params["epsilon"],
        "hi_gamma": hi_params["gamma"],
        "fault_model_type": "threshold_on_svr_regression_forecast",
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
    pd.DataFrame([one_row]).to_csv(out_dir / f"SVR_{dataset_key}_metrics.csv", index=False, encoding="utf-8-sig")

    print(f"RUL Prediction Accuracy: {primary_rul_prediction_accuracy:.4f}%")
    print(f"HI Prediction Accuracy: {primary_hi_prediction_accuracy:.4f}%")
    print(f"Fault Classification Accuracy: {cls_metrics['accuracy']:.4f}")
    print(f"Fault F1: {cls_metrics['fault_f1']:.4f}")
    print(f"Result directory: {out_dir}")
    return one_row


def svr(
    dataset=DATASET_NAME,
    split=SPLIT_MODE,
    proposed_features_only=PROPOSED_FEATURES_ONLY,
    **kwargs,
) -> dict:
    """
    按算法平台规范运行SVR故障预测、RUL预测和HI预测。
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
        summary_path = RESULT_ROOT / f"SVR_all_{datetime.now().strftime('%Y%m%d_%H%M')}_metrics.csv"
        pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"All-dataset summary saved to: {summary_path}")
        return {"compute_res": rows, "summary_path": str(summary_path)}

    compute_res = run_dataset(selected, dataset)
    return {"compute_res": compute_res, "summary_path": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified SVR for fault prediction, RUL prediction and HI estimation.")
    parser.add_argument("--dataset", default=DATASET_NAME, help="sifuqi / zhilengji / sensitivity / image_quality / cmapss / all")
    parser.add_argument("--split", default=SPLIT_MODE, choices=["random", "temporal"])
    parser.add_argument(
        "--proposed-features-only",
        action="store_true",
        help="Use only the proposed degradation indicators as input features.",
    )
    args = parser.parse_args()

    # %% 平台入口复用
    svr(**vars(args))


if __name__ == "__main__":
    main()
