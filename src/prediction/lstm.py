# -*- coding: UTF-8 -*-
from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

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
    plot_confusion_matrices_by_step,
    plot_dataset_visualizations,
    plot_fault_metrics_by_step,
    plot_multistep_predictions_original_style,
    regression_metrics,
    resolve_dataset,
    split_forecast_indices,
)


warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# One-click configuration
# ============================================================
DATASET_NAME = "sifuqi"  # sifuqi / zhilengji / sensitivity / image_quality / cmapss / all
SPLIT_MODE = "random"  # random / temporal
PROPOSED_FEATURES_ONLY = False
SEQUENCE_LENGTH = 12
EPOCHS = 18
BATCH_SIZE = 128
RESULT_ROOT = BENCHMARK_RESULT_ROOT / "prediction" / "lstm_results"

MAX_SOURCE_ROWS = 45000
MAX_CLASSIFICATION_SEQUENCES = 14000
MAX_REGRESSION_SEQUENCES = 14000
CMAPSS_MAX_SOURCE_ROWS = 26000
CMAPSS_MAX_SEQUENCES = 9000


class SequenceScaler:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, x: np.ndarray) -> "SequenceScaler":
        self.scaler.fit(x.reshape(-1, x.shape[-1]))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        shaped = self.scaler.transform(x.reshape(-1, x.shape[-1]))
        return shaped.reshape(x.shape).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        self.fit(x)
        return self.transform(x)


class TargetMinMaxScaler:
    def __init__(self):
        self.y_min: np.ndarray | None = None
        self.y_scale: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> "TargetMinMaxScaler":
        y = np.asarray(y, dtype=float)
        self.y_min = np.nanmin(y, axis=0)
        y_max = np.nanmax(y, axis=0)
        self.y_scale = np.where(np.abs(y_max - self.y_min) < 1e-12, 1.0, y_max - self.y_min)
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        if self.y_min is None or self.y_scale is None:
            raise RuntimeError("Target scaler has not been fitted.")
        return ((np.asarray(y, dtype=float) - self.y_min) / self.y_scale).astype(np.float32)

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        if self.y_min is None or self.y_scale is None:
            raise RuntimeError("Target scaler has not been fitted.")
        return np.asarray(y, dtype=float) * self.y_scale + self.y_min

    def to_dict(self) -> dict:
        return {
            "target_min": self.y_min.tolist() if self.y_min is not None else [],
            "target_scale": self.y_scale.tolist() if self.y_scale is not None else [],
        }


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def regression_metrics(y_true, y_pred) -> dict:
    return elm_core.regression_metrics(y_true, y_pred)


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def downsample_rows(features, raw, fault, rul, hi, max_rows):
    if len(features) <= max_rows:
        return features.reset_index(drop=True), raw.reset_index(drop=True), fault.reset_index(drop=True), rul.reset_index(drop=True), hi.reset_index(drop=True)
    # Keep temporal coverage inside each group instead of random row dropping.
    group_col = None
    for candidate in ("unit", "group_id", "source_file"):
        if candidate in raw.columns:
            group_col = candidate
            break
    if group_col is None:
        idx = np.linspace(0, len(features) - 1, max_rows).astype(int)
    else:
        pieces = []
        per_group = max(8, max_rows // max(1, raw[group_col].nunique()))
        for _, group in raw.groupby(group_col, sort=False):
            if len(group) <= per_group:
                pieces.extend(group.index.tolist())
            else:
                pieces.extend(group.index[np.linspace(0, len(group) - 1, per_group).astype(int)].tolist())
        idx = np.asarray(sorted(set(pieces)))[:max_rows]
    return (
        features.iloc[idx].reset_index(drop=True),
        raw.iloc[idx].reset_index(drop=True),
        fault.iloc[idx].reset_index(drop=True),
        rul.iloc[idx].reset_index(drop=True),
        hi.iloc[idx].reset_index(drop=True),
    )


def make_classification_sequences(features, raw, labels, config, sequence_length):
    x_list, y_list, meta_rows = [], [], []
    group_col = config.group_col if config.group_col in raw.columns else "_group"
    work = raw[[config.time_col]].copy()
    work["_row"] = np.arange(len(raw))
    work["_label"] = labels.to_numpy()
    if group_col == "_group":
        work[group_col] = 0
    else:
        work[group_col] = raw[group_col].to_numpy()

    for group, group_df in work.sort_values([group_col, config.time_col]).groupby(group_col, sort=False):
        rows = group_df["_row"].to_numpy()
        labs = group_df["_label"].to_numpy()
        times = group_df[config.time_col].to_numpy()
        if len(rows) < sequence_length:
            continue
        for start in range(0, len(rows) - sequence_length + 1):
            end = start + sequence_length
            x_list.append(features.iloc[rows[start:end]].to_numpy(dtype=np.float32))
            y_list.append(int(labs[end - 1]))
            meta_rows.append({"group": group, "time": times[end - 1]})
    if not x_list:
        raise ValueError("No LSTM classification sequences were created. Reduce SEQUENCE_LENGTH.")
    return np.asarray(x_list, dtype=np.float32), np.asarray(y_list, dtype=np.int64), pd.DataFrame(meta_rows)


def make_future_sequences(features, raw, target, config, sequence_length, steps=FUTURE_STEPS):
    x_list, y_list, meta_rows = [], [], []
    group_col = config.group_col if config.group_col in raw.columns else "_group"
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
    extra_cols = [col for col in meta_candidates if col in raw.columns and col not in {config.time_col, config.group_col}]
    work = raw[[config.time_col] + extra_cols].copy()
    work["_row"] = np.arange(len(raw))
    work["_target"] = target.to_numpy()
    if group_col == "_group":
        work[group_col] = 0
    else:
        work[group_col] = raw[group_col].to_numpy()

    for group, group_df in work.sort_values([group_col, config.time_col]).groupby(group_col, sort=False):
        rows = group_df["_row"].to_numpy()
        vals = group_df["_target"].to_numpy(dtype=float)
        times = group_df[config.time_col].to_numpy()
        if len(rows) < sequence_length + max(steps):
            continue
        for start in range(0, len(rows) - sequence_length - max(steps) + 1):
            end = start + sequence_length
            x_list.append(features.iloc[rows[start:end]].to_numpy(dtype=np.float32))
            y_list.append([vals[end - 1 + step] for step in steps])
            row_meta = {"group": group, "time": times[end - 1]}
            for col in extra_cols:
                row_meta[col] = group_df.iloc[end - 1][col]
            meta_rows.append(row_meta)
    if not x_list:
        raise ValueError("No LSTM future prediction sequences were created. Reduce SEQUENCE_LENGTH.")
    return np.asarray(x_list, dtype=np.float32), np.asarray(y_list, dtype=np.float32), pd.DataFrame(meta_rows)


def cap_sequences(x, y, meta, max_sequences, stratify=None):
    if len(x) <= max_sequences:
        return x, y, meta.reset_index(drop=True)
    idx = np.arange(len(x))
    if stratify is not None and pd.Series(stratify).value_counts().min() >= 2:
        keep, _ = train_test_split(idx, train_size=max_sequences, random_state=RANDOM_STATE, stratify=stratify, shuffle=True)
    else:
        keep = np.linspace(0, len(x) - 1, max_sequences).astype(int)
    keep = np.asarray(sorted(keep))
    return x[keep], y[keep], meta.iloc[keep].reset_index(drop=True)


def split_sequences(x, y, meta, config, classification=True):
    if SPLIT_MODE.lower() == "temporal":
        train_idx, test_idx = [], []
        for _, group in meta.sort_values(["group", "time"]).groupby("group", sort=False):
            split_at = max(1, int(len(group) * (1.0 - TEST_SIZE)))
            train_idx.extend(group.index[:split_at])
            test_idx.extend(group.index[split_at:])
        return np.asarray(train_idx), np.asarray(test_idx), "temporal"
    stratify = y if classification and pd.Series(y).value_counts().min() >= 2 else None
    train_idx, test_idx = train_test_split(
        np.arange(len(x)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
        shuffle=True,
    )
    return train_idx, test_idx, "stratified_random" if stratify is not None else "random"


def build_classifier(input_shape):
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.25),
            layers.LSTM(32),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


@keras.utils.register_keras_serializable(package="phm")
def relative_ratio_mse(y_true, y_pred):
    denom = tf.maximum(tf.abs(y_true), 0.03)
    return tf.reduce_mean(tf.square((y_pred - y_true) / denom), axis=-1)


def build_regressor(input_shape, output_dim, output_activation="sigmoid", loss="huber"):
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.22),
            layers.LSTM(32),
            layers.Dropout(0.18),
            layers.Dense(32, activation="relu"),
            layers.Dense(output_dim, activation=output_activation),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=["mae"])
    return model


def callbacks(out_dir: Path, name: str):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(out_dir / f"{name}.keras", monitor="val_loss", save_best_only=True),
    ]


def rul_ratio_sample_weights(y_ratio: np.ndarray) -> np.ndarray:
    mean_ratio = np.nanmean(np.asarray(y_ratio, dtype=float), axis=1)
    weights = 1.0 + 6.0 * np.square(1.0 - np.clip(mean_ratio, 0.0, 1.0))
    weights = weights / max(float(np.nanmean(weights)), 1e-6)
    return weights.astype(np.float32)


def plot_history(history, path: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    epochs = np.arange(1, len(history.history["loss"]) + 1)
    axes[0].plot(epochs, history.history["loss"], marker="o", label="训练集")
    if "val_loss" in history.history:
        axes[0].plot(epochs, history.history["val_loss"], marker="o", label="验证集")
    axes[0].set_title("损失函数")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    metric = "accuracy" if "accuracy" in history.history else "mae"
    metric_label = "准确率" if metric == "accuracy" else "平均绝对误差 MAE"
    axes[1].plot(epochs, history.history[metric], marker="o", label=f"训练集 {metric_label}")
    val_metric = f"val_{metric}"
    if val_metric in history.history:
        axes[1].plot(epochs, history.history[val_metric], marker="o", label=f"验证集 {metric_label}")
    axes[1].set_title(metric_label)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(cm, cmap="Greens")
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


def plot_metric_bars(metrics, path: Path, title: str):
    keys = ["accuracy", "precision", "recall", "f1"]
    names = ["准确率", "精确率", "召回率", "F1"]
    values = [metrics[name] for name in keys]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    colors = ["#2E7D32", "#00A6A6", "#F2C94C", "#EB5757"]
    ax.bar(names, values, color=colors, alpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for i, val in enumerate(values):
        ax.text(i, val + 0.025, f"{val:.3f}", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_roc(y_true, proba, path: Path, title: str):
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot(fpr, tpr, color="#2E7D32", lw=2, label=f"AUC={auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2)
    ax.set_xlabel("假阳性率")
    ax.set_ylabel("真阳性率")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_regression_scatter(y_true, y_pred, path: Path, title: str, ylabel: str):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    err = y_pred - y_true
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    axes[0].scatter(y_true, y_pred, s=14, alpha=0.45, color="#2E7D32")
    min_v = float(min(y_true.min(), y_pred.min()))
    max_v = float(max(y_true.max(), y_pred.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "k--", lw=1.5)
    axes[0].set_xlabel(f"真实{elm_core.display_target_name(ylabel)}")
    axes[0].set_ylabel(f"预测{elm_core.display_target_name(ylabel)}")
    axes[0].set_title("LSTM 预测值与真实值对比")
    axes[0].grid(alpha=0.25)
    axes[1].hist(err, bins=38, color="#4C78A8", alpha=0.82, edgecolor="white")
    axes[1].axvline(0, color="#EB5757", linestyle="--", lw=1.6)
    axes[1].set_xlabel("预测误差")
    axes[1].set_ylabel("样本数")
    axes[1].set_title(f"残差分布：MAE={mean_absolute_error(y_true, y_pred):.3f}, RMSE={rmse(y_true, y_pred):.3f}")
    axes[1].grid(alpha=0.25)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(meta: pd.DataFrame, y_true, y_pred, path: Path, title: str, ylabel: str):
    work = meta.copy()
    work["true"] = np.asarray(y_true).ravel()
    work["pred"] = np.asarray(y_pred).ravel()
    groups = work["group"].drop_duplicates().head(6).tolist()
    if not groups:
        return
    cols = 3 if len(groups) > 2 else len(groups)
    rows = int(math.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.9 * rows), squeeze=False)
    palette = ["#2E7D32", "#00A6A6", "#D99A00", "#EB5757", "#2F80ED", "#7E57C2"]
    for idx, group in enumerate(groups):
        ax = axes[idx // cols][idx % cols]
        one = work[work["group"] == group].sort_values("time")
        ax.plot(one["time"], one["true"], color="#222222", lw=1.8, label="真实值")
        ax.plot(one["time"], one["pred"], color=palette[idx % len(palette)], lw=1.8, label="LSTM 预测值")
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


def cap_future_sequences(x, rul_y, hi_y, fault_y, meta, max_sequences):
    if len(x) <= max_sequences:
        return x, rul_y, hi_y, fault_y, meta.reset_index(drop=True)
    stratify = fault_y[:, 0].astype(int)
    idx = np.arange(len(x))
    if pd.Series(stratify).value_counts().min() >= 2:
        keep, _ = train_test_split(
            idx,
            train_size=max_sequences,
            random_state=RANDOM_STATE,
            stratify=stratify,
            shuffle=True,
        )
        keep = np.asarray(sorted(keep))
    else:
        keep = np.linspace(0, len(x) - 1, max_sequences).astype(int)
    return x[keep], rul_y[keep], hi_y[keep], fault_y[keep], meta.iloc[keep].reset_index(drop=True)


def run_lstm_dense_single_unit_demo(
    dataset_key: str,
    config,
    out_dir: Path,
    preprocessor: TabularPreprocessor,
    x_scaler: SequenceScaler,
    rul_model,
    rul_y_scaler: TargetMinMaxScaler,
    hi_model,
    hi_y_scaler: TargetMinMaxScaler,
    fault_model_params: dict[str, dict],
) -> list[str]:
    dense_file = elm_core.DENSE_DEMO_FILES.get(dataset_key)
    if not dense_file:
        return []
    dense_path = config.root / dense_file
    if not dense_path.exists():
        return []

    dense_dir = out_dir / "dense_single_unit_demo"
    dense_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    dense_raw, dense_fault, dense_rul, dense_hi, _ = elm_core.load_domain_csv(config, dense_file)
    dense_raw = dense_raw.sort_values([config.group_col, config.time_col]).reset_index(drop=True)
    dense_fault = pd.Series(dense_fault).astype(int).reset_index(drop=True)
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

    x_dense, dense_rul_y, dense_meta = make_future_sequences(dense_features, dense_raw, dense_rul, config, SEQUENCE_LENGTH, FUTURE_STEPS)
    _, dense_hi_y, _ = make_future_sequences(dense_features, dense_raw, dense_hi, config, SEQUENCE_LENGTH, FUTURE_STEPS)
    _, dense_fault_y, _ = make_future_sequences(dense_features, dense_raw, dense_fault, config, SEQUENCE_LENGTH, FUTURE_STEPS)
    x_dense_scaled = x_scaler.transform(x_dense)

    dense_rul_pred = rul_y_scaler.inverse_transform(rul_model.predict(x_dense_scaled, verbose=0))
    dense_rul_pred = np.clip(dense_rul_pred, 0.0, float(np.nanmax(dense_rul)))
    dense_hi_pred = hi_y_scaler.inverse_transform(hi_model.predict(x_dense_scaled, verbose=0))
    dense_hi_pred = np.clip(dense_hi_pred, 0.0, 1.0)

    dense_fault_table = dense_meta.reset_index(drop=True).copy()
    dense_fault_metrics = {}
    for col_idx, step in enumerate(FUTURE_STEPS):
        true_fault = dense_fault_y[:, col_idx].astype(int)
        fault_params = fault_model_params.get(f"step_{step}", {})
        threshold = float(fault_params.get("threshold", 0.5))
        if str(fault_params.get("model_type", "")).startswith("rul_threshold"):
            score = dense_rul_pred[:, col_idx]
        else:
            score = dense_hi_pred[:, col_idx]
        pred_fault = (score <= threshold).astype(int)
        dense_fault_metrics[f"step_{step}"] = classification_metrics(true_fault, pred_fault)
        dense_fault_table[f"true_fault_step_{step}"] = true_fault
        dense_fault_table[f"pred_fault_step_{step}"] = pred_fault
        dense_fault_table[f"fault_score_step_{step}"] = score
        dense_fault_table[f"fault_threshold_step_{step}"] = threshold
        dense_fault_table[f"true_RUL_step_{step}"] = dense_rul_y[:, col_idx]
        dense_fault_table[f"pred_RUL_step_{step}"] = dense_rul_pred[:, col_idx]

    dense_cm_name = f"dense_LSTM_{dataset_key}_fault_confusion_matrices.png"
    plot_confusion_matrices_by_step(
        dense_fault_metrics,
        dense_dir / dense_cm_name,
        f"{config.display_name} 密集样本 LSTM 故障预测混淆矩阵",
    )
    created.append(f"dense_single_unit_demo/{dense_cm_name}")
    dense_metrics_name = f"dense_LSTM_{dataset_key}_fault_metrics_by_step.png"
    plot_fault_metrics_by_step(
        dense_fault_metrics,
        dense_dir / dense_metrics_name,
        f"{config.display_name} 密集样本 LSTM 故障预测分步指标",
    )
    created.append(f"dense_single_unit_demo/{dense_metrics_name}")
    dense_fault_table.to_csv(dense_dir / f"dense_LSTM_{dataset_key}_fault_future_predictions.csv", index=False, encoding="utf-8-sig")

    dense_reg_metrics = {"RUL": {}, "HI": {}}
    dense_reg_tables = []
    for col_idx, step in enumerate(FUTURE_STEPS):
        dense_reg_metrics["RUL"][f"step_{step}"] = regression_metrics(dense_rul_y[:, col_idx], dense_rul_pred[:, col_idx])
        dense_reg_metrics["HI"][f"step_{step}"] = regression_metrics(dense_hi_y[:, col_idx], dense_hi_pred[:, col_idx])

    for target_name, y_true, y_pred in (("RUL", dense_rul_y, dense_rul_pred), ("HI", dense_hi_y, dense_hi_pred)):
        table = build_original_style_prediction_table(dense_meta, y_true, y_pred, target_name, FUTURE_STEPS)
        table["target"] = target_name
        dense_reg_tables.append(table)
        multistep_name = f"dense_lstm_{target_name.lower()}_prediction_{dataset_key}_multistep.png"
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
        dense_dir / f"dense_LSTM_{dataset_key}_RUL_HI_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dense_primary_targets = {
        "RUL": (dense_rul_y[:, 0], dense_rul_pred[:, 0]),
        "HI": (dense_hi_y[:, 0], dense_hi_pred[:, 0]),
    }
    dense_scatter_name = "dense_lstm_rul_hi_prediction_scatter_error.png"
    elm_core.plot_dual_target_scatter_error(
        dense_primary_targets,
        dense_dir / dense_scatter_name,
        f"{config.display_name} 密集样本 RUL 与 HI 预测误差，t+{FUTURE_STEPS[0]}",
    )
    created.append(f"dense_single_unit_demo/{dense_scatter_name}")
    dense_trajectory_name = "dense_lstm_rul_hi_prediction_trajectories.png"
    elm_core.plot_dual_target_trajectories(
        dense_meta,
        dense_primary_targets,
        dense_dir / dense_trajectory_name,
        f"{config.display_name} 密集样本 RUL 与 HI 代表性预测轨迹，t+{FUTURE_STEPS[0]}",
    )
    created.append(f"dense_single_unit_demo/{dense_trajectory_name}")
    dense_mode_name = "dense_lstm_rul_hi_prediction_mode_metrics.png"
    elm_core.plot_dual_target_mode_metrics(
        dense_meta,
        dense_primary_targets,
        dense_dir / dense_mode_name,
        f"{config.display_name} 密集样本 RUL 与 HI 分模式指标，t+{FUTURE_STEPS[0]}",
    )
    created.append(f"dense_single_unit_demo/{dense_mode_name}")

    save_json(
        dense_dir / f"dense_LSTM_{dataset_key}_demo_summary.json",
        {
            "dataset": dataset_key,
            "dense_file": str(dense_path),
            "rows": int(len(dense_raw)),
            "sequence_length": int(SEQUENCE_LENGTH),
            "fault_metrics": dense_fault_metrics,
            "RUL_HI_metrics": dense_reg_metrics,
            "plot_files": created,
            "note": "Dense single-unit data is used for visualization and post-training demonstration only; it is not added to the training split.",
        },
    )
    return created


def run_dataset(dataset_key: str, requested_name: str = DATASET_NAME) -> dict:
    elm_core.SPLIT_MODE = SPLIT_MODE
    elm_core.PROPOSED_FEATURES_ONLY = PROPOSED_FEATURES_ONLY

    config = DATASET_CONFIGS[dataset_key]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = RESULT_ROOT / f"LSTM_{dataset_key}_{timestamp}"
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

    source_limit = CMAPSS_MAX_SOURCE_ROWS if dataset_key == "cmapss" else MAX_SOURCE_ROWS
    sequence_limit = CMAPSS_MAX_SEQUENCES if dataset_key == "cmapss" else MAX_REGRESSION_SEQUENCES
    features, raw, fault, rul, hi = downsample_rows(features, raw, fault, rul, hi, source_limit)

    x_seq, y_rul, seq_meta = make_future_sequences(features, raw, rul, config, SEQUENCE_LENGTH, FUTURE_STEPS)
    _, y_hi, _ = make_future_sequences(features, raw, hi, config, SEQUENCE_LENGTH, FUTURE_STEPS)
    _, y_fault, _ = make_future_sequences(features, raw, fault.astype(int), config, SEQUENCE_LENGTH, FUTURE_STEPS)
    x_seq, y_rul, y_hi, y_fault, seq_meta = cap_future_sequences(x_seq, y_rul, y_hi, y_fault, seq_meta, sequence_limit)

    split_labels = pd.Series(y_fault[:, 0].astype(int))
    train_idx, test_idx, split_name = split_forecast_indices(split_labels, seq_meta)
    train_groups = set(seq_meta.iloc[train_idx]["group"].astype(str)) if "group" in seq_meta.columns else set()
    test_groups = set(seq_meta.iloc[test_idx]["group"].astype(str)) if "group" in seq_meta.columns else set()
    split_meta = {
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_groups": int(len(train_groups)),
        "test_groups": int(len(test_groups)),
        "group_overlap": int(len(train_groups & test_groups)),
    }

    x_scaler = SequenceScaler()
    x_train = x_scaler.fit_transform(x_seq[train_idx])
    x_test = x_scaler.transform(x_seq[test_idx])
    val_split = 0.2 if len(x_train) > 50 else 0.0

    y_rul_train = y_rul[train_idx]
    y_rul_test = y_rul[test_idx]
    rul_y_scaler = TargetMinMaxScaler().fit(y_rul_train)
    y_rul_train_scaled = np.clip(rul_y_scaler.transform(y_rul_train), 0.0, 1.0)
    rul_sample_weight = rul_ratio_sample_weights(y_rul_train_scaled)
    rul_model = build_regressor(
        input_shape=x_train.shape[1:],
        output_dim=len(FUTURE_STEPS),
        output_activation="sigmoid",
        loss="huber",
    )
    hist_rul = rul_model.fit(
        x_train,
        y_rul_train_scaled,
        sample_weight=rul_sample_weight,
        validation_split=val_split,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        callbacks=callbacks(out_dir, f"LSTM_{dataset_key}_RUL_model"),
    )
    rul_history_name = f"LSTM_{dataset_key}_RUL_training_history.png"
    plot_history(hist_rul, out_dir / rul_history_name, f"{config.display_name} RUL 训练过程")
    created_plot_files.append(rul_history_name)
    rul_pred = rul_y_scaler.inverse_transform(rul_model.predict(x_test, verbose=0))
    rul_pred = np.clip(rul_pred, 0.0, float(np.nanmax(rul)))
    rul_train_pred = rul_y_scaler.inverse_transform(rul_model.predict(x_train, verbose=0))
    rul_train_pred = np.clip(rul_train_pred, 0.0, float(np.nanmax(rul)))

    y_hi_train = y_hi[train_idx]
    y_hi_test = y_hi[test_idx]
    hi_y_scaler = TargetMinMaxScaler().fit(y_hi_train)
    y_hi_train_scaled = np.clip(hi_y_scaler.transform(y_hi_train), 0.0, 1.0)
    hi_model = build_regressor(input_shape=x_train.shape[1:], output_dim=len(FUTURE_STEPS), output_activation="sigmoid", loss="huber")
    hist_hi = hi_model.fit(
        x_train,
        y_hi_train_scaled,
        validation_split=val_split,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        callbacks=callbacks(out_dir, f"LSTM_{dataset_key}_HI_model"),
    )
    hi_history_name = f"LSTM_{dataset_key}_HI_training_history.png"
    plot_history(hist_hi, out_dir / hi_history_name, f"{config.display_name} HI 训练过程")
    created_plot_files.append(hi_history_name)
    hi_pred = hi_y_scaler.inverse_transform(hi_model.predict(x_test, verbose=0))
    hi_pred = np.clip(hi_pred, 0.0, 1.0)
    hi_train_pred = hi_y_scaler.inverse_transform(hi_model.predict(x_train, verbose=0))
    hi_train_pred = np.clip(hi_train_pred, 0.0, 1.0)

    fault_model_params: dict[str, dict] = {}
    fault_prediction_metrics = {}
    fault_prediction_table = seq_meta.iloc[test_idx].reset_index(drop=True).copy()
    for col_idx, step in enumerate(FUTURE_STEPS):
        y_fault_train = y_fault[train_idx, col_idx].astype(np.float32)
        true_fault = y_fault[test_idx, col_idx].astype(int)
        if dataset_key == "cmapss":
            threshold, threshold_meta = elm_core.calibrate_numeric_threshold(
                rul_train_pred[:, col_idx],
                y_fault_train,
                direction="le",
            )
            fault_score = rul_pred[:, col_idx]
            pred_fault = (fault_score <= threshold).astype(int)
            fault_params = {"model_type": "rul_threshold_from_lstm_regression", "threshold": threshold, **threshold_meta}
        else:
            threshold, threshold_meta = elm_core.calibrate_numeric_threshold(
                hi_train_pred[:, col_idx],
                y_fault_train,
                direction="le",
            )
            fault_score = hi_pred[:, col_idx]
            pred_fault = (fault_score <= threshold).astype(int)
            fault_params = {"model_type": "hi_threshold_from_lstm_regression", "threshold": threshold, **threshold_meta}
        fault_model_params[f"step_{step}"] = fault_params
        step_metrics = classification_metrics(true_fault, pred_fault)
        auc_score = -fault_score
        if len(np.unique(true_fault)) > 1:
            step_metrics["roc_auc"] = float(roc_auc_score(true_fault, auc_score))
        else:
            step_metrics["roc_auc"] = None
        fault_prediction_metrics[f"step_{step}"] = step_metrics
        fault_prediction_table[f"true_fault_step_{step}"] = true_fault
        fault_prediction_table[f"pred_fault_step_{step}"] = pred_fault
        fault_prediction_table[f"fault_score_step_{step}"] = fault_score
        fault_prediction_table[f"fault_threshold_step_{step}"] = threshold
        fault_prediction_table[f"true_RUL_step_{step}"] = y_rul_test[:, col_idx]
        fault_prediction_table[f"pred_RUL_step_{step}"] = rul_pred[:, col_idx]
        roc_name = f"LSTM_{dataset_key}_fault_step_{step}_roc.png"
        plot_roc(true_fault, auc_score, out_dir / roc_name, f"{config.display_name} LSTM 故障预测 ROC 曲线，t+{step}")
        created_plot_files.append(roc_name)

    cls_metrics = fault_prediction_metrics[f"step_{FUTURE_STEPS[0]}"]
    fault_cm_name = f"LSTM_{dataset_key}_fault_confusion_matrices.png"
    plot_confusion_matrices_by_step(
        fault_prediction_metrics,
        out_dir / fault_cm_name,
        f"{config.display_name} LSTM 故障预测混淆矩阵",
    )
    created_plot_files.append(fault_cm_name)
    fault_metrics_name = f"LSTM_{dataset_key}_fault_metrics_by_step.png"
    plot_fault_metrics_by_step(
        fault_prediction_metrics,
        out_dir / fault_metrics_name,
        f"{config.display_name} LSTM 故障预测分步指标",
    )
    created_plot_files.append(fault_metrics_name)
    fault_prediction_table.to_csv(out_dir / f"LSTM_{dataset_key}_fault_future_predictions.csv", index=False, encoding="utf-8-sig")

    reg_results = {"RUL": {}, "HI": {}}
    for col_idx, step in enumerate(FUTURE_STEPS):
        reg_results["RUL"][f"step_{step}"] = regression_metrics(y_rul_test[:, col_idx], rul_pred[:, col_idx])
        reg_results["HI"][f"step_{step}"] = regression_metrics(y_hi_test[:, col_idx], hi_pred[:, col_idx])

    reg_prediction_tables = []
    for target_name, y_true, y_pred in (("RUL", y_rul_test, rul_pred), ("HI", y_hi_test, hi_pred)):
        table = build_original_style_prediction_table(
            seq_meta.iloc[test_idx],
            y_true,
            y_pred,
            target_name,
            FUTURE_STEPS,
        )
        table.to_csv(
            out_dir / f"lstm_predictions_{dataset_key}_{target_name}_multistep.csv",
            index=False,
            encoding="utf-8-sig",
        )
        long_table = table.copy()
        long_table["target"] = target_name
        reg_prediction_tables.append(long_table)

        multistep_name = f"lstm_{target_name.lower()}_prediction_{dataset_key}_multistep.png"
        plot_multistep_predictions_original_style(
            y_true,
            y_pred,
            out_dir / multistep_name,
            target_name,
            FUTURE_STEPS,
        )
        created_plot_files.append(multistep_name)

        scatter_name = f"LSTM_{dataset_key}_{target_name}_scatter_error.png"
        plot_regression_scatter(
            y_true[:, 0],
            y_pred[:, 0],
            out_dir / scatter_name,
            f"{config.display_name} LSTM {target_name} 预测误差，t+{FUTURE_STEPS[0]}",
            target_name,
        )
        created_plot_files.append(scatter_name)

        trajectory_name = f"LSTM_{dataset_key}_{target_name}_trajectories.png"
        plot_trajectories(
            seq_meta.iloc[test_idx].reset_index(drop=True),
            y_true[:, 0],
            y_pred[:, 0],
            out_dir / trajectory_name,
            f"{config.display_name} LSTM {target_name} 代表性预测轨迹，t+{FUTURE_STEPS[0]}",
            target_name,
        )
        created_plot_files.append(trajectory_name)

    primary_step = FUTURE_STEPS[0]
    primary_targets = {
        "RUL": (y_rul_test[:, 0], rul_pred[:, 0]),
        "HI": (y_hi_test[:, 0], hi_pred[:, 0]),
    }
    paired_scatter_name = "lstm_rul_hi_prediction_scatter_error.png"
    elm_core.plot_dual_target_scatter_error(
        primary_targets,
        out_dir / paired_scatter_name,
        f"{config.display_name} RUL 与 HI 预测误差，t+{primary_step}",
    )
    created_plot_files.append(paired_scatter_name)
    paired_trajectory_name = "lstm_rul_hi_prediction_trajectories.png"
    elm_core.plot_dual_target_trajectories(
        seq_meta.iloc[test_idx].reset_index(drop=True),
        primary_targets,
        out_dir / paired_trajectory_name,
        f"{config.display_name} RUL 与 HI 代表性预测轨迹，t+{primary_step}",
    )
    created_plot_files.append(paired_trajectory_name)
    paired_mode_name = "lstm_rul_hi_prediction_mode_metrics.png"
    elm_core.plot_dual_target_mode_metrics(
        seq_meta.iloc[test_idx].reset_index(drop=True),
        primary_targets,
        out_dir / paired_mode_name,
        f"{config.display_name} RUL 与 HI 分模式预测指标，t+{primary_step}",
    )
    created_plot_files.append(paired_mode_name)

    pd.concat(reg_prediction_tables, ignore_index=True).to_csv(
        out_dir / f"LSTM_{dataset_key}_RUL_HI_predictions.csv", index=False, encoding="utf-8-sig"
    )

    created_plot_files += run_lstm_dense_single_unit_demo(
        dataset_key,
        config,
        out_dir,
        preprocessor,
        x_scaler,
        rul_model,
        rul_y_scaler,
        hi_model,
        hi_y_scaler,
        fault_model_params,
    )

    primary_step_key = f"step_{FUTURE_STEPS[0]}"
    primary_rul_prediction_accuracy = reg_results["RUL"][primary_step_key]["prediction_accuracy_percent"]
    primary_hi_prediction_accuracy = reg_results["HI"][primary_step_key]["prediction_accuracy_percent"]

    model_params = {
        "architecture": "two_layer_lstm",
        "sequence_length": int(SEQUENCE_LENGTH),
        "epochs": int(EPOCHS),
        "batch_size": int(BATCH_SIZE),
        "rul_target": "minmax_scaled_RUL",
        "hi_target": "minmax_scaled_HI",
        "rul_output_activation": "sigmoid",
        "hi_output_activation": "sigmoid",
        "regression_loss": "huber",
        "rul_target_scaler": rul_y_scaler.to_dict(),
        "hi_target_scaler": hi_y_scaler.to_dict(),
        "rul_sample_weight": "1 + 6 * (1 - mean(scaled_RUL_horizons))^2, normalized to mean 1",
        "fault_models": fault_model_params,
    }
    summary = {
        "dataset": dataset_key,
        "display_name": config.display_name,
        "description": config.description,
        "rows_used": int(len(features)),
        "sequence_rows_used": int(len(x_seq)),
        "sequence_length": SEQUENCE_LENGTH,
        "feature_count": int(x_seq.shape[-1]),
        "proposed_features_only": bool(PROPOSED_FEATURES_ONLY),
        "plot_files": created_plot_files,
        "split_mode": split_name,
        "split_meta": split_meta,
        "test_size": TEST_SIZE,
        "fault_metrics": cls_metrics,
        "future_fault_metrics": fault_prediction_metrics,
        "RUL_HI_metrics": reg_results,
        "model_params": model_params,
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
    save_json(out_dir / f"LSTM_{dataset_key}_summary.json", summary)

    txt_lines = [
        "LSTM unified multi-step fault prediction, RUL prediction and HI estimation",
        "=" * 72,
        f"Dataset: {dataset_key} ({config.display_name})",
        f"Rows used: {len(features)}",
        f"Sequence rows used: {len(x_seq)}",
        f"Sequence length: {SEQUENCE_LENGTH}",
        f"Feature count: {x_seq.shape[-1]}",
        f"Proposed features only: {PROPOSED_FEATURES_ONLY}",
        f"Split: {split_name}, train/test={1 - TEST_SIZE:.2f}/{TEST_SIZE:.2f}",
        f"Group split: train_groups={split_meta['train_groups']}, test_groups={split_meta['test_groups']}, overlap={split_meta['group_overlap']}",
        "",
        f"Formula-based Prediction Accuracy, primary horizon t+{FUTURE_STEPS[0]}:",
        "Accuracy = (1 - mean(abs(pred - true) / (max(true) - min(true)))) * 100%",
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
        "Fault Model: calibrated threshold on LSTM RUL/HI regression forecasts",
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
    (out_dir / f"LSTM_{dataset_key}_report.txt").write_text("\n".join(txt_lines), encoding="utf-8")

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
        "feature_count": int(x_seq.shape[-1]),
        "rows_used": len(features),
        "sequence_rows_used": len(x_seq),
        "sequence_length": SEQUENCE_LENGTH,
        "train_groups": split_meta["train_groups"],
        "test_groups": split_meta["test_groups"],
        "group_overlap": split_meta["group_overlap"],
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "fault_model_type": "threshold_on_lstm_regression_forecast",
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
    pd.DataFrame([one_row]).to_csv(out_dir / f"LSTM_{dataset_key}_metrics.csv", index=False, encoding="utf-8-sig")

    print(f"RUL Prediction Accuracy: {primary_rul_prediction_accuracy:.4f}%")
    print(f"HI Prediction Accuracy: {primary_hi_prediction_accuracy:.4f}%")
    print(f"Fault Classification Accuracy: {cls_metrics['accuracy']:.4f}")
    print(f"Fault F1: {cls_metrics['fault_f1']:.4f}")
    print(f"Result directory: {out_dir}")
    return one_row


def lstm(
    dataset=DATASET_NAME,
    split=SPLIT_MODE,
    proposed_features_only=PROPOSED_FEATURES_ONLY,
    sequence_length=SEQUENCE_LENGTH,
    epochs=EPOCHS,
    **kwargs,
) -> dict:
    """
    按算法平台规范运行LSTM故障预测、RUL预测和HI预测。
    :param dataset: 数据集名称，支持sifuqi、zhilengji、sensitivity、image_quality、cmapss或all
    :param split: 数据划分方式，random表示随机划分，temporal表示按时间划分
    :param proposed_features_only: 是否只使用预设退化指标特征
    :param sequence_length: LSTM序列窗口长度
    :param epochs: LSTM训练轮数
    :param kwargs: 算法平台保留扩展参数
    :return: 包含compute_res计算结果和summary_path汇总文件路径的字典
    """
    global SPLIT_MODE, PROPOSED_FEATURES_ONLY, SEQUENCE_LENGTH, EPOCHS

    # %% 通用设置
    SPLIT_MODE = split
    PROPOSED_FEATURES_ONLY = proposed_features_only
    SEQUENCE_LENGTH = sequence_length
    EPOCHS = epochs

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
        summary_path = RESULT_ROOT / f"LSTM_all_{datetime.now().strftime('%Y%m%d_%H%M')}_metrics.csv"
        pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"All-dataset summary saved to: {summary_path}")
        return {"compute_res": rows, "summary_path": str(summary_path)}

    compute_res = run_dataset(selected, dataset)
    return {"compute_res": compute_res, "summary_path": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified LSTM for fault prediction, RUL prediction and HI estimation.")
    parser.add_argument("--dataset", default=DATASET_NAME, help="sifuqi / zhilengji / sensitivity / image_quality / cmapss / all")
    parser.add_argument("--split", default=SPLIT_MODE, choices=["random", "temporal"])
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--proposed-features-only",
        action="store_true",
        help="Use only the proposed degradation indicators as input features.",
    )
    args = parser.parse_args()

    # %% 平台入口复用
    lstm(**vars(args))


if __name__ == "__main__":
    main()
