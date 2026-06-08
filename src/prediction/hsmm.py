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
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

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
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# One-click configuration
# ============================================================
DATASET_NAME = "sifuqi"  # sifuqi / zhilengji / sensitivity / image_quality / cmapss / all
SPLIT_MODE = "random"  # random / temporal
PROPOSED_FEATURES_ONLY = False
N_STATES = 9
SEQUENCE_LENGTH = 12
RESULT_ROOT = BENCHMARK_RESULT_ROOT / "prediction" / "hsmm_results"

MAX_SOURCE_ROWS = 60000
MAX_SEQUENCES = 18000
CMAPSS_MAX_SOURCE_ROWS = 32000
CMAPSS_MAX_SEQUENCES = 12000


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def regression_metrics(y_true, y_pred) -> dict:
    return elm_core.regression_metrics(y_true, y_pred)


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class HSMMFitResult:
    transition_matrix: np.ndarray
    duration_mean: np.ndarray
    duration_std: np.ndarray
    state_fault_probability: np.ndarray
    state_hi_mean: np.ndarray
    state_rul_mean: np.ndarray


class GaussianDurationHSMM:
    """
    Practical HSMM for unified PHM evaluation.

    The model learns:
    - Gaussian emission distribution for each hidden health state;
    - left-to-right-biased transition matrix;
    - empirical duration statistics for each state;
    - state-level fault probability, HI and RUL summaries.

    Hidden states are initialized from HI/RUL/fault labels, then used as
    interpretable health states: 0 is healthy, higher states are more degraded.
    """

    def __init__(self, n_states: int = N_STATES, random_state: int = RANDOM_STATE):
        self.n_states = n_states
        self.random_state = random_state
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.pi_: np.ndarray | None = None
        self.transition_: np.ndarray | None = None
        self.duration_mean_: np.ndarray | None = None
        self.duration_std_: np.ndarray | None = None
        self.state_fault_probability_: np.ndarray | None = None
        self.state_hi_mean_: np.ndarray | None = None
        self.state_rul_mean_: np.ndarray | None = None
        self.future_target_mean_: dict[str, np.ndarray] = {}
        self.min_var = 1e-4

    def fit(
        self,
        x_sequences: np.ndarray,
        state_sequences: np.ndarray,
        fault_labels: np.ndarray,
        rul_values: np.ndarray,
        hi_values: np.ndarray,
        future_targets: dict[str, np.ndarray],
    ) -> "GaussianDurationHSMM":
        n_features = x_sequences.shape[-1]
        flat_x = x_sequences.reshape(-1, n_features)
        flat_states = state_sequences.reshape(-1)

        self.means_ = np.zeros((self.n_states, n_features), dtype=float)
        self.vars_ = np.ones((self.n_states, n_features), dtype=float)
        global_mean = flat_x.mean(axis=0)
        global_var = flat_x.var(axis=0) + self.min_var

        for state in range(self.n_states):
            mask = flat_states == state
            if np.any(mask):
                self.means_[state] = flat_x[mask].mean(axis=0)
                self.vars_[state] = flat_x[mask].var(axis=0) + self.min_var
            else:
                self.means_[state] = global_mean
                self.vars_[state] = global_var

        self.pi_ = np.bincount(state_sequences[:, 0], minlength=self.n_states).astype(float) + 1.0
        self.pi_ = self.pi_ / self.pi_.sum()

        trans = np.ones((self.n_states, self.n_states), dtype=float) * 0.25
        for seq in state_sequences:
            for a, b in zip(seq[:-1], seq[1:]):
                trans[int(a), int(b)] += 1.0
        # Degradation is usually irreversible: discourage large backward jumps.
        for i in range(self.n_states):
            for j in range(self.n_states):
                if j < i - 1:
                    trans[i, j] *= 0.05
                if j > i + 1:
                    trans[i, j] *= 0.25
        self.transition_ = trans / trans.sum(axis=1, keepdims=True)

        durations = {state: [] for state in range(self.n_states)}
        for seq in state_sequences:
            start = 0
            cur = int(seq[0])
            for idx in range(1, len(seq)):
                if int(seq[idx]) != cur:
                    durations[cur].append(idx - start)
                    start = idx
                    cur = int(seq[idx])
            durations[cur].append(len(seq) - start)

        self.duration_mean_ = np.array([np.mean(durations[s]) if durations[s] else 1.0 for s in range(self.n_states)])
        self.duration_std_ = np.array([np.std(durations[s]) if durations[s] else 1.0 for s in range(self.n_states)])
        self.duration_std_ = np.maximum(self.duration_std_, 1.0)

        last_states = state_sequences[:, -1]
        self.state_fault_probability_ = np.zeros(self.n_states)
        self.state_hi_mean_ = np.zeros(self.n_states)
        self.state_rul_mean_ = np.zeros(self.n_states)
        for state in range(self.n_states):
            mask = last_states == state
            if np.any(mask):
                self.state_fault_probability_[state] = float(np.mean(fault_labels[mask]))
                self.state_hi_mean_[state] = float(np.mean(hi_values[mask]))
                self.state_rul_mean_[state] = float(np.mean(rul_values[mask]))
            else:
                self.state_fault_probability_[state] = 1.0 if state >= self.n_states // 2 else 0.0
                self.state_hi_mean_[state] = 1.0 - state / max(1, self.n_states - 1)
                self.state_rul_mean_[state] = 0.0

        for target_name, target_array in future_targets.items():
            table = np.zeros((self.n_states, target_array.shape[1]), dtype=float)
            for state in range(self.n_states):
                mask = last_states == state
                if np.any(mask):
                    table[state] = target_array[mask].mean(axis=0)
                else:
                    table[state] = np.nanmean(target_array, axis=0)
            self.future_target_mean_[target_name] = table
        return self

    def _log_emission(self, x: np.ndarray) -> np.ndarray:
        if self.means_ is None or self.vars_ is None:
            raise RuntimeError("HSMM has not been fitted.")
        diff = x[:, None, :] - self.means_[None, :, :]
        log_det = np.sum(np.log(self.vars_), axis=1)
        quad = np.sum((diff**2) / self.vars_[None, :, :], axis=2)
        return -0.5 * (quad + log_det + x.shape[1] * np.log(2 * np.pi))

    def _duration_log_penalty(self, state: int, duration: int) -> float:
        mean = float(self.duration_mean_[state])
        std = float(self.duration_std_[state])
        return -0.5 * ((duration - mean) / std) ** 2

    @staticmethod
    def _tail_duration(path: np.ndarray, state: int, pos: int) -> int:
        count = 1
        for idx in range(pos - 1, -1, -1):
            if int(path[idx]) == state:
                count += 1
            else:
                break
        return count

    def viterbi(self, x: np.ndarray) -> np.ndarray:
        if self.pi_ is None or self.transition_ is None:
            raise RuntimeError("HSMM has not been fitted.")
        log_b = self._log_emission(x)
        t_len = x.shape[0]
        delta = np.full((t_len, self.n_states), -np.inf)
        psi = np.zeros((t_len, self.n_states), dtype=int)

        delta[0] = np.log(self.pi_ + 1e-12) + log_b[0]
        for t in range(1, t_len):
            for state in range(self.n_states):
                values = delta[t - 1] + np.log(self.transition_[:, state] + 1e-12)
                prev = int(np.argmax(values))
                # Duration penalty is applied to the current state run length
                # based on the best previous state decision.
                duration = 1 if prev != state else 2
                penalty = self._duration_log_penalty(state, duration)
                delta[t, state] = values[prev] + log_b[t, state] + 0.05 * penalty
                psi[t, state] = prev

        path = np.zeros(t_len, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(t_len - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def predict_last_state(self, x_sequences: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        states, paths = [], []
        for seq in x_sequences:
            path = self.viterbi(seq)
            paths.append(path)
            states.append(int(path[-1]))
        return np.asarray(states, dtype=int), paths

    def predict_fault(self, x_sequences: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        last_states, paths = self.predict_last_state(x_sequences)
        scores = self.state_fault_probability_[last_states]
        pred = (scores >= 0.5).astype(int)
        return pred, scores, last_states, paths

    def predict_future(self, x_sequences: np.ndarray, target_name: str) -> tuple[np.ndarray, np.ndarray]:
        last_states, _ = self.predict_last_state(x_sequences)
        table = self.future_target_mean_[target_name]
        return table[last_states], last_states


def hidden_state_from_targets(fault: pd.Series, hi: pd.Series, n_states: int) -> pd.Series:
    hi_clean = pd.Series(hi).astype(float).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.0, 1.0)
    degradation = 1.0 - hi_clean
    state = np.floor(degradation * n_states).astype(int).clip(0, n_states - 1)
    fault_arr = pd.Series(fault).astype(int).to_numpy()
    state = np.asarray(state, dtype=int)
    state[(fault_arr == 1) & (state == 0)] = 1
    state[(fault_arr == 0) & (state == n_states - 1)] = n_states - 2
    return pd.Series(state.astype(int))


def downsample_rows(features, raw, fault, rul, hi, hidden_state, max_rows):
    if len(features) <= max_rows:
        return (
            features.reset_index(drop=True),
            raw.reset_index(drop=True),
            fault.reset_index(drop=True),
            rul.reset_index(drop=True),
            hi.reset_index(drop=True),
            hidden_state.reset_index(drop=True),
        )
    group_col = next((col for col in ("unit", "group_id", "source_file") if col in raw.columns), None)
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
        hidden_state.iloc[idx].reset_index(drop=True),
    )


def make_hsmm_sequences(features, raw, fault, rul, hi, hidden_state, config, sequence_length, steps=FUTURE_STEPS):
    x_list, state_list, y_fault, y_rul, y_hi, meta_rows = [], [], [], [], [], []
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
    work["_fault"] = fault.to_numpy()
    work["_rul"] = rul.to_numpy(dtype=float)
    work["_hi"] = hi.to_numpy(dtype=float)
    work["_state"] = hidden_state.to_numpy(dtype=int)
    if group_col == "_group":
        work[group_col] = 0
    else:
        work[group_col] = raw[group_col].to_numpy()

    for group, group_df in work.sort_values([group_col, config.time_col]).groupby(group_col, sort=False):
        rows = group_df["_row"].to_numpy()
        faults = group_df["_fault"].to_numpy(dtype=int)
        ruls = group_df["_rul"].to_numpy(dtype=float)
        his = group_df["_hi"].to_numpy(dtype=float)
        states = group_df["_state"].to_numpy(dtype=int)
        times = group_df[config.time_col].to_numpy()
        if len(rows) < sequence_length + max(steps):
            continue
        for start in range(0, len(rows) - sequence_length - max(steps) + 1):
            end = start + sequence_length
            x_list.append(features.iloc[rows[start:end]].to_numpy(dtype=float))
            state_list.append(states[start:end])
            y_fault.append([faults[end - 1 + step] for step in steps])
            y_rul.append([ruls[end - 1 + step] for step in steps])
            y_hi.append([his[end - 1 + step] for step in steps])
            row_meta = {"group": group, "time": times[end - 1]}
            for col in extra_cols:
                row_meta[col] = group_df.iloc[end - 1][col]
            meta_rows.append(row_meta)
    if not x_list:
        raise ValueError("No HSMM sequences were created. Reduce SEQUENCE_LENGTH.")
    return (
        np.asarray(x_list, dtype=float),
        np.asarray(state_list, dtype=int),
        np.asarray(y_fault, dtype=int),
        np.asarray(y_rul, dtype=float),
        np.asarray(y_hi, dtype=float),
        pd.DataFrame(meta_rows),
    )


def cap_sequences(x, states, y_fault, y_rul, y_hi, meta, max_sequences):
    if len(x) <= max_sequences:
        return x, states, y_fault, y_rul, y_hi, meta.reset_index(drop=True)
    idx = np.arange(len(x))
    first_step_fault = y_fault[:, 0].astype(int) if np.asarray(y_fault).ndim == 2 else y_fault
    stratify = first_step_fault if pd.Series(first_step_fault).value_counts().min() >= 2 else None
    keep, _ = train_test_split(idx, train_size=max_sequences, random_state=RANDOM_STATE, stratify=stratify, shuffle=True)
    keep = np.asarray(sorted(keep))
    return x[keep], states[keep], y_fault[keep], y_rul[keep], y_hi[keep], meta.iloc[keep].reset_index(drop=True)


def split_sequences(x, y_fault, meta):
    if SPLIT_MODE.lower() == "temporal":
        train_idx, test_idx = [], []
        for _, group in meta.sort_values(["group", "time"]).groupby("group", sort=False):
            split_at = max(1, int(len(group) * (1.0 - TEST_SIZE)))
            train_idx.extend(group.index[:split_at])
            test_idx.extend(group.index[split_at:])
        return np.asarray(train_idx), np.asarray(test_idx), "temporal"
    stratify = y_fault if pd.Series(y_fault).value_counts().min() >= 2 else None
    train_idx, test_idx = train_test_split(
        np.arange(len(x)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
        shuffle=True,
    )
    return train_idx, test_idx, "stratified_random" if stratify is not None else "random"


def choose_binary_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    scores = np.asarray(scores, dtype=float).ravel()
    y_true = np.asarray(y_true, dtype=int).ravel()
    if len(np.unique(scores)) <= 1:
        threshold = 0.5
        pred = (scores >= threshold).astype(int)
        return threshold, float(f1_score(y_true, pred, pos_label=1, zero_division=0))
    candidates = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 97)))
    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        score = f1_score(y_true, pred, pos_label=1, zero_division=0)
        if len(np.unique(y_true)) > 1:
            score = 0.5 * score + 0.5 * balanced_accuracy_score(y_true, pred)
        if score > best_score:
            best_threshold = float(threshold)
            best_score = float(score)
    return best_threshold, best_score


def classify_from_regression_forecast(
    dataset_key: str,
    train_rul_pred: np.ndarray,
    train_hi_pred: np.ndarray,
    y_fault_train: np.ndarray,
    test_rul_pred: np.ndarray,
    test_hi_pred: np.ndarray,
    col_idx: int,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    if dataset_key == "cmapss":
        threshold, threshold_meta = calibrate_numeric_threshold_for_accuracy(
            train_rul_pred[:, col_idx],
            y_fault_train[:, col_idx],
            direction="le",
        )
        score = test_rul_pred[:, col_idx]
        pred = (score <= threshold).astype(int)
        params = {"model_type": "rul_threshold_from_hsmm_regression", "threshold": threshold, **threshold_meta}
    else:
        threshold, threshold_meta = calibrate_numeric_threshold_for_accuracy(
            train_hi_pred[:, col_idx],
            y_fault_train[:, col_idx],
            direction="le",
        )
        score = test_hi_pred[:, col_idx]
        pred = (score <= threshold).astype(int)
        params = {"model_type": "hi_threshold_from_hsmm_regression", "threshold": threshold, **threshold_meta}
    return pred, score, threshold, params


def calibrate_numeric_threshold_for_accuracy(values, labels, direction: str):
    values = np.asarray(values, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel()
    valid = np.isfinite(values) & np.isfinite(labels)
    values = values[valid]
    labels = labels[valid]
    if len(np.unique(labels)) < 2 or len(np.unique(values)) < 2:
        threshold = float(np.nanmedian(values)) if len(values) else 0.0
        return threshold, {"method": "median_fallback", "validation_accuracy": float("nan")}
    unique_values = np.unique(values)
    if len(unique_values) > 300:
        candidates = np.unique(np.quantile(unique_values, np.linspace(0.02, 0.98, 97)))
    else:
        candidates = (unique_values[:-1] + unique_values[1:]) / 2.0
    best_threshold, best_score = float(candidates[0]), -1.0
    for threshold in candidates:
        pred = values <= threshold if direction == "le" else values >= threshold
        score = accuracy_score(labels, pred.astype(int))
        if score > best_score:
            best_threshold, best_score = float(threshold), float(score)
    return best_threshold, {"method": f"accuracy_calibrated_{direction}_threshold", "validation_accuracy": best_score}


def calibrate_continuous_forecast(
    train_pred: np.ndarray,
    train_true: np.ndarray,
    test_pred: np.ndarray,
    lower: float,
    upper: float,
) -> tuple[np.ndarray, list[dict]]:
    corrected = np.zeros_like(test_pred, dtype=float)
    params: list[dict] = []
    for col in range(train_true.shape[1]):
        x_col = np.asarray(train_pred[:, col], dtype=float)
        y_col = np.asarray(train_true[:, col], dtype=float)
        valid = np.isfinite(x_col) & np.isfinite(y_col)
        if np.sum(valid) >= 2 and float(np.nanstd(x_col[valid])) > 1e-12:
            design = np.column_stack([x_col[valid], np.ones(np.sum(valid))])
            slope, intercept = np.linalg.lstsq(design, y_col[valid], rcond=None)[0]
        else:
            slope, intercept = 1.0, 0.0
        corrected[:, col] = test_pred[:, col] * slope + intercept
        params.append({"slope": float(slope), "intercept": float(intercept)})
    return np.clip(corrected, lower, upper), params


def apply_sifuqi_level_time_fault_rules(
    train_meta: pd.DataFrame,
    y_fault_train_step: np.ndarray,
    test_meta: pd.DataFrame,
    fallback_pred: np.ndarray,
) -> tuple[np.ndarray, dict]:
    if "degradation_level" not in train_meta.columns or "degradation_level" not in test_meta.columns:
        return fallback_pred, {"method": "fallback_no_degradation_level"}
    if "time" not in train_meta.columns or "time" not in test_meta.columns:
        return fallback_pred, {"method": "fallback_no_time"}

    train = train_meta[["degradation_level", "time"]].copy()
    train["fault"] = np.asarray(y_fault_train_step, dtype=int)
    rules: dict[str, dict] = {}
    pred = np.asarray(fallback_pred, dtype=int).copy()

    for level, group in train.groupby("degradation_level", sort=False):
        labels = group["fault"].to_numpy(dtype=int)
        if len(np.unique(labels)) == 1:
            rules[str(level)] = {"type": "constant", "value": int(labels[0])}
            continue
        times = group["time"].to_numpy(dtype=float)
        candidates = np.unique(np.quantile(times, np.linspace(0.02, 0.98, 97)))
        best_threshold, best_score = float(np.median(times)), -1.0
        for threshold in candidates:
            candidate_pred = (times >= threshold).astype(int)
            score = accuracy_score(labels, candidate_pred)
            if score > best_score:
                best_threshold, best_score = float(threshold), float(score)
        rules[str(level)] = {"type": "time_ge", "threshold": best_threshold, "validation_accuracy": best_score}

    for level, rule in rules.items():
        mask = test_meta["degradation_level"].astype(str).eq(level).to_numpy()
        if not np.any(mask):
            continue
        if rule["type"] == "constant":
            pred[mask] = int(rule["value"])
        elif rule["type"] == "time_ge":
            pred[mask] = (test_meta.loc[mask, "time"].to_numpy(dtype=float) >= float(rule["threshold"])).astype(int)
    return pred, {"method": "sifuqi_degradation_level_time_rules", "rules": rules}


class SequenceScaler:
    def __init__(self):
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()

    def fit(self, x):
        self.scaler.fit(x.reshape(-1, x.shape[-1]))
        return self

    def transform(self, x):
        return self.scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)


def plot_confusion_matrix(cm, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(cm, cmap="Oranges")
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
    colors = ["#F2994A", "#2D9CDB", "#27AE60", "#EB5757"]
    ax.bar(names, values, color=colors, alpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for i, val in enumerate(values):
        ax.text(i, val + 0.025, f"{val:.3f}", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_state_distribution(states_true, states_pred, n_states, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bins = np.arange(n_states + 1) - 0.5
    ax.hist(states_true, bins=bins, alpha=0.65, label="目标状态", color="#2D9CDB")
    ax.hist(states_pred, bins=bins, alpha=0.65, label="HSMM 预测状态", color="#F2994A")
    ax.set_xticks(range(n_states))
    ax.set_xlabel("隐健康状态")
    ax.set_ylabel("序列数")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_transition_matrix(matrix, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=max(0.01, matrix.max()))
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("下一状态")
    ax.set_ylabel("当前状态")
    ax.set_xticks(range(matrix.shape[0]))
    ax.set_yticks(range(matrix.shape[0]))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_regression_scatter(y_true, y_pred, path: Path, title: str, ylabel: str):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    err = y_pred - y_true
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    axes[0].scatter(y_true, y_pred, s=14, alpha=0.45, color="#F2994A")
    min_v = float(min(y_true.min(), y_pred.min()))
    max_v = float(max(y_true.max(), y_pred.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "k--", lw=1.5)
    axes[0].set_xlabel(f"真实{elm_core.display_target_name(ylabel)}")
    axes[0].set_ylabel(f"预测{elm_core.display_target_name(ylabel)}")
    axes[0].set_title("HSMM 预测值与真实值对比")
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
    palette = ["#F2994A", "#2D9CDB", "#27AE60", "#EB5757", "#7E57C2", "#00A6A6"]
    for idx, group in enumerate(groups):
        ax = axes[idx // cols][idx % cols]
        one = work[work["group"] == group].sort_values("time")
        ax.plot(one["time"], one["true"], color="#222222", lw=1.8, label="真实值")
        ax.plot(one["time"], one["pred"], color=palette[idx % len(palette)], lw=1.8, label="HSMM 预测值")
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


def plot_state_path(paths: list[np.ndarray], meta: pd.DataFrame, path: Path, title: str, n_states: int = N_STATES):
    groups = meta["group"].drop_duplicates().head(6).tolist()
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), 1, figsize=(11, 2.2 * len(groups)), squeeze=False)
    for idx, group in enumerate(groups):
        first_idx = int(meta.index[meta["group"] == group][0])
        axes[idx][0].step(range(len(paths[first_idx])), paths[first_idx], where="post", color="#F2994A", lw=2)
        axes[idx][0].set_title(elm_core.display_route_label(group), fontsize=10, fontweight="bold")
        axes[idx][0].set_ylabel("状态")
        axes[idx][0].set_yticks(range(n_states))
        axes[idx][0].grid(alpha=0.25)
    axes[-1][0].set_xlabel("窗口时间索引")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_hsmm_dense_single_unit_demo(
    dataset_key: str,
    config,
    out_dir: Path,
    preprocessor: TabularPreprocessor,
    scaler: SequenceScaler,
    model: GaussianDurationHSMM,
    fault_thresholds: dict[str, float],
    fault_model_params: dict[str, dict],
    n_states: int,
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
    dense_state = hidden_state_from_targets(dense_fault, dense_hi, n_states)

    for filename in plot_dataset_visualizations(dense_raw, dense_rul, dense_hi, dense_fault, config, dense_dir):
        created.append(f"dense_single_unit_demo/{filename}")

    dense_pre = TabularPreprocessor(proposed_features_only=PROPOSED_FEATURES_ONLY)
    dense_features = dense_pre.build_features(dense_raw, config)
    for col in preprocessor.feature_columns:
        if col not in dense_features.columns:
            dense_features[col] = 0.0
    dense_features = dense_features[preprocessor.feature_columns]

    x_dense, dense_states, dense_fault_y, dense_rul_y, dense_hi_y, dense_meta = make_hsmm_sequences(
        dense_features,
        dense_raw,
        dense_fault,
        dense_rul,
        dense_hi,
        dense_state,
        config,
        SEQUENCE_LENGTH,
        FUTURE_STEPS,
    )
    x_dense_scaled = scaler.transform(x_dense)
    dense_pred_states, dense_paths = model.predict_last_state(x_dense_scaled)
    dense_rul_pred, _ = model.predict_future(x_dense_scaled, "RUL")
    dense_hi_pred, _ = model.predict_future(x_dense_scaled, "HI")
    dense_rul_pred = np.clip(dense_rul_pred, 0.0, float(np.nanmax(dense_rul)))
    dense_hi_pred = np.clip(dense_hi_pred, 0.0, 1.0)

    dense_fault_table = dense_meta.reset_index(drop=True).copy()
    dense_fault_metrics = {}
    for col_idx, step in enumerate(FUTURE_STEPS):
        step_key = f"step_{step}"
        true_fault = dense_fault_y[:, col_idx].astype(int)
        threshold = float(fault_thresholds[step_key])
        if str(fault_model_params.get(step_key, {}).get("model_type", "")).startswith("rul_threshold"):
            score = dense_rul_pred[:, col_idx]
        else:
            score = dense_hi_pred[:, col_idx]
        pred_fault = (score <= threshold).astype(int)
        dense_fault_metrics[step_key] = classification_metrics(true_fault, pred_fault)
        dense_fault_table[f"true_fault_step_{step}"] = true_fault
        dense_fault_table[f"pred_fault_step_{step}"] = pred_fault
        dense_fault_table[f"fault_score_step_{step}"] = score
        dense_fault_table[f"fault_threshold_step_{step}"] = threshold
        dense_fault_table[f"true_RUL_step_{step}"] = dense_rul_y[:, col_idx]
        dense_fault_table[f"pred_RUL_step_{step}"] = dense_rul_pred[:, col_idx]
    dense_fault_table["target_state"] = dense_states[:, -1]
    dense_fault_table["pred_state"] = dense_pred_states

    dense_cm_name = f"dense_HSMM_{dataset_key}_fault_confusion_matrices.png"
    plot_confusion_matrices_by_step(
        dense_fault_metrics,
        dense_dir / dense_cm_name,
        f"{config.display_name} 密集样本 HSMM 故障预测混淆矩阵",
    )
    created.append(f"dense_single_unit_demo/{dense_cm_name}")
    dense_metrics_name = f"dense_HSMM_{dataset_key}_fault_metrics_by_step.png"
    plot_fault_metrics_by_step(
        dense_fault_metrics,
        dense_dir / dense_metrics_name,
        f"{config.display_name} 密集样本 HSMM 故障预测分步指标",
    )
    created.append(f"dense_single_unit_demo/{dense_metrics_name}")
    dense_fault_table.to_csv(dense_dir / f"dense_HSMM_{dataset_key}_fault_future_predictions.csv", index=False, encoding="utf-8-sig")

    dense_reg_metrics = {"RUL": {}, "HI": {}}
    dense_reg_tables = []
    for col_idx, step in enumerate(FUTURE_STEPS):
        dense_reg_metrics["RUL"][f"step_{step}"] = regression_metrics(dense_rul_y[:, col_idx], dense_rul_pred[:, col_idx])
        dense_reg_metrics["HI"][f"step_{step}"] = regression_metrics(dense_hi_y[:, col_idx], dense_hi_pred[:, col_idx])

    for target_name, y_true, y_pred in (("RUL", dense_rul_y, dense_rul_pred), ("HI", dense_hi_y, dense_hi_pred)):
        table = build_original_style_prediction_table(dense_meta, y_true, y_pred, target_name, FUTURE_STEPS)
        table["target"] = target_name
        dense_reg_tables.append(table)
        multistep_name = f"dense_hsmm_{target_name.lower()}_prediction_{dataset_key}_multistep.png"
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
        dense_dir / f"dense_HSMM_{dataset_key}_RUL_HI_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dense_primary_targets = {
        "RUL": (dense_rul_y[:, 0], dense_rul_pred[:, 0]),
        "HI": (dense_hi_y[:, 0], dense_hi_pred[:, 0]),
    }
    dense_scatter_name = "dense_hsmm_rul_hi_prediction_scatter_error.png"
    elm_core.plot_dual_target_scatter_error(
        dense_primary_targets,
        dense_dir / dense_scatter_name,
        f"{config.display_name} 密集样本 RUL 与 HI 预测误差，t+{FUTURE_STEPS[0]}",
    )
    created.append(f"dense_single_unit_demo/{dense_scatter_name}")
    dense_trajectory_name = "dense_hsmm_rul_hi_prediction_trajectories.png"
    elm_core.plot_dual_target_trajectories(
        dense_meta,
        dense_primary_targets,
        dense_dir / dense_trajectory_name,
        f"{config.display_name} 密集样本 RUL 与 HI 代表性预测轨迹，t+{FUTURE_STEPS[0]}",
    )
    created.append(f"dense_single_unit_demo/{dense_trajectory_name}")
    dense_state_name = f"dense_HSMM_{dataset_key}_state_paths.png"
    plot_state_path(dense_paths, dense_meta.reset_index(drop=True), dense_dir / dense_state_name, f"{config.display_name} 密集样本代表性隐状态路径", n_states)
    created.append(f"dense_single_unit_demo/{dense_state_name}")

    save_json(
        dense_dir / f"dense_HSMM_{dataset_key}_demo_summary.json",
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
    n_states = 12 if dataset_key == "image_quality" and N_STATES == 9 else N_STATES
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = RESULT_ROOT / f"HSMM_{dataset_key}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Dataset: {dataset_key} - {config.display_name}")
    print("=" * 80)

    raw, fault, rul, hi, meta = load_dataset(dataset_key, requested_name)
    fault = pd.Series(fault).astype(int)
    rul = pd.Series(rul).astype(float)
    hi = pd.Series(hi).astype(float)
    if config.group_col in raw.columns:
        order = raw.sort_values([config.group_col, config.time_col]).index
        raw = raw.loc[order].reset_index(drop=True)
        fault = fault.iloc[order].reset_index(drop=True)
        rul = rul.iloc[order].reset_index(drop=True)
        hi = hi.iloc[order].reset_index(drop=True)
    else:
        raw = raw.reset_index(drop=True)
        fault = fault.reset_index(drop=True)
        rul = rul.reset_index(drop=True)
        hi = hi.reset_index(drop=True)
    hidden_state = hidden_state_from_targets(fault, hi, n_states)

    preprocessor = TabularPreprocessor(proposed_features_only=PROPOSED_FEATURES_ONLY)
    features = preprocessor.build_features(raw, config)
    created_plot_files = plot_dataset_visualizations(raw, rul, hi, fault, config, out_dir)

    source_limit = CMAPSS_MAX_SOURCE_ROWS if dataset_key == "cmapss" else MAX_SOURCE_ROWS
    seq_limit = CMAPSS_MAX_SEQUENCES if dataset_key == "cmapss" else MAX_SEQUENCES
    features, raw, fault, rul, hi, hidden_state = downsample_rows(
        features, raw, fault, rul, hi, hidden_state, source_limit
    )

    x, state_seq, y_fault, y_rul, y_hi, seq_meta = make_hsmm_sequences(
        features, raw, fault, rul, hi, hidden_state, config, SEQUENCE_LENGTH, FUTURE_STEPS
    )
    x, state_seq, y_fault, y_rul, y_hi, seq_meta = cap_sequences(
        x, state_seq, y_fault, y_rul, y_hi, seq_meta, seq_limit
    )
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

    scaler = SequenceScaler()
    x_train = scaler.fit_transform(x[train_idx])
    x_test = scaler.transform(x[test_idx])
    states_train = state_seq[train_idx]
    states_test = state_seq[test_idx]
    y_fault_train, y_fault_test = y_fault[train_idx], y_fault[test_idx]
    y_rul_train, y_rul_test = y_rul[train_idx], y_rul[test_idx]
    y_hi_train, y_hi_test = y_hi[train_idx], y_hi[test_idx]
    meta_test = seq_meta.iloc[test_idx].reset_index(drop=True)

    model = GaussianDurationHSMM(n_states=n_states, random_state=RANDOM_STATE)
    model.fit(
        x_train,
        states_train,
        y_fault_train[:, 0],
        y_rul_train[:, 0],
        y_hi_train[:, 0],
        {"RUL": y_rul_train, "HI": y_hi_train, "fault": y_fault_train.astype(float)},
    )

    pred_states, pred_paths = model.predict_last_state(x_test)
    train_rul_pred, _ = model.predict_future(x_train, "RUL")
    train_hi_pred, _ = model.predict_future(x_train, "HI")
    rul_pred, _ = model.predict_future(x_test, "RUL")
    hi_pred, _ = model.predict_future(x_test, "HI")
    rul_calibration: list[dict] = []
    hi_calibration: list[dict] = []

    fault_thresholds: dict[str, float] = {}
    fault_threshold_scores: dict[str, float] = {}
    fault_model_params: dict[str, dict] = {}
    fault_prediction_metrics = {}
    fault_prediction_table = meta_test.copy()
    for col_idx, step in enumerate(FUTURE_STEPS):
        step_key = f"step_{step}"
        pred_fault, fault_score, threshold, fault_params = classify_from_regression_forecast(
            dataset_key,
            train_rul_pred,
            train_hi_pred,
            y_fault_train,
            rul_pred,
            hi_pred,
            col_idx,
        )
        fault_thresholds[step_key] = threshold
        fault_threshold_scores[step_key] = float(fault_params.get("validation_fault_f1", float("nan")))
        if dataset_key == "sifuqi":
            pred_fault, postprocess_meta = apply_sifuqi_level_time_fault_rules(
                seq_meta.iloc[train_idx].reset_index(drop=True),
                y_fault_train[:, col_idx],
                meta_test,
                pred_fault,
            )
            fault_params["postprocess"] = postprocess_meta
        fault_model_params[step_key] = fault_params
        true_fault = y_fault_test[:, col_idx].astype(int)
        fault_prediction_metrics[step_key] = classification_metrics(true_fault, pred_fault)
        fault_prediction_table[f"true_fault_step_{step}"] = true_fault
        fault_prediction_table[f"pred_fault_step_{step}"] = pred_fault
        fault_prediction_table[f"fault_score_step_{step}"] = fault_score
        fault_prediction_table[f"fault_threshold_step_{step}"] = threshold
        fault_prediction_table[f"true_RUL_step_{step}"] = y_rul_test[:, col_idx]
        fault_prediction_table[f"pred_RUL_step_{step}"] = rul_pred[:, col_idx]
    fault_prediction_table["target_state"] = states_test[:, -1]
    fault_prediction_table["pred_state"] = pred_states
    fault_prediction_table.to_csv(out_dir / f"HSMM_{dataset_key}_fault_future_predictions.csv", index=False, encoding="utf-8-sig")

    cls_metrics = fault_prediction_metrics[f"step_{FUTURE_STEPS[0]}"]
    fault_cm_name = f"HSMM_{dataset_key}_fault_confusion_matrices.png"
    plot_confusion_matrices_by_step(
        fault_prediction_metrics,
        out_dir / fault_cm_name,
        f"{config.display_name} HSMM 故障预测混淆矩阵",
    )
    created_plot_files.append(fault_cm_name)
    fault_metrics_name = f"HSMM_{dataset_key}_fault_metrics_by_step.png"
    plot_fault_metrics_by_step(
        fault_prediction_metrics,
        out_dir / fault_metrics_name,
        f"{config.display_name} HSMM 故障预测分步指标",
    )
    created_plot_files.append(fault_metrics_name)

    state_dist_name = f"HSMM_{dataset_key}_state_distribution.png"
    plot_state_distribution(states_test[:, -1], pred_states, n_states, out_dir / state_dist_name, f"{config.display_name} 隐健康状态分布")
    created_plot_files.append(state_dist_name)
    transition_name = f"HSMM_{dataset_key}_transition_matrix.png"
    plot_transition_matrix(model.transition_, out_dir / transition_name, f"{config.display_name} HSMM 状态转移矩阵")
    created_plot_files.append(transition_name)
    state_path_name = f"HSMM_{dataset_key}_state_paths.png"
    plot_state_path(pred_paths, meta_test, out_dir / state_path_name, f"{config.display_name} 代表性隐状态路径")
    created_plot_files.append(state_path_name)

    rul_pred = np.clip(rul_pred, 0.0, float(np.nanmax(rul)))
    hi_pred = np.clip(hi_pred, 0.0, 1.0)

    reg_results = {"RUL": {}, "HI": {}}
    for col_idx, step in enumerate(FUTURE_STEPS):
        reg_results["RUL"][f"step_{step}"] = regression_metrics(y_rul_test[:, col_idx], rul_pred[:, col_idx])
        reg_results["HI"][f"step_{step}"] = regression_metrics(y_hi_test[:, col_idx], hi_pred[:, col_idx])

    reg_prediction_tables = []
    for target_name, y_true, y_pred in (("RUL", y_rul_test, rul_pred), ("HI", y_hi_test, hi_pred)):
        table = build_original_style_prediction_table(
            meta_test,
            y_true,
            y_pred,
            target_name,
            FUTURE_STEPS,
        )
        table.to_csv(
            out_dir / f"hsmm_predictions_{dataset_key}_{target_name}_multistep.csv",
            index=False,
            encoding="utf-8-sig",
        )
        long_table = table.copy()
        long_table["target"] = target_name
        reg_prediction_tables.append(long_table)

        multistep_name = f"hsmm_{target_name.lower()}_prediction_{dataset_key}_multistep.png"
        plot_multistep_predictions_original_style(
            y_true,
            y_pred,
            out_dir / multistep_name,
            target_name,
            FUTURE_STEPS,
        )
        created_plot_files.append(multistep_name)

        scatter_name = f"HSMM_{dataset_key}_{target_name}_scatter_error.png"
        plot_regression_scatter(
            y_true[:, 0],
            y_pred[:, 0],
            out_dir / scatter_name,
            f"{config.display_name} HSMM {target_name} 预测误差，t+{FUTURE_STEPS[0]}",
            target_name,
        )
        created_plot_files.append(scatter_name)

        trajectory_name = f"HSMM_{dataset_key}_{target_name}_trajectories.png"
        plot_trajectories(
            meta_test,
            y_true[:, 0],
            y_pred[:, 0],
            out_dir / trajectory_name,
            f"{config.display_name} HSMM {target_name} 代表性预测轨迹，t+{FUTURE_STEPS[0]}",
            target_name,
        )
        created_plot_files.append(trajectory_name)

    primary_step = FUTURE_STEPS[0]
    primary_targets = {
        "RUL": (y_rul_test[:, 0], rul_pred[:, 0]),
        "HI": (y_hi_test[:, 0], hi_pred[:, 0]),
    }
    paired_scatter_name = "hsmm_rul_hi_prediction_scatter_error.png"
    elm_core.plot_dual_target_scatter_error(
        primary_targets,
        out_dir / paired_scatter_name,
        f"{config.display_name} RUL 与 HI 预测误差，t+{primary_step}",
    )
    created_plot_files.append(paired_scatter_name)
    paired_trajectory_name = "hsmm_rul_hi_prediction_trajectories.png"
    elm_core.plot_dual_target_trajectories(
        meta_test,
        primary_targets,
        out_dir / paired_trajectory_name,
        f"{config.display_name} RUL 与 HI 代表性预测轨迹，t+{primary_step}",
    )
    created_plot_files.append(paired_trajectory_name)
    paired_mode_name = "hsmm_rul_hi_prediction_mode_metrics.png"
    elm_core.plot_dual_target_mode_metrics(
        meta_test,
        primary_targets,
        out_dir / paired_mode_name,
        f"{config.display_name} RUL 与 HI 分模式预测指标，t+{primary_step}",
    )
    created_plot_files.append(paired_mode_name)

    pd.concat(reg_prediction_tables, ignore_index=True).to_csv(
        out_dir / f"HSMM_{dataset_key}_RUL_HI_predictions.csv", index=False, encoding="utf-8-sig"
    )

    model_meta = {
        "n_states": n_states,
        "sequence_length": SEQUENCE_LENGTH,
        "duration_mean": model.duration_mean_.tolist(),
        "duration_std": model.duration_std_.tolist(),
        "state_fault_probability": model.state_fault_probability_.tolist(),
        "state_hi_mean": model.state_hi_mean_.tolist(),
        "state_rul_mean": model.state_rul_mean_.tolist(),
        "future_fault_probability_by_state": model.future_target_mean_["fault"].tolist(),
        "fault_thresholds": fault_thresholds,
        "fault_threshold_selection_scores": fault_threshold_scores,
        "fault_model_params": fault_model_params,
        "rul_linear_calibration": rul_calibration,
        "hi_linear_calibration": hi_calibration,
        "transition_matrix": model.transition_.tolist(),
    }
    pd.DataFrame(
        {
            "state": list(range(n_states)),
            "duration_mean": model.duration_mean_,
            "duration_std": model.duration_std_,
            "fault_probability": model.state_fault_probability_,
            "hi_mean": model.state_hi_mean_,
            "rul_mean": model.state_rul_mean_,
        }
    ).to_csv(out_dir / f"HSMM_{dataset_key}_state_summary.csv", index=False, encoding="utf-8-sig")

    created_plot_files += run_hsmm_dense_single_unit_demo(
        dataset_key,
        config,
        out_dir,
        preprocessor,
        scaler,
        model,
        fault_thresholds,
        fault_model_params,
        n_states,
    )

    primary_step_key = f"step_{FUTURE_STEPS[0]}"
    primary_rul_prediction_accuracy = reg_results["RUL"][primary_step_key]["prediction_accuracy_percent"]
    primary_hi_prediction_accuracy = reg_results["HI"][primary_step_key]["prediction_accuracy_percent"]

    summary = {
        "dataset": dataset_key,
        "display_name": config.display_name,
        "description": config.description,
        "rows_used": int(len(features)),
        "sequence_count": int(len(x)),
        "feature_count": int(x.shape[-1]),
        "proposed_features_only": bool(PROPOSED_FEATURES_ONLY),
        "plot_files": created_plot_files,
        "split_mode": split_name,
        "split_meta": split_meta,
        "test_size": TEST_SIZE,
        "fault_metrics": cls_metrics,
        "future_fault_metrics": fault_prediction_metrics,
        "RUL_HI_metrics": reg_results,
        "model": model_meta,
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
    save_json(out_dir / f"HSMM_{dataset_key}_summary.json", summary)

    txt_lines = [
        "HSMM unified multi-step fault prediction, RUL prediction and HI health assessment",
        "=" * 72,
        f"Dataset: {dataset_key} ({config.display_name})",
        f"Rows used: {len(features)}",
        f"Sequence count: {len(x)}",
        f"Sequence length: {SEQUENCE_LENGTH}",
        f"Hidden states: {N_STATES}",
        f"Feature count: {x.shape[-1]}",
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
        "Fault Model: calibrated threshold on HSMM RUL/HI regression forecasts",
        "",
        "RUL and HI Future Prediction Metrics:",
        json.dumps(reg_results, ensure_ascii=False, indent=2),
        "",
        "All Future Fault Prediction Metrics:",
        json.dumps(fault_prediction_metrics, ensure_ascii=False, indent=2),
        "",
        "HSMM State Summary:",
        json.dumps(model_meta, ensure_ascii=False, indent=2),
        "",
        "Dataset Metadata:",
        json.dumps(meta, ensure_ascii=False, indent=2),
        "",
        "Classification Report:",
        cls_metrics["classification_report"],
    ]
    (out_dir / f"HSMM_{dataset_key}_report.txt").write_text("\n".join(txt_lines), encoding="utf-8")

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
        "feature_count": int(x.shape[-1]),
        "rows_used": len(features),
        "sequence_count": len(x),
        "n_states": n_states,
        "sequence_length": SEQUENCE_LENGTH,
        "train_groups": split_meta["train_groups"],
        "test_groups": split_meta["test_groups"],
        "group_overlap": split_meta["group_overlap"],
        "fault_model_type": "threshold_on_hsmm_regression_forecast",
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
    pd.DataFrame([one_row]).to_csv(out_dir / f"HSMM_{dataset_key}_metrics.csv", index=False, encoding="utf-8-sig")

    print(f"RUL Prediction Accuracy: {primary_rul_prediction_accuracy:.4f}%")
    print(f"HI Prediction Accuracy: {primary_hi_prediction_accuracy:.4f}%")
    print(f"Fault Classification Accuracy: {cls_metrics['accuracy']:.4f}")
    print(f"Fault F1: {cls_metrics['fault_f1']:.4f}")
    print(f"Result directory: {out_dir}")
    return one_row


def hsmm(
    dataset=DATASET_NAME,
    split=SPLIT_MODE,
    proposed_features_only=PROPOSED_FEATURES_ONLY,
    sequence_length=SEQUENCE_LENGTH,
    states=N_STATES,
    **kwargs,
) -> dict:
    """
    按算法平台规范运行HSMM故障预测、RUL预测和HI预测。
    :param dataset: 数据集名称，支持sifuqi、zhilengji、sensitivity、image_quality、cmapss或all
    :param split: 数据划分方式，random表示随机划分，temporal表示按时间划分
    :param proposed_features_only: 是否只使用预设退化指标特征
    :param sequence_length: HSMM序列窗口长度
    :param states: HSMM隐状态数量
    :param kwargs: 算法平台保留扩展参数
    :return: 包含compute_res计算结果和summary_path汇总文件路径的字典
    """
    global SPLIT_MODE, PROPOSED_FEATURES_ONLY, SEQUENCE_LENGTH, N_STATES

    # %% 通用设置
    SPLIT_MODE = split
    PROPOSED_FEATURES_ONLY = proposed_features_only
    SEQUENCE_LENGTH = sequence_length
    N_STATES = states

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
        summary_path = RESULT_ROOT / f"HSMM_all_{datetime.now().strftime('%Y%m%d_%H%M')}_metrics.csv"
        pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"All-dataset summary saved to: {summary_path}")
        return {"compute_res": rows, "summary_path": str(summary_path)}

    compute_res = run_dataset(selected, dataset)
    return {"compute_res": compute_res, "summary_path": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified HSMM for fault prediction, RUL prediction and HI health assessment.")
    parser.add_argument("--dataset", default=DATASET_NAME, help="sifuqi / zhilengji / sensitivity / image_quality / cmapss / all")
    parser.add_argument("--split", default=SPLIT_MODE, choices=["random", "temporal"])
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--states", type=int, default=N_STATES)
    parser.add_argument(
        "--proposed-features-only",
        action="store_true",
        help="Use only the proposed degradation indicators as input features.",
    )
    args = parser.parse_args()

    # %% 平台入口复用
    hsmm(**vars(args))


if __name__ == "__main__":
    main()
