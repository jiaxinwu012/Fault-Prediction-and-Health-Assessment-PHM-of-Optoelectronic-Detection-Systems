# -*- coding: utf-8 -*-
"""
这里的思路是训练健康样本，然后计算和健康样本的偏离指标DV，
因此这里构建的DV用来描述退化程度；
但是RUL不准确，需要寿命预测的话需要重新训练和改进。
Final integrated version:
GMM-based degradation assessment for C-MAPSS

Main ideas:
1. Use early-life train samples as healthy baseline
2. Train healthy-state GMM
3. Compute anomaly score using negative log-likelihood under healthy GMM
4. Convert anomaly score to DV by empirical percentile relative to healthy baseline
5. Smooth DV to obtain a gradual degradation trend
6. Automatically determine failure threshold from data
7. Estimate RUL with slope check + cap to avoid unrealistic values

Author: ChatGPT revised final version
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings(
    "ignore",
    message="KMeans is known to have a memory leak on Windows with MKL"
)

import argparse
from collections import defaultdict
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ============================================================
# 1. Data Loading
# ============================================================
def load_cmapss_file(path: str) -> pd.DataFrame:
    col_names = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 27)]
    return pd.read_csv(path, sep=r"\s+", header=None, names=col_names)


# ============================================================
# 2. Preprocessing
# ============================================================
def fill_missing_values(df: pd.DataFrame, sensors: List[str]) -> pd.DataFrame:
    df = df.copy()
    df[sensors] = df.groupby("unit")[sensors].transform(lambda x: x.ffill().bfill())
    for s in sensors:
        if df[s].isna().any():
            df[s] = df[s].fillna(df[s].median())
    return df


def remove_low_variance_features(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    sensors: List[str],
    threshold: float = 1e-8
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    variances = df_train[sensors].var()
    selected = [s for s in sensors if variances[s] > threshold]
    removed = [s for s in sensors if s not in selected]

    print(f"\nSelected {len(selected)} sensors out of {len(sensors)}.")
    if removed:
        print("Removed low-variance sensors:", removed)

    return df_train.copy(), df_test.copy(), selected


def smooth_per_unit(df: pd.DataFrame, sensors: List[str], window: int = 3) -> pd.DataFrame:
    if window <= 1:
        return df.copy()

    parts = []
    for uid, g in df.groupby("unit"):
        g = g.sort_values("cycle").copy()
        g[sensors] = g[sensors].rolling(window=window, min_periods=1).mean()
        parts.append(g)

    return pd.concat(parts, axis=0).sort_values(["unit", "cycle"]).reset_index(drop=True)


def build_baseline_dataframe(
    df_train: pd.DataFrame,
    baseline_mode: str = "first_k",
    baseline_k: int = 20,
    baseline_ratio: float = 0.2
) -> pd.DataFrame:
    rows = []
    for uid, g in df_train.groupby("unit"):
        g = g.sort_values("cycle")
        if baseline_mode == "first_k":
            sel = g.head(baseline_k)
        elif baseline_mode == "first_ratio":
            n = max(1, int(len(g) * baseline_ratio))
            sel = g.head(n)
        else:
            raise ValueError("Unknown baseline_mode.")
        rows.append(sel)

    return pd.concat(rows, axis=0).sort_values(["unit", "cycle"]).reset_index(drop=True)


def compute_windowed_features(
    df: pd.DataFrame,
    sensors: List[str],
    window_size: int = 5,
    include_std: bool = True,
    include_slope: bool = True
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Window features:
    - mean
    - std (optional)
    - slope (optional)
    """
    features = []
    mapping = []

    for uid, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        arr = g[sensors].values
        cycles = g["cycle"].values

        for i in range(len(arr)):
            start = max(0, i - window_size + 1)
            win = arr[start:i + 1]

            parts = []

            feat_mean = win.mean(axis=0)
            parts.append(feat_mean)

            if include_std:
                feat_std = win.std(axis=0)
                parts.append(feat_std)

            if include_slope:
                if len(win) >= 2:
                    x = np.arange(len(win))
                    x_mean = x.mean()
                    x_var = np.sum((x - x_mean) ** 2) + 1e-12
                    slopes = []
                    for j in range(win.shape[1]):
                        y = win[:, j]
                        y_mean = y.mean()
                        slope = np.sum((x - x_mean) * (y - y_mean)) / x_var
                        slopes.append(slope)
                    feat_slope = np.array(slopes)
                else:
                    feat_slope = np.zeros(win.shape[1], dtype=float)
                parts.append(feat_slope)

            feat = np.concatenate(parts, axis=0)
            features.append(feat)
            mapping.append((int(uid), int(cycles[i])))

    return np.vstack(features), mapping


# ============================================================
# 3. DV Construction Utilities
# ============================================================
def empirical_cdf_score(scores: np.ndarray, ref_scores: np.ndarray) -> np.ndarray:
    ref_sorted = np.sort(ref_scores)
    n = len(ref_sorted)
    dv = np.searchsorted(ref_sorted, scores, side="right") / max(n, 1)
    return np.clip(dv, 0.0, 1.0)


def moving_average(x: np.ndarray, w: int = 5) -> np.ndarray:
    if w <= 1:
        return x.copy()
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        start = max(0, i - w + 1)
        out[i] = np.mean(x[start:i + 1])
    return out


def exponential_smoothing_per_unit(
    values: np.ndarray,
    mapping: List[Tuple[int, int]],
    alpha: float = 0.5
) -> np.ndarray:
    out = values.copy().astype(float)
    last_unit = None
    prev = None

    for i, (u, _) in enumerate(mapping):
        if u != last_unit:
            last_unit = u
            prev = out[i]
        else:
            prev = alpha * out[i] + (1 - alpha) * prev
        out[i] = prev

    return out


def cumulative_average_per_unit(
    values: np.ndarray,
    mapping: List[Tuple[int, int]]
) -> np.ndarray:
    out = values.copy().astype(float)
    last_unit = None
    running_sum = 0.0
    count = 0

    for i, (u, _) in enumerate(mapping):
        if u != last_unit:
            last_unit = u
            running_sum = 0.0
            count = 0
        running_sum += out[i]
        count += 1
        out[i] = running_sum / count

    return out


# ============================================================
# 4. Automatic Threshold
# ============================================================
def auto_failure_threshold_from_early_test_dv(
    dv_values: np.ndarray,
    mapping: List[Tuple[int, int]],
    early_k: int = 10,
    quantile: float = 0.98,
    min_threshold: float = 0.2,
    max_threshold: float = 0.95
) -> float:
    unit_to_indices = defaultdict(list)
    for i, (u, _) in enumerate(mapping):
        unit_to_indices[u].append(i)

    early_dv = []
    for _, idxs in unit_to_indices.items():
        idxs = np.array(idxs)
        k = min(early_k, len(idxs))
        early_dv.extend(dv_values[idxs[:k]])

    early_dv = np.array(early_dv, dtype=float)
    if len(early_dv) == 0:
        return 0.75

    threshold = float(np.quantile(early_dv, quantile))
    threshold = float(np.clip(threshold, min_threshold, max_threshold))
    return threshold


def auto_failure_threshold_mad(
    dv_values: np.ndarray,
    mapping: List[Tuple[int, int]],
    early_k: int = 10,
    k_mad: float = 3.0,
    min_threshold: float = 0.2,
    max_threshold: float = 0.95
) -> float:
    unit_to_indices = defaultdict(list)
    for i, (u, _) in enumerate(mapping):
        unit_to_indices[u].append(i)

    early_dv = []
    for _, idxs in unit_to_indices.items():
        idxs = np.array(idxs)
        k = min(early_k, len(idxs))
        early_dv.extend(dv_values[idxs[:k]])

    early_dv = np.array(early_dv, dtype=float)
    if len(early_dv) == 0:
        return 0.75

    med = np.median(early_dv)
    mad = np.median(np.abs(early_dv - med))
    threshold = med + k_mad * 1.4826 * mad
    threshold = float(np.clip(threshold, min_threshold, max_threshold))
    return threshold


# ============================================================
# 5. RUL Estimation
# ============================================================
def estimate_rul_from_dv(
    dv_series: np.ndarray,
    cycles: np.ndarray,
    fail_threshold: float,
    lookback: int = 10,
    min_slope: float = 1e-3,
    max_rul_cap: Optional[float] = 200.0
) -> float:
    """
    Improved RUL estimation:
    - use recent linear trend
    - if slope too small, return inf
    - if already over threshold, return 0
    - cap too-large RUL
    """
    if len(dv_series) < 3:
        return np.inf

    if dv_series[-1] >= fail_threshold:
        return 0.0

    k = min(lookback, len(dv_series))
    x = cycles[-k:]
    y = dv_series[-k:]

    A = np.vstack([x, np.ones_like(x)]).T
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]

    if a <= min_slope:
        return np.inf

    x_fail = (fail_threshold - b) / a
    rul = x_fail - cycles[-1]

    if rul < 0:
        return 0.0

    if max_rul_cap is not None:
        rul = min(rul, max_rul_cap)

    return float(rul)


# ============================================================
# 6. Main Pipeline
# ============================================================
def run_pipeline(
    train_file: str,
    test_file: str,
    baseline_mode: str = "first_k",
    baseline_k: int = 20,
    baseline_ratio: float = 0.2,
    smooth_window: int = 3,
    feature_var_threshold: float = 1e-8,
    use_pca: bool = True,
    pca_dim: int = 6,
    n_components: int = 3,
    covariance_type: str = "full",
    state_window_size: int = 5,
    include_std_feature: bool = True,
    include_slope_feature: bool = True,
    dv_smooth_window: int = 5,
    exp_alpha: float = 0.5,
    fail_threshold: Optional[float] = None,
    auto_threshold: bool = True,
    threshold_method: str = "quantile",
    early_k: int = 10,
    threshold_quantile: float = 0.98,
    threshold_k_mad: float = 3.0,
    rul_lookback: int = 10,
    rul_min_slope: float = 1e-3,
    max_rul_cap: Optional[float] = 200.0,
    plot: bool = True
) -> Dict:
    sensors = [f"s{i}" for i in range(1, 27)]

    df_train = load_cmapss_file(train_file)
    df_test = load_cmapss_file(test_file)

    print("\nLoaded data:")
    print("Train shape:", df_train.shape)
    print("Test shape :", df_test.shape)

    df_train = fill_missing_values(df_train, sensors)
    df_test = fill_missing_values(df_test, sensors)

    df_train, df_test, selected_sensors = remove_low_variance_features(
        df_train, df_test, sensors, threshold=feature_var_threshold
    )

    df_train = smooth_per_unit(df_train, selected_sensors, window=smooth_window)
    df_test = smooth_per_unit(df_test, selected_sensors, window=smooth_window)

    df_baseline = build_baseline_dataframe(
        df_train,
        baseline_mode=baseline_mode,
        baseline_k=baseline_k,
        baseline_ratio=baseline_ratio
    )

    X_train_raw, _ = compute_windowed_features(
        df_train,
        selected_sensors,
        window_size=state_window_size,
        include_std=include_std_feature,
        include_slope=include_slope_feature
    )

    X_test_raw, mapping = compute_windowed_features(
        df_test,
        selected_sensors,
        window_size=state_window_size,
        include_std=include_std_feature,
        include_slope=include_slope_feature
    )

    X_baseline_raw, _ = compute_windowed_features(
        df_baseline,
        selected_sensors,
        window_size=state_window_size,
        include_std=include_std_feature,
        include_slope=include_slope_feature
    )

    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    X_train_scaled = scaler.transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    X_baseline_scaled = scaler.transform(X_baseline_raw)

    pca = None
    if use_pca:
        pca_dim = min(pca_dim, X_train_scaled.shape[1])
        pca = PCA(n_components=pca_dim, random_state=0)
        pca.fit(X_train_scaled)
        X_train_proc = pca.transform(X_train_scaled)
        X_test_proc = pca.transform(X_test_scaled)
        X_baseline_proc = pca.transform(X_baseline_scaled)
    else:
        X_train_proc = X_train_scaled
        X_test_proc = X_test_scaled
        X_baseline_proc = X_baseline_scaled

    gmm_healthy = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=42,
        reg_covar=1e-6,
        init_params="random"
    )
    gmm_healthy.fit(X_baseline_proc)

    baseline_loglik = gmm_healthy.score_samples(X_baseline_proc)
    test_loglik = gmm_healthy.score_samples(X_test_proc)

    baseline_anomaly = -baseline_loglik
    test_anomaly = -test_loglik

    # Raw DV
    dv_raw = empirical_cdf_score(test_anomaly, baseline_anomaly)

    unit_to_indices = defaultdict(list)
    for i, (u, _) in enumerate(mapping):
        unit_to_indices[u].append(i)

    # Moving average
    dv_smooth = dv_raw.copy().astype(float)
    for _, idxs in unit_to_indices.items():
        idxs = np.array(idxs)
        dv_smooth[idxs] = moving_average(dv_raw[idxs], w=dv_smooth_window)

    # Exponential smoothing
    dv_smooth = exponential_smoothing_per_unit(dv_smooth, mapping, alpha=exp_alpha)

    # Cumulative average
    dv_final = cumulative_average_per_unit(dv_smooth, mapping)

    # Automatic threshold
    if auto_threshold or fail_threshold is None:
        if threshold_method == "quantile":
            fail_threshold = auto_failure_threshold_from_early_test_dv(
                dv_values=dv_final,
                mapping=mapping,
                early_k=early_k,
                quantile=threshold_quantile,
                min_threshold=0.2,
                max_threshold=0.95
            )
        elif threshold_method == "mad":
            fail_threshold = auto_failure_threshold_mad(
                dv_values=dv_final,
                mapping=mapping,
                early_k=early_k,
                k_mad=threshold_k_mad,
                min_threshold=0.2,
                max_threshold=0.95
            )
        else:
            raise ValueError("threshold_method must be 'quantile' or 'mad'.")

    print(f"\nAuto-selected failure threshold = {fail_threshold:.4f}")

    # RUL estimation
    cycles_all = np.array([c for _, c in mapping])
    rul_estimates = {}

    for u, idxs in unit_to_indices.items():
        idxs = np.array(idxs)
        dv_u = dv_final[idxs]
        cyc_u = cycles_all[idxs]

        rul_estimates[u] = estimate_rul_from_dv(
            dv_series=dv_u,
            cycles=cyc_u,
            fail_threshold=fail_threshold,
            lookback=rul_lookback,
            min_slope=rul_min_slope,
            max_rul_cap=max_rul_cap
        )

    # Plot
    if plot:
        units = sorted(unit_to_indices.keys())[:6]
        plt.figure(figsize=(12, 3 * len(units)))

        for k, u in enumerate(units, start=1):
            idxs = np.array(unit_to_indices[u])
            plt.subplot(len(units), 1, k)
            plt.plot(cycles_all[idxs], dv_final[idxs], label=f"Unit {u} DV")
            plt.axhline(fail_threshold, linestyle="--", label="Failure threshold")
            plt.xlabel("Cycle")
            plt.ylabel("DV")
            plt.ylim(0, 1.05)
            plt.legend()

        plt.tight_layout()
        plt.show()

    return {
        "selected_sensors": selected_sensors,
        "scaler": scaler,
        "pca": pca,
        "gmm_healthy": gmm_healthy,
        "mapping": mapping,
        "dv_raw": dv_raw,
        "dv_smooth": dv_smooth,
        "dv_values": dv_final,
        "baseline_anomaly": baseline_anomaly,
        "test_anomaly": test_anomaly,
        "fail_threshold": fail_threshold,
        "rul_estimates": rul_estimates
    }


# ============================================================
# 7. CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", type=str, default="train_FD001.txt")
    parser.add_argument("--test", type=str, default="test_FD001.txt")

    parser.add_argument("--baseline_mode", type=str, default="first_k", choices=["first_k", "first_ratio"])
    parser.add_argument("--baseline_k", type=int, default=20)
    parser.add_argument("--baseline_ratio", type=float, default=0.2)

    parser.add_argument("--smooth_window", type=int, default=3)
    parser.add_argument("--feature_var_threshold", type=float, default=1e-8)

    parser.add_argument("--use_pca", type=int, default=1)
    parser.add_argument("--pca_dim", type=int, default=6)

    parser.add_argument("--n_components", type=int, default=3)
    parser.add_argument("--covariance_type", type=str, default="full")

    parser.add_argument("--state_window_size", type=int, default=5)
    parser.add_argument("--include_std_feature", type=int, default=1)
    parser.add_argument("--include_slope_feature", type=int, default=1)

    parser.add_argument("--dv_smooth_window", type=int, default=5)
    parser.add_argument("--exp_alpha", type=float, default=0.5)

    parser.add_argument("--fail_threshold", type=float, default=-1.0)
    parser.add_argument("--auto_threshold", type=int, default=1)
    parser.add_argument("--threshold_method", type=str, default="quantile", choices=["quantile", "mad"])
    parser.add_argument("--early_k", type=int, default=10)
    parser.add_argument("--threshold_quantile", type=float, default=0.98)
    parser.add_argument("--threshold_k_mad", type=float, default=3.0)

    parser.add_argument("--rul_lookback", type=int, default=10)
    parser.add_argument("--rul_min_slope", type=float, default=1e-3)
    parser.add_argument("--max_rul_cap", type=float, default=200.0)

    parser.add_argument("--plot", type=int, default=1)

    args = parser.parse_args()

    fail_threshold = None if args.fail_threshold < 0 else args.fail_threshold

    results = run_pipeline(
        train_file=args.train,
        test_file=args.test,
        baseline_mode=args.baseline_mode,
        baseline_k=args.baseline_k,
        baseline_ratio=args.baseline_ratio,
        smooth_window=args.smooth_window,
        feature_var_threshold=args.feature_var_threshold,
        use_pca=bool(args.use_pca),
        pca_dim=args.pca_dim,
        n_components=args.n_components,
        covariance_type=args.covariance_type,
        state_window_size=args.state_window_size,
        include_std_feature=bool(args.include_std_feature),
        include_slope_feature=bool(args.include_slope_feature),
        dv_smooth_window=args.dv_smooth_window,
        exp_alpha=args.exp_alpha,
        fail_threshold=fail_threshold,
        auto_threshold=bool(args.auto_threshold),
        threshold_method=args.threshold_method,
        early_k=args.early_k,
        threshold_quantile=args.threshold_quantile,
        threshold_k_mad=args.threshold_k_mad,
        rul_lookback=args.rul_lookback,
        rul_min_slope=args.rul_min_slope,
        max_rul_cap=args.max_rul_cap,
        plot=bool(args.plot)
    )

    print("\nFailure threshold:", f"{results['fail_threshold']:.4f}")
    print("\nExample RUL estimates:")
    for u, r in list(results["rul_estimates"].items())[:10]:
        if np.isinf(r):
            print(f"Unit {u}: estimated RUL = inf")
        else:
            print(f"Unit {u}: estimated RUL = {r:.2f}")


if __name__ == "__main__":
    main()
