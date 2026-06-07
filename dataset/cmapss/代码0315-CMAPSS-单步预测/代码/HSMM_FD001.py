import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# =========================
#  HSMM: Left-to-right, Gaussian emissions, Geometric durations
# =========================
class HSMM:
    def __init__(self, n_states, n_features, D_max=150, random_state=42):
        self.N = n_states
        self.M = n_features
        self.D_max = D_max
        self.rng = np.random.default_rng(random_state)

        # 初始状态：强制从 0 开始
        self.pi = np.zeros(self.N)
        self.pi[0] = 1.0

        # 左到右拓扑：只允许 i -> i 或 i -> i+1
        # 对于显式 duration HSMM，这里的 A 代表“段结束后切换到下一个状态”的概率
        # 实际 segment 转移时，不需要自转移；停留由 duration 分布描述
        # 所以这里只保留 i -> i+1，最后一个状态吸收
        self.A = np.zeros((self.N, self.N))
        for i in range(self.N - 1):
            self.A[i, i + 1] = 1.0
        self.A[-1, -1] = 1.0  # 最后一个状态吸收

        # 高斯发射参数
        self.mu = self.rng.normal(0, 1, size=(self.N, self.M))
        self.Sigma = np.array([np.eye(self.M) for _ in range(self.N)])

        # 几何分布参数：P(D=d)= (1-p)^(d-1)*p
        # p 越小，平均停留越久；E[D] = 1/p
        self.d_p = np.linspace(0.02, 0.10, self.N)

        # 方便做 RUL
        self.d_mu = 1.0 / self.d_p
        self.min_covar = 1e-4

    # ---------- Emission ----------
    def log_emission_single(self, x, state):
        cov = self.Sigma[state] + np.eye(self.M) * self.min_covar
        return multivariate_normal.logpdf(x, mean=self.mu[state], cov=cov)

    def log_emission_matrix(self, x):
        T = x.shape[0]
        logB = np.zeros((T, self.N))
        for j in range(self.N):
            cov = self.Sigma[j] + np.eye(self.M) * self.min_covar
            logB[:, j] = multivariate_normal.logpdf(x, mean=self.mu[j], cov=cov)
        return logB

    def segment_loglik(self, prefix, state, start, end):
        """
        计算区间 [start, end]（闭区间）在 state 下的发射对数概率和
        利用前缀和 O(1) 获取
        """
        if start == 0:
            return prefix[end, state]
        return prefix[end, state] - prefix[start - 1, state]

    # ---------- Duration ----------
    def duration_logpdf(self, d, state):
        p = np.clip(self.d_p[state], 1e-8, 1 - 1e-8)
        return (d - 1) * np.log(1 - p) + np.log(p)

    # ---------- Utilities ----------
    @staticmethod
    def logsumexp(arr):
        arr = np.asarray(arr)
        m = np.max(arr)
        if np.isneginf(m):
            return -np.inf
        return m + np.log(np.sum(np.exp(arr - m)))

    def build_prefix_logB(self, x):
        logB = self.log_emission_matrix(x)
        prefix = np.cumsum(logB, axis=0)
        return logB, prefix

    # ---------- Forward ----------
    def forward(self, x):
        """
        alpha[t, j]: 前 t 个观测 (x[0]...x[t-1]) 由若干完整段解释，
                     且最后一个段结束于 t，最后状态为 j 的对数概率
        t 从 1..T
        """
        T = x.shape[0]
        _, prefix = self.build_prefix_logB(x)

        alpha = np.full((T + 1, self.N), -np.inf)

        for t in range(1, T + 1):
            for j in range(self.N):
                candidates = []

                max_d = min(self.D_max, t)
                for d in range(1, max_d + 1):
                    start = t - d
                    end = t - 1

                    seg_obs = self.segment_loglik(prefix, j, start, end)
                    seg_dur = self.duration_logpdf(d, j)

                    # 初始段
                    if start == 0:
                        if self.pi[j] > 0:
                            candidates.append(np.log(self.pi[j]) + seg_dur + seg_obs)
                    else:
                        # 从前一状态转移来
                        for i in range(self.N):
                            if self.A[i, j] > 0 and alpha[start, i] > -np.inf:
                                candidates.append(
                                    alpha[start, i] + np.log(self.A[i, j]) + seg_dur + seg_obs
                                )

                alpha[t, j] = self.logsumexp(candidates) if candidates else -np.inf

        return alpha

    # ---------- Backward ----------
    def backward(self, x):
        """
        beta[t, j]: 已经结束于时刻 t，当前要从状态 j 之后继续解释 x[t:]
                    这里用 segment-based 定义，与 forward 一致
        """
        T = x.shape[0]
        _, prefix = self.build_prefix_logB(x)

        beta = np.full((T + 1, self.N), -np.inf)

        # 到达序列末尾，不再需要后续段
        beta[T, :] = 0.0

        for t in range(T - 1, -1, -1):
            for i in range(self.N):
                candidates = []

                for j in range(self.N):
                    if self.A[i, j] <= 0:
                        continue

                    max_d = min(self.D_max, T - t)
                    for d in range(1, max_d + 1):
                        start = t
                        end = t + d - 1
                        seg_obs = self.segment_loglik(prefix, j, start, end)
                        seg_dur = self.duration_logpdf(d, j)
                        val = np.log(self.A[i, j]) + seg_dur + seg_obs + beta[t + d, j]
                        candidates.append(val)

                beta[t, i] = self.logsumexp(candidates) if candidates else -np.inf

        return beta

    def log_likelihood(self, x):
        alpha = self.forward(x)
        return self.logsumexp(alpha[-1])

    # ---------- Viterbi ----------
    def viterbi(self, x):
        """
        返回每个时刻的状态路径（长度 T）
        标准 segment-based Viterbi
        """
        T = x.shape[0]
        _, prefix = self.build_prefix_logB(x)

        delta = np.full((T + 1, self.N), -np.inf)
        psi = [[None for _ in range(self.N)] for _ in range(T + 1)]

        for t in range(1, T + 1):
            for j in range(self.N):
                best_val = -np.inf
                best_ptr = None

                max_d = min(self.D_max, t)
                for d in range(1, max_d + 1):
                    start = t - d
                    end = t - 1
                    seg_obs = self.segment_loglik(prefix, j, start, end)
                    seg_dur = self.duration_logpdf(d, j)

                    if start == 0:
                        if self.pi[j] > 0:
                            val = np.log(self.pi[j]) + seg_dur + seg_obs
                            if val > best_val:
                                best_val = val
                                best_ptr = ("start", d, None)
                    else:
                        for i in range(self.N):
                            if self.A[i, j] > 0 and delta[start, i] > -np.inf:
                                val = delta[start, i] + np.log(self.A[i, j]) + seg_dur + seg_obs
                                if val > best_val:
                                    best_val = val
                                    best_ptr = ("trans", d, i)

                delta[t, j] = best_val
                psi[t][j] = best_ptr

        # 终点选最优
        last_state = int(np.argmax(delta[T]))
        if np.isneginf(delta[T, last_state]):
            # 后备：全 0
            return np.zeros(T, dtype=int)

        # 回溯段
        segments = []
        t = T
        j = last_state
        while t > 0:
            ptr = psi[t][j]
            if ptr is None:
                break

            mode, d, prev_state = ptr
            start = t - d
            end = t - 1
            segments.append((start, end, j))

            if mode == "start":
                break

            t = start
            j = prev_state

        segments = segments[::-1]

        # 展开为逐时刻状态
        states = np.zeros(T, dtype=int)
        for start, end, s in segments:
            states[start:end + 1] = s

        return states

    # ---------- Training ----------
    def initialize_from_data(self, sequences):
        """
        用简单分段初始化：把每条序列按时间均分到 N 个状态
        """
        state_buckets = {j: [] for j in range(self.N)}
        dur_buckets = {j: [] for j in range(self.N)}

        for x in sequences:
            T = len(x)
            cuts = np.linspace(0, T, self.N + 1, dtype=int)
            for j in range(self.N):
                s, e = cuts[j], cuts[j + 1]
                if e > s:
                    state_buckets[j].append(x[s:e])
                    dur_buckets[j].append(e - s)

        for j in range(self.N):
            if len(state_buckets[j]) == 0:
                continue

            data_j = np.vstack(state_buckets[j])
            self.mu[j] = data_j.mean(axis=0)

            if data_j.shape[0] > 1:
                cov = np.cov(data_j.T)
                if cov.ndim == 0:
                    cov = np.array([[cov]])
                self.Sigma[j] = cov + np.eye(self.M) * self.min_covar
            else:
                self.Sigma[j] = np.eye(self.M)

            if len(dur_buckets[j]) > 0:
                mean_d = max(np.mean(dur_buckets[j]), 1.0)
                self.d_mu[j] = mean_d
                self.d_p[j] = min(max(1.0 / mean_d, 1e-4), 0.999)

    def fit(self, sequences, n_iter=10, verbose=True):
        """
        采用 Viterbi training / hard-EM:
        1) 用当前参数跑最优分段路径
        2) 按路径重估 Gaussian 和 duration 参数
        """
        self.initialize_from_data(sequences)

        for it in range(n_iter):
            if verbose:
                print(f"HSMM training iteration {it + 1}/{n_iter}")

            state_obs = {j: [] for j in range(self.N)}
            state_durs = {j: [] for j in range(self.N)}
            total_ll = 0.0

            for idx, x in enumerate(sequences):
                if verbose and idx % 20 == 0:
                    print(f"  processing engine {idx}/{len(sequences)}", flush=True)

                ll = self.log_likelihood(x)
                total_ll += ll

                path = self.viterbi(x)

                # 从逐时刻路径中提取段
                start = 0
                cur = path[0]
                for t in range(1, len(path)):
                    if path[t] != cur:
                        seg = x[start:t]
                        state_obs[cur].append(seg)
                        state_durs[cur].append(t - start)
                        start = t
                        cur = path[t]

                seg = x[start:len(path)]
                state_obs[cur].append(seg)
                state_durs[cur].append(len(path) - start)

            # M-step
            for j in range(self.N):
                if len(state_obs[j]) > 0:
                    data_j = np.vstack(state_obs[j])
                    self.mu[j] = np.mean(data_j, axis=0)

                    if data_j.shape[0] > 1:
                        diff = data_j - self.mu[j]
                        cov = (diff.T @ diff) / data_j.shape[0]
                        self.Sigma[j] = cov + np.eye(self.M) * self.min_covar
                    else:
                        self.Sigma[j] = np.eye(self.M)

                if len(state_durs[j]) > 0:
                    mean_d = max(np.mean(state_durs[j]), 1.0)
                    self.d_mu[j] = mean_d
                    self.d_p[j] = min(max(1.0 / mean_d, 1e-4), 0.999)

            if verbose:
                avg_ll = total_ll / len(sequences)
                print(f"  avg log-likelihood: {avg_ll:.4f}")
                print(f"  mean durations: {np.round(self.d_mu, 2)}")
                print(f"  duration p: {np.round(self.d_p, 4)}")

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# =========================
#  Health Index / RUL
# =========================
def calculate_health_index(hsmm, current_obs):
    """
    HI 越接近 1 越健康，越接近 0 越故障
    """
    cov_healthy = hsmm.Sigma[0] + np.eye(hsmm.M) * hsmm.min_covar
    cov_faulty = hsmm.Sigma[-1] + np.eye(hsmm.M) * hsmm.min_covar

    ll_healthy = multivariate_normal.logpdf(
        current_obs, mean=hsmm.mu[0], cov=cov_healthy
    )
    ll_faulty = multivariate_normal.logpdf(
        current_obs, mean=hsmm.mu[-1], cov=cov_faulty
    )

    ll_diff = np.clip(ll_healthy - ll_faulty, -50, 50)
    hi = 1.0 / (1.0 + np.exp(-ll_diff / 5.0))
    return float(np.clip(hi, 0.0, 1.0))


def tail_run_length(state_seq):
    """
    当前状态在序列尾部连续持续了多久
    """
    if len(state_seq) == 0:
        return 0

    current = state_seq[-1]
    cnt = 0
    for s in state_seq[::-1]:
        if s == current:
            cnt += 1
        else:
            break
    return cnt


def predict_rul_hsmm(hsmm, state_seq):
    """
    用状态平均持续时间做粗略 RUL
    当前状态剩余期望持续时间 + 后续状态期望持续时间
    """
    if len(state_seq) == 0:
        return 0.0

    current_state = int(state_seq[-1])
    elapsed = tail_run_length(state_seq)

    remaining = max(hsmm.d_mu[current_state] - elapsed, 0.0)
    future = np.sum(hsmm.d_mu[current_state + 1:]) if current_state + 1 < hsmm.N else 0.0
    return float(remaining + future)


# =========================
#  Data loading
# =========================
def load_cmapss(train_path, test_path, rul_path):
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    train = pd.read_csv(train_path, sep=r"\s+", header=None, names=cols)
    test = pd.read_csv(test_path, sep=r"\s+", header=None, names=cols)
    rul = pd.read_csv(rul_path, sep=r"\s+", header=None)[0].values
    return train, test, rul


def preprocess_cmapss(train_df, test_df):
    # 选择有效传感器
    active_sensors = [f"s{i}" for i in range(1, 22) if train_df[f"s{i}"].std() > 1e-4]

    # 滑动平均降噪
    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df[active_sensors] = (
        train_df.groupby("unit")[active_sensors]
        .rolling(10, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    test_df[active_sensors] = (
        test_df.groupby("unit")[active_sensors]
        .rolling(10, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 标准化 + PCA
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[active_sensors])
    X_test_scaled = scaler.transform(test_df[active_sensors])

    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    train_df_pca = pd.DataFrame(X_train_pca)
    train_df_pca["unit"] = train_df["unit"].values

    test_df_pca = pd.DataFrame(X_test_pca)
    test_df_pca["unit"] = test_df["unit"].values

    X_train = [g.drop("unit", axis=1).values for _, g in train_df_pca.groupby("unit")]
    X_test = {u: g.drop("unit", axis=1).values for u, g in test_df_pca.groupby("unit")}

    return X_train, X_test, scaler, pca, active_sensors, X_train_pca.shape[1]


# =========================
#  Main
# =========================
def main():
    DATA_DIR = "/irip_16t_0/xietianyu_2024/workspace2/code"
    train_path = os.path.join(DATA_DIR, "train_FD001.txt")
    test_path = os.path.join(DATA_DIR, "test_FD001.txt")
    rul_path = os.path.join(DATA_DIR, "RUL_FD001.txt")

    # Plot settings
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    print("Loading CMAPSS data...")
    train_df, test_df, true_test_rul = load_cmapss(train_path, test_path, rul_path)

    print("Preprocessing...")
    X_train, X_test, scaler, pca, active_sensors, n_features = preprocess_cmapss(train_df, test_df)
    print(f"PCA feature dimension: {n_features}")

    # HSMM
    n_states = 4
    hsmm = HSMM(
        n_states=n_states,
        n_features=n_features,
        D_max=150,
        random_state=42
    )

    print("Training HSMM...")
    hsmm.fit(X_train, n_iter=8, verbose=True)

    model_path = os.path.join(BASE_DIR, "hsmm_model.pkl")
    hsmm.save(model_path)
    print(f"Model saved to: {model_path}")

    # Prediction
    pred_rul = []
    health_indices = []

    example_unit = list(X_test.keys())[0]
    example_states = None
    example_hi = None

    for unit_id, x in X_test.items():
        states = hsmm.viterbi(x)
        rul_pred = predict_rul_hsmm(hsmm, states)
        hi = calculate_health_index(hsmm, x[-1])

        pred_rul.append(rul_pred)
        health_indices.append(hi)

        if unit_id == example_unit:
            example_states = states
            example_hi = [calculate_health_index(hsmm, obs) for obs in x]

    pred_rul = np.array(pred_rul)
    rmse = np.sqrt(np.mean((pred_rul - true_test_rul) ** 2))
    print(f"\nTest RMSE (FD001): {rmse:.2f}")

    # Visualization
    T = len(example_states)

    plt.figure(figsize=(12, 9))

    # 1) State path
    plt.subplot(3, 1, 1)
    plt.plot(example_states, linewidth=2)
    plt.title(f"HSMM State Path (Unit {example_unit})")
    plt.ylabel("Hidden State")
    plt.yticks(range(n_states), ["Healthy", "Degrade-1", "Degrade-2", "Fault"])
    plt.grid(True, alpha=0.3)

    # 2) HI
    plt.subplot(3, 1, 2)
    plt.plot(example_hi, linewidth=2, label="HI")
    plt.axhline(y=0.2, linestyle="--", label="Maintenance Alarm Threshold")
    plt.title("Health Index Trend")
    plt.ylabel("HI")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 3) Online RUL curve
    plt.subplot(3, 1, 3)
    pred_curve = []
    ts = np.arange(10, T)
    for t in ts:
        pred_curve.append(predict_rul_hsmm(hsmm, example_states[:t]))

    plt.plot(ts, pred_curve, "--", label="Predicted RUL")
    plt.title("Predicted RUL Curve")
    plt.xlabel("Operational Cycle")
    plt.ylabel("RUL")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    fig_path = os.path.join(BASE_DIR, "hsmm_result.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()

    print(f"Figure saved to: {fig_path}")


if __name__ == "__main__":
    main()
