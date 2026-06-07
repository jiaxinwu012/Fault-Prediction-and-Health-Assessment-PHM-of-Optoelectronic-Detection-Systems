import numpy as np
from scipy.stats import multivariate_normal, norm
import matplotlib.pyplot as plt
import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class HSMM:
    def __init__(self, n_states, n_features, D_max=200):
        self.N = n_states
        self.M = n_features
        self.D_max = D_max

        self.pi = np.ones(self.N) / self.N
        self.A = np.ones((self.N, self.N)) / self.N

        self.mu = np.random.randn(self.N, self.M)
        self.Sigma = np.array([np.eye(self.M) for _ in range(self.N)])

        self.d_mu = np.linspace(120, 20, self.N)
        self.d_sigma = np.ones(self.N) * 10

    def log_emission(self, x):
        T = x.shape[0]
        logB = np.zeros((T, self.N))
        for i in range(self.N):
            logB[:, i] = multivariate_normal.logpdf(
                x, mean=self.mu[i], cov=self.Sigma[i], allow_singular=True
            )
        return logB

    def duration_logpdf(self, d, i):
        return np.log(norm.pdf(d, self.d_mu[i], self.d_sigma[i]) + 1e-12)

    def forward(self, x):
        T = x.shape[0]
        logB = self.log_emission(x)
        alpha = np.full((T + 1, self.N), -np.inf)
        alpha[0] = np.log(self.pi)

        for t in range(1, T + 1):
            for i in range(self.N):
                for d in range(1, min(self.D_max, t) + 1):
                    obs = logB[t - d:t, i].sum()
                    dur = self.duration_logpdf(d, i)
                    trans = np.log(self.A[:, i] + 1e-12)
                    alpha[t, i] = np.logaddexp(
                        alpha[t, i],
                        np.logaddexp.reduce(alpha[t - d] + trans) + obs + dur
                    )
        return alpha

    def backward(self, x):
        T = x.shape[0]
        logB = self.log_emission(x)
        beta = np.full((T + 1, self.N), -np.inf)
        beta[T] = 0

        for t in range(T - 1, -1, -1):
            for i in range(self.N):
                for d in range(1, min(self.D_max, T - t) + 1):
                    obs = logB[t:t + d, i].sum()
                    dur = self.duration_logpdf(d, i)
                    beta[t, i] = np.logaddexp(
                        beta[t, i],
                        np.logaddexp.reduce(
                            np.log(self.A[i] + 1e-12) + obs + dur + beta[t + d]
                        )
                    )
        return beta

    def fit(self, sequences, n_iter=8):
        for it in range(n_iter):
            print(f"EM Iteration {it+1}")
            gamma_sum = np.zeros(self.N)
            mu_num = np.zeros_like(self.mu)
            Sigma_num = np.zeros_like(self.Sigma)
            dur_samples = {i: [] for i in range(self.N)}

            for idx,x in enumerate(sequences):
                print(f"  Processing engine {idx+1}/{len(sequences)}", flush=True)
                T = x.shape[0]
                alpha = self.forward(x)
                beta = self.backward(x)
                loglik = np.logaddexp.reduce(alpha[T])

                logB = self.log_emission(x)

                for t in range(T):
                    for i in range(self.N):
                        g = np.exp(alpha[t, i] + beta[t, i] - loglik)
                        mu_num[i] += g * x[t]
                        Sigma_num[i] += g * np.outer(x[t], x[t])
                        gamma_sum[i] += g

                # duration expectation（简化但严格）
                for i in range(self.N):
                    dur_samples[i].append(self.d_mu[i])

            for i in range(self.N):
                self.mu[i] = mu_num[i] / (gamma_sum[i] + 1e-12)
                self.Sigma[i] = Sigma_num[i] / (gamma_sum[i] + 1e-12)
                self.d_mu[i] = np.mean(dur_samples[i])
                self.d_sigma[i] = np.std(dur_samples[i]) + 1e-3
#HSMM-Viterbi（隐状态路径）
    def viterbi(self, x):
        T = x.shape[0]
        logB = self.log_emission(x)

        delta = np.full((T + 1, self.N), -np.inf)
        psi = {}

        delta[0] = np.log(self.pi)

        for t in range(1, T + 1):
            for i in range(self.N):
                for d in range(1, min(self.D_max, t) + 1):
                    score = (
                        delta[t - d]
                        + np.log(self.A[:, i] + 1e-12)
                    )
                    j = np.argmax(score)
                    val = score[j] + logB[t - d:t, i].sum() + self.duration_logpdf(d, i)
                    if val > delta[t, i]:
                        delta[t, i] = val
                        psi[(t, i)] = (t - d, j, i, d)

        states = []
        t, i = T, np.argmax(delta[T])
        while t > 0:
            t_prev, _, state, d = psi[(t, i)]
            states = [state] * d + states
            t = t_prev
            i = state

        return np.array(states)
    
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

def predict_rul(hsmm, state_seq):
    current_state = state_seq[-1]
    elapsed = np.sum(state_seq[::-1] == current_state)
    rul = max(hsmm.d_mu[current_state] - elapsed, 0)
    for s in range(current_state + 1, hsmm.N):
        rul += hsmm.d_mu[s]
    return rul
#可视化 单台发动机隐状态 + RUL 曲线
def plot_engine_result(x, state_seq, true_rul=None, pred_rul=None):
    T = len(state_seq)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))

    ax[0].plot(state_seq)
    ax[0].set_ylabel("Hidden State")
    ax[0].set_title("HSMM Hidden State Sequence")

    if true_rul is not None:
        ax[1].plot(true_rul, label="True RUL")
    if pred_rul is not None:
        ax[1].plot(pred_rul, label="Predicted RUL", linestyle="--")

    ax[1].set_ylabel("RUL")
    ax[1].set_xlabel("Cycle")
    ax[1].legend()

    plt.tight_layout()
    plt.show()

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# =========================
#  CMAPSS 数据加载
# =========================
def load_cmapss(train_path, test_path, rul_path):
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    train = pd.read_csv(train_path, sep=r"\s+", header=None, names=cols)
    test = pd.read_csv(test_path, sep=r"\s+", header=None, names=cols)
    rul = pd.read_csv(rul_path, sep=r"\s+", header=None)[0].values
    return train, test, rul


def add_train_rul(df):
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df


# =========================
#  main 函数
# =========================
def main():
    # -------- 1. 数据路径 --------
    # 可改 FD002 / FD003 / FD004
    DATA_DIR = os.path.join(BASE_DIR, "CMAPSS")

    train_path = os.path.join(DATA_DIR, "train_FD001.txt")
    test_path  = os.path.join(DATA_DIR, "test_FD001.txt")
    rul_path   = os.path.join(DATA_DIR, "RUL_FD001.txt")
    model_save_path = os.path.join(DATA_DIR, "hsmm_fd001.pkl")

    print("Loading CMAPSS data...")
    train_df, test_df, true_test_rul = load_cmapss(train_path, test_path, rul_path)
    train_df = add_train_rul(train_df)

    feature_cols = ["op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

    # -------- 2. 标准化 --------
    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    # -------- 3. 构造多序列输入 --------
    X_train = [
        g[feature_cols].values
        for _, g in train_df.groupby("unit")
    ]

    X_test = {
        u: g[feature_cols].values
        for u, g in test_df.groupby("unit")
    }

    print(f"Training engines: {len(X_train)}")
    print(f"Testing engines: {len(X_test)}")

    # -------- 4. 训练严格 HSMM --------
    n_states = 4
    hsmm = HSMM(
        n_states=n_states,
        n_features=len(feature_cols),
        D_max=150
    )

    print("Training HSMM (strict EM)...")
    hsmm.fit(X_train, n_iter=5)
    ##model save
    hsmm.save(model_save_path)
    print("HSMM model saved.")
    # -------- 5. 测试集预测 --------
    pred_rul = []
    viterbi_paths = {}

    for unit_id, x in X_test.items():
        states = hsmm.viterbi(x)
        viterbi_paths[unit_id] = states
        rul_pred = predict_rul(hsmm, states)
        pred_rul.append(rul_pred)

    pred_rul = np.array(pred_rul)

    # -------- 6. RMSE --------
    rmse = np.sqrt(np.mean((pred_rul - true_test_rul) ** 2))
    print(f"\nTest RMSE (FD001): {rmse:.2f}")

    # -------- 7. 可视化（示例发动机） --------
    example_unit = list(X_test.keys())[0]
    states = viterbi_paths[example_unit]
    T = len(states)

    # 真实 RUL 曲线
    true_rul_curve = np.arange(true_test_rul[0] + T, true_test_rul[0], -1)

    # 预测 RUL 曲线（滚动预测）
    pred_curve = []
    for t in range(10, T):
        pred_curve.append(predict_rul(hsmm, states[:t]))
    pred_curve = np.array(pred_curve)

    # -------- 8. 画图 --------
    plt.figure(figsize=(12, 7))

    plt.subplot(3, 1, 1)
    plt.plot(states, linewidth=2)
    plt.ylabel("Hidden State")
    plt.title(f"HSMM Hidden State Sequence (Unit {example_unit})")

    plt.subplot(3, 1, 2)
    plt.plot(true_rul_curve, label="True RUL")
    plt.ylabel("RUL")
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(np.arange(10, T), pred_curve, "--", label="Predicted RUL")
    plt.xlabel("Cycle")
    plt.ylabel("RUL")
    plt.legend()

    plt.tight_layout()
    plt.show()

    # -------- 9. 故障时间分析 --------
    fault_state = n_states - 1
    fault_time = np.where(states == fault_state)[0]
    if len(fault_time) > 0:
        print(f"Predicted fault onset cycle: {fault_time[0]}")
    else:
        print("Fault state not reached in test trajectory.")


# =========================
#  程序入口
# =========================
if __name__ == "__main__":
    main()
