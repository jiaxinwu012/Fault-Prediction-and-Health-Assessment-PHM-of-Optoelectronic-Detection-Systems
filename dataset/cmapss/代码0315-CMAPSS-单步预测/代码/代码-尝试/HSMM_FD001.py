import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm, entropy
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class HSMM:
    def __init__(self, n_states, n_features, D_max=150):
        self.N = n_states
        self.M = n_features
        self.D_max = D_max

        # 初始状态分布：始终从状态 0（绝对健康）开始
        self.pi = np.zeros(self.N)
        self.pi[0] = 1.0 
        
        # 强制执行“从左到右”的拓扑结构以模拟不可逆的物理退化
        self.A = np.zeros((self.N, self.N))
        for i in range(self.N - 1):
            # 为简化基准模型，这里使用确定性的向前转移 (状态 i 只能转移到 i+1)
            self.A[i, i+1] = 1.0 
        self.A[-1, -1] = 1.0 # 吸收终态（彻底故障状态）

        # 随机初始化观测分布参数
        self.mu = np.random.randn(self.N, self.M)
        self.Sigma = np.array([np.eye(self.M) for _ in range(self.N)])

        # 停留时间参数：[健康, 退化1, 退化2, 故障]
        # 假设发动机拥有一个漫长的初始健康状态
        self.d_mu = np.linspace(150, 30, self.N) 
        self.d_sigma = np.ones(self.N) * 20

    def log_emission(self, x):
        T = x.shape[0]
        logB = np.zeros((T, self.N))
        for i in range(self.N):
            # 在对角线上添加微小的正则化项，彻底杜绝协方差矩阵奇异报错
            cov_reg = self.Sigma[i] + np.eye(self.M) * 1e-4
            try:
                logB[:, i] = multivariate_normal.logpdf(x, mean=self.mu[i], cov=cov_reg)
            except np.linalg.LinAlgError:
                # 极端情况下的后备处理
                logB[:, i] = -np.inf
        return logB

    def duration_logpdf(self, d, i):
        return np.log(norm.pdf(d, self.d_mu[i], self.d_sigma[i]) + 1e-12)

    def forward(self, x):
        T = x.shape[0]
        logB = self.log_emission(x)
        alpha = np.full((T + 1, self.N), -np.inf)
        alpha[0] = np.log(self.pi + 1e-12)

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

    def fit(self, sequences, n_iter=5):
        for it in range(n_iter):
            print(f"EM 迭代 {it+1}/{n_iter}")
            gamma_sum = np.zeros(self.N)
            mu_num = np.zeros_like(self.mu)
            Sigma_num = np.zeros_like(self.Sigma)
            dur_samples = {i: [] for i in range(self.N)}

            for idx, x in enumerate(sequences):
                if idx % 20 == 0:
                    print(f"  正在处理发动机 {idx}/{len(sequences)}", flush=True)
                T = x.shape[0]
                alpha = self.forward(x)
                beta = self.backward(x)
                loglik = np.logaddexp.reduce(alpha[T])

                for t in range(T):
                    for i in range(self.N):
                        g = np.exp(alpha[t, i] + beta[t, i] - loglik)
                        if not np.isnan(g) and not np.isinf(g):
                            mu_num[i] += g * x[t]
                            # 高效的外积更新计算协方差
                            diff = x[t] - self.mu[i]
                            Sigma_num[i] += g * np.outer(diff, diff) 
                            gamma_sum[i] += g

                # 使用 Viterbi 路径简化停留时间期望的估计
                viterbi_path = self.viterbi(x)
                if len(viterbi_path) > 0:
                    current_state = viterbi_path[0]
                    duration = 0
                    for s in viterbi_path:
                        if s == current_state:
                            duration += 1
                        else:
                            dur_samples[current_state].append(duration)
                            current_state = s
                            duration = 1
                    dur_samples[current_state].append(duration)

            # 更新参数
            for i in range(self.N):
                if gamma_sum[i] > 0:
                    self.mu[i] = mu_num[i] / gamma_sum[i]
                    self.Sigma[i] = Sigma_num[i] / gamma_sum[i] + np.eye(self.M) * 1e-4 # 加入数值扰动
                
                if len(dur_samples[i]) > 0:
                    self.d_mu[i] = np.mean(dur_samples[i])
                    self.d_sigma[i] = np.std(dur_samples[i]) + 1e-3

    def viterbi(self, x):
        T = x.shape[0]
        logB = self.log_emission(x)
        delta = np.full((T + 1, self.N), -np.inf)
        psi = {}

        delta[0] = np.log(self.pi + 1e-12)

        for t in range(1, T + 1):
            for i in range(self.N):
                for d in range(1, min(self.D_max, t) + 1):
                    score = delta[t - d] + np.log(self.A[:, i] + 1e-12)
                    j = np.argmax(score)
                    val = score[j] + logB[t - d:t, i].sum() + self.duration_logpdf(d, i)
                    
                    if val > delta[t, i]:
                        delta[t, i] = val
                        psi[(t, i)] = (t - d, j, i, d)

        states = []
        t = T
        if np.all(np.isinf(delta[T])):
            return np.zeros(T, dtype=int) # 序列极度异常时的安全后备机制
            
        i = np.argmax(delta[T])
        
        while t > 0:
            if (t, i) not in psi:
                break
            t_prev, _, state, d = psi[(t, i)]
            states = [state] * d + states
            t = t_prev
            i = state

        return np.array(states)
        
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

def calculate_health_index(hsmm, current_obs):
    """
    按照算法设计要求，基于对数似然差（相对熵思想）计算健康指数 (HI)
    """
    # 将状态 0 的观测分布定义为绝对健康标准
    mu_healthy = hsmm.mu[0]
    cov_healthy = hsmm.Sigma[0]
    
    try:
        # 计算当前观测点属于“健康状态”与“彻底故障状态”的对数似然
        ll_healthy = multivariate_normal.logpdf(current_obs, mean=mu_healthy, cov=cov_healthy)
        ll_faulty = multivariate_normal.logpdf(current_obs, mean=hsmm.mu[-1], cov=hsmm.Sigma[-1])
        
        # 相对熵的 Sigmoid 映射：越偏离健康状态接近故障状态，HI 越低，被映射到 [0, 1] 之间
        hi = 1 / (1 + np.exp(-(ll_healthy - ll_faulty) / 10)) 
        return hi
    except:
        return 0.5

def predict_rul_hsmm(hsmm, state_seq):
    if len(state_seq) == 0:
        return 0
    current_state = state_seq[-1]
    elapsed = np.sum(state_seq[::-1] == current_state)
    rul = max(hsmm.d_mu[current_state] - elapsed, 0)
    for s in range(current_state + 1, hsmm.N):
        rul += hsmm.d_mu[s]
    return rul

# =========================
#  数据加载与预处理
# =========================
def load_cmapss(train_path, test_path, rul_path):
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    train = pd.read_csv(train_path, sep=r"\s+", header=None, names=cols)
    test = pd.read_csv(test_path, sep=r"\s+", header=None, names=cols)
    rul = pd.read_csv(rul_path, sep=r"\s+", header=None)[0].values
    return train, test, rul

def main():
    DATA_DIR = os.path.join(BASE_DIR, "CMAPSS")
    train_path = os.path.join(DATA_DIR, "train_FD001.txt")
    test_path  = os.path.join(DATA_DIR, "test_FD001.txt")
    rul_path   = os.path.join(DATA_DIR, "RUL_FD001.txt")

    # 解决中文显示乱码问题
    plt.rcParams['font.sans-serif'] = ['SimHei'] 
    plt.rcParams['axes.unicode_minus'] = False 

    print("正在加载 CMAPSS 数据...")
    train_df, test_df, true_test_rul = load_cmapss(train_path, test_path, rul_path)

    # 1. 特征选择 (剔除常数项) & 滑动平均降噪
    active_sensors = [f"s{i}" for i in range(1, 22) if train_df[f"s{i}"].std() > 1e-4]
    
    train_df[active_sensors] = train_df.groupby('unit')[active_sensors].rolling(10, min_periods=1).mean().reset_index(0, drop=True)
    test_df[active_sensors] = test_df.groupby('unit')[active_sensors].rolling(10, min_periods=1).mean().reset_index(0, drop=True)

    # 2. PCA 降维 (对 HSMM 矩阵求逆的数值稳定性至关重要)
    print("应用 PCA 提取关键健康特征...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[active_sensors])
    X_test_scaled = scaler.transform(test_df[active_sensors])
    
    # 保留 95% 的信息方差
    pca = PCA(n_components=0.95) 
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    n_features = X_train_pca.shape[1]
    print(f"特征已降维至 {n_features} 个主成分。")

    # 重构分组时间序列
    train_df_pca = pd.DataFrame(X_train_pca)
    train_df_pca['unit'] = train_df['unit'].values
    
    X_train = [g.drop('unit', axis=1).values for _, g in train_df_pca.groupby("unit")]
    
    test_df_pca = pd.DataFrame(X_test_pca)
    test_df_pca['unit'] = test_df['unit'].values
    X_test = {u: g.drop('unit', axis=1).values for u, g in test_df_pca.groupby("unit")}

    # 3. 训练 HSMM
    n_states = 4
    hsmm = HSMM(n_states=n_states, n_features=n_features, D_max=150)
    print("正在训练 HSMM (已强制执行从左向右的退化拓扑)...")
    hsmm.fit(X_train, n_iter=3) # 为了演示测试速度，暂时设置迭代 3 次

    # 4. 预测与健康状态 (HI) 评估
    pred_rul = []
    health_indices = []
    
    example_unit = list(X_test.keys())[0]
    example_states = []
    example_hi = []

    for unit_id, x in X_test.items():
        states = hsmm.viterbi(x)
        rul_pred = predict_rul_hsmm(hsmm, states)
        pred_rul.append(rul_pred)
        
        # 计算该单元末端时刻的最终健康指数
        hi = calculate_health_index(hsmm, x[-1])
        health_indices.append(hi)
        
        # 记录特定示例发动机的数据用于画图
        if unit_id == example_unit:
            example_states = states
            for obs in x:
                example_hi.append(calculate_health_index(hsmm, obs))

    rmse = np.sqrt(np.mean((np.array(pred_rul) - true_test_rul) ** 2))
    print(f"\n测试集 RMSE (FD001): {rmse:.2f}")

    # 5. 综合健康评估可视化
    T = len(example_states)
    
    plt.figure(figsize=(12, 9))
    
    # 隐状态路径图
    plt.subplot(3, 1, 1)
    plt.plot(example_states, 'b-', linewidth=2)
    plt.title(f"HSMM 状态转移路径 (单元 {example_unit})")
    plt.ylabel("隐状态 (Hidden State)")
    plt.yticks(range(n_states), ['健康', '退化 1', '退化 2', '故障'])
    plt.grid(True, alpha=0.3)

    # 健康指数 (HI) 演化图
    plt.subplot(3, 1, 2)
    plt.plot(example_hi, 'g-', linewidth=2)
    plt.title("设备健康指数 (HI) 演化趋势")
    plt.ylabel("健康指数 (0-1)")
    plt.axhline(y=0.2, color='r', linestyle='--', label='预防性维护报警阈值')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # RUL 预测趋势图
    plt.subplot(3, 1, 3)
    pred_curve = [predict_rul_hsmm(hsmm, example_states[:t]) for t in range(10, T)]
    plt.plot(np.arange(10, T), pred_curve, "m--", label="预测 RUL 轨迹")
    plt.xlabel("运行周期 (Operational Cycle)")
    plt.ylabel("剩余寿命 (RUL)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()