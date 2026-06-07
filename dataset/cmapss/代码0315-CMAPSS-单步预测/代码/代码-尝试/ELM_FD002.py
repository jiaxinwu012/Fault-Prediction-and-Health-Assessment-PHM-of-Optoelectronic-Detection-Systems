import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score
from scipy.linalg import inv

# ==========================================
# 1. 强化版 RELM 类 (带正则化)
# ==========================================
class RELMRegressor:
    def __init__(self, n_hidden_nodes=800, C=1000, activation='tanh'):
        self.n_hidden_nodes = n_hidden_nodes
        self.C = C  # 正则化参数，FD002 建议设大一点
        self.activation = activation
        self.w = None
        self.b = None
        self.beta = None

    def _activate(self, x):
        if self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-x))
        return np.tanh(x) # FD002 推荐使用 tanh，对多变特征响应更好

    def fit(self, X, y):
        n_samples, n_features = X.shape
        np.random.seed(42)
        # 权重范围 [-1, 1]
        self.w = np.random.uniform(-1, 1, (n_features, self.n_hidden_nodes))
        self.b = np.random.uniform(-1, 1, (1, self.n_hidden_nodes))
        
        H = self._activate(np.dot(X, self.w) + self.b)
        
        # 正则化核心公式
        I = np.eye(self.n_hidden_nodes)
        self.beta = inv(H.T @ H + I / self.C) @ H.T @ y.reshape(-1, 1)
        print(f"RELM 训练完成！工况对齐策略已启用。")

    def predict(self, X):
        H = self._activate(np.dot(X, self.w) + self.b)
        return np.dot(H, self.beta).flatten()

# ==========================================
# 2. FD002 专用预处理 (工况聚类 + 归一化)
# ==========================================
PATH = r'D:\AAALabATE-code\数据驱动的故障预测\CMAPSS/'
DATA_SET = 'FD002'

def preprocess_fd002(dataset_name, mode='train'):
    file_path = f"{PATH}{mode}_{dataset_name}.txt"
    col_names = ['unit', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
    df = pd.read_csv(file_path, sep='\s+', header=None, names=col_names)
    
    # A. 标签处理
    if mode == 'train':
        max_cycle = df.groupby('unit')['cycle'].max()
        df = df.merge(max_cycle.to_frame(name='max_cycle'), left_on='unit', right_index=True)
        df['RUL'] = (df['max_cycle'] - df['cycle']).clip(upper=125)
        df.drop('max_cycle', axis=1, inplace=True)
    
    # B. 筛选有效传感器 (剔除 FD002 中的常数列)
    active_sensors = [s for s in col_names if s.startswith('s') and df[s].std() > 1e-4]
    
    # C. 【核心】工况聚类归一化
    # 利用 3 个操作参数将数据聚为 6 类
    print(f"正在对 {mode} 集进行工况识别...")
    kmeans = KMeans(n_clusters=6, n_init=10, random_state=42)
    df['cluster'] = kmeans.fit_predict(df[['op1', 'op2', 'op3']])
    
    scaler = MinMaxScaler()
    for cluster_id in range(6):
        mask = (df['cluster'] == cluster_id)
        if mask.any():
            df.loc[mask, active_sensors] = scaler.fit_transform(df.loc[mask, active_sensors])
    
    # D. 滑动平均去噪 (Window=10)
    df[active_sensors] = df.groupby('unit')[active_sensors].rolling(window=10).mean().reset_index(0, drop=True)
    df.dropna(inplace=True)
    
    return df, active_sensors

# ==========================================
# 3. 运行与绘图
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 准备数据
train_df, features = preprocess_fd002(DATA_SET, 'train')
test_df, _ = preprocess_fd002(DATA_SET, 'test')
y_true = pd.read_csv(f"{PATH}RUL_{DATA_SET}.txt", sep='\s+', header=None)[0].values

# 准备输入
X_train, y_train = train_df[features].values, train_df['RUL'].values
X_test = test_df.groupby('unit').last()[features].values

# 实例化并训练 (FD002 节点数建议 1000 以上)
model = RELMRegressor(n_hidden_nodes=1200, C=1000, activation='tanh')
model.fit(X_train, y_train)

# 预测
y_pred = np.maximum(model.predict(X_test), 0)

# 评估
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

print(f"\n[{DATA_SET} RELM 强化版结果]")
print(f"RMSE: {rmse:.2f} | R2 Score: {r2:.4f}")

# 可视化
plt.figure(figsize=(15, 5))
plt.plot(y_true, 'r-o', label='实际寿命', markersize=3, alpha=0.6)
plt.plot(y_pred, 'b-x', label='RELM预测', markersize=3, alpha=0.8)
plt.title(f'FD002 多工况寿命预测 (工况对齐 RELM) - RMSE: {rmse:.2f}')
plt.xlabel('发动机单元 ID')
plt.ylabel('RUL')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()