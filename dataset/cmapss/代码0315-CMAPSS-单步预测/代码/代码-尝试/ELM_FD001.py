import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from scipy.linalg import inv

# ==========================================
# 1. 强化版 RELM 类 (带正则化项，防止数值炸裂)
# ==========================================
class RELMRegressor:
    def __init__(self, n_hidden_nodes=500, C=100, activation='sigmoid'):
        self.n_hidden_nodes = n_hidden_nodes
        self.C = C  # 正则化参数
        self.activation = activation
        self.w = None
        self.b = None
        self.beta = None

    def _activate(self, x):
        if self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-x))
        elif self.activation == 'tanh':
            return np.tanh(x)
        return x

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # 随机初始化权重和偏置 (使用 uniform 分布更稳健)
        np.random.seed(42) # 固定随机种子以便复现结果
        self.w = np.random.uniform(-1, 1, (n_features, self.n_hidden_nodes))
        self.b = np.random.uniform(-1, 1, (1, self.n_hidden_nodes))
        
        # 计算隐层输出 H
        H = self._activate(np.dot(X, self.w) + self.b)
        
        # 核心改进：引入正则化项 C，计算输出权重 Beta
        # 公式: Beta = (H.T * H + I/C)^-1 * H.T * Y
        I = np.eye(self.n_hidden_nodes)
        self.beta = inv(H.T @ H + I / self.C) @ H.T @ y.reshape(-1, 1)
        print(f"RELM 训练完成！隐层节点: {self.n_hidden_nodes}, 正则化系数: {self.C}")

    def predict(self, X):
        H = self._activate(np.dot(X, self.w) + self.b)
        return np.dot(H, self.beta).flatten()

# ==========================================
# 2. 数据预处理 (确保特征平滑和剔除常数列)
# ==========================================
PATH = r'D:\AAALabATE-code\数据驱动的故障预测\CMAPSS/'
DATA_SET = 'FD001'

def load_and_preprocess_relm(dataset_name, mode='train'):
    file_path = f"{PATH}{mode}_{dataset_name}.txt"
    col_names = ['unit', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
    df = pd.read_csv(file_path, sep='\s+', header=None, names=col_names)
    
    # A. 标签处理 (Piecewise RUL: 125)
    if mode == 'train':
        max_cycle = df.groupby('unit')['cycle'].max()
        df = df.merge(max_cycle.to_frame(name='max_cycle'), left_on='unit', right_index=True)
        df['RUL'] = (df['max_cycle'] - df['cycle']).clip(upper=125)
        df.drop('max_cycle', axis=1, inplace=True)
    
    # B. 筛选有效特征 (剔除 FD001 中的常数传感器)
    # 常数传感器会导致 H 矩阵奇异，必须剔除
    drop_sensors = ['s1', 's5', 's10', 's16', 's18', 's19']
    active_sensors = [s for s in col_names if s.startswith('s') and s not in drop_sensors]
    
    # C. 滑动平均 (Window=10) - 核心去噪步骤
    df[active_sensors] = df.groupby('unit')[active_sensors].rolling(window=10).mean().reset_index(0, drop=True)
    df.dropna(inplace=True)
    
    # D. 归一化 (MinMaxScaler)
    scaler = MinMaxScaler()
    df[active_sensors] = scaler.fit_transform(df[active_sensors])
    
    return df, active_sensors

# ==========================================
# 3. 运行与评估
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
train_df, features = load_and_preprocess_relm(DATA_SET, 'train')
test_df, _ = load_and_preprocess_relm(DATA_SET, 'test')
y_true = pd.read_csv(f"{PATH}RUL_{DATA_SET}.txt", sep='\s+', header=None)[0].values

# 准备矩阵
X_train, y_train = train_df[features].values, train_df['RUL'].values
X_test = test_df.groupby('unit').last()[features].values

# 训练 RELM
# 建议隐层节点 500-1000，C 设为 100 左右
model = RELMRegressor(n_hidden_nodes=800, C=1000, activation='sigmoid')
model.fit(X_train, y_train)

# 预测
y_pred = np.maximum(model.predict(X_test), 0)

# 评估
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

print(f"\n[{DATA_SET} RELM 评估结果]")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

# 可视化对比
plt.figure(figsize=(15, 5))
plt.plot(y_true, 'r-o', label='实际 RUL', markersize=4)
plt.plot(y_pred, 'b-x', label='RELM 预测', markersize=4)
plt.title(f'基于正则化 ELM 的寿命预测 - {DATA_SET} (RMSE: {rmse:.2f})')
plt.xlabel('发动机单元 ID')
plt.ylabel('剩余寿命 (RUL)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()