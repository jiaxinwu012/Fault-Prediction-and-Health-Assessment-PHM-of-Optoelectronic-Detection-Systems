import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

# 1. 路径设置 (确保文件名指向 FD002)
path = r'D:\AAALabATE-code\数据驱动的故障预测\CMAPSS/'
train_file = path + 'train_FD002.txt'
test_file = path + 'test_FD002.txt'
rul_file = path + 'RUL_FD002.txt'

index_names = ['unit', 'cycle']
setting_names = ['op1', 'op2', 'op3']
sensor_names = [f's{i}' for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

# 2. 核心：工况识别与归一化函数
def op_cluster_normalization(df):
    # 使用 K-Means 识别 6 种工况 (FD002 的标准工况数)
    kmeans = KMeans(n_clusters=6, n_init=10, random_state=42)
    df['op_cluster'] = kmeans.fit_transform(df[setting_names]).argmin(axis=1)
    
    # 剔除常数传感器 (FD002 中更多传感器可能失效)
    # 动态剔除标准差极小的列
    temp_sensors = []
    for s in sensor_names:
        if df[s].std() > 1e-5:
            temp_sensors.append(s)
            
    # 对每个工况簇独立归一化
    scaler = MinMaxScaler()
    for cluster in range(6):
        mask = (df['op_cluster'] == cluster)
        if mask.any():
            df.loc[mask, temp_sensors] = scaler.fit_transform(df.loc[mask, temp_sensors])
            
    return df, temp_sensors

# 3. 数据加载与处理
def prepare_fd002(file_path, is_train=True):
    df = pd.read_csv(file_path, sep='\s+', header=None, names=col_names)
    
    # 计算 Piecewise RUL
    if is_train:
        max_cycle = df.groupby('unit')['cycle'].max()
        df = df.merge(max_cycle.to_frame(name='max_cycle'), left_on='unit', right_index=True)
        df['RUL'] = (df['max_cycle'] - df['cycle']).clip(upper=125)
    
    # 执行工况归一化
    df, active_sensors = op_cluster_normalization(df)
    
    # 滑动平均 (10窗口)
    rolled = df.groupby('unit')[active_sensors].rolling(window=10).mean().reset_index(0, drop=True)
    df[active_sensors] = rolled
    df = df.dropna()
    
    return df, active_sensors

train_df, features = prepare_fd002(train_file, is_train=True)
test_df, _ = prepare_fd002(test_file, is_train=False)
y_test_truth = pd.read_csv(rul_file, sep='\s+', header=None, names=['RUL'])

# 4. SVR 训练
X_train = train_df[features].values
y_train = train_df['RUL'].values

print("正在训练 FD002 复杂工况 SVR 模型...")
# 增加 C 惩罚项，应对更复杂的数据分布
model = SVR(kernel='rbf', C=200, epsilon=0.1, gamma='scale')
model.fit(X_train, y_train)

# 5. 预测评估
X_test = test_df.groupby('unit').last()[features].values
y_test = y_test_truth['RUL'].values
y_pred = np.maximum(model.predict(X_test), 0)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"FD002 预测 RMSE: {rmse:.2f}")

# 6. 可视化 (解决乱码方案)
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 
plt.figure(figsize=(12, 5))
plt.plot(y_test, 'r-o', label='实际 RUL', markersize=4)
plt.plot(y_pred, 'b-x', label='预测 RUL', markersize=4)
plt.title(f'FD002 多工况寿命预测 (SVR) - RMSE: {rmse:.2f}')
plt.legend()
plt.show()