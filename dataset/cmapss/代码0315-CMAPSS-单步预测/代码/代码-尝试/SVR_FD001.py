import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score

# 1. 路径与配置
path = r'D:\AAALabATE-code\数据驱动的故障预测\CMAPSS/'
train_file = path + 'train_FD001.txt'
test_file = path + 'test_FD001.txt'
rul_file = path + 'RUL_FD001.txt'

# 定义列名
index_names = ['unit_number', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = ['sensor_{}'.format(i) for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

# 专家经验：剔除FD001中的常数列
drop_sensors = ['sensor_1', 'sensor_5', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19']
relevant_sensors = [s for s in sensor_names if s not in drop_sensors]
relevant_features = setting_names + relevant_sensors

# 2. 特征工程函数：引入滑动平均
def add_rolling_features(df, window_size=10):
    """
    对每个单元独立进行滑动平均处理
    """
    # 按 unit_number 分组，对相关特征进行滑动平均
    rolled_df = df.groupby('unit_number')[relevant_features].rolling(window=window_size).mean().reset_index(level=0, drop=True)
    
    # 将原始数据中的非特征列（unit, cycle, RUL等）保留，替换特征列为平滑后的值
    df_rolled = df.copy()
    df_rolled[relevant_features] = rolled_df
    
    # 滑动窗口前 (window_size-1) 个点会产生 NaN，使用前向填充或直接删除
    # PHM专家建议：由于是离线训练，直接删除不完整窗口，保证训练数据质量
    df_rolled = df_rolled.dropna()
    return df_rolled

# 3. 数据加载与平滑处理
def load_and_preprocess(file_path, is_train=True):
    df = pd.read_csv(file_path, sep='\s+', header=None, names=col_names)
    
    if is_train:
        # 计算分段 RUL (Piecewise RUL)
        max_cycle = df.groupby('unit_number')['time_cycles'].max()
        df = df.merge(max_cycle.to_frame(name='max_cycle'), left_on='unit_number', right_index=True)
        df['RUL'] = (df['max_cycle'] - df['time_cycles']).clip(upper=125)
        df = df.drop('max_cycle', axis=1)
    
    # 核心进阶步骤：执行滑动平滑 (Window Size = 10)
    df = add_rolling_features(df, window_size=10)
    return df

train_df = load_and_preprocess(train_file, is_train=True)
test_df = load_and_preprocess(test_file, is_train=False)
y_test_truth = pd.read_csv(rul_file, sep='\s+', header=None, names=['RUL'])

# 4. 特征缩放
scaler = MinMaxScaler()
train_df[relevant_features] = scaler.fit_transform(train_df[relevant_features])
test_df[relevant_features] = scaler.transform(test_df[relevant_features])

# 5. 准备 SVR 训练与测试集
# 训练集：使用所有平滑后的历史轨迹点
X_train = train_df[relevant_features].values
y_train = train_df['RUL'].values

# 测试集：取每个 unit 的最后一个平滑后的时间点
X_test = test_df.groupby('unit_number').last()[relevant_features].values
y_test = y_test_truth['RUL'].values

# 6. SVR 模型构建与训练 (引入更稳健的超参数)
print("正在训练基于滑动平均特征的 SVR 模型...")
svr_model = SVR(kernel='rbf', C=150, epsilon=0.05, gamma='scale')
svr_model.fit(X_train, y_train)

# 7. 预测与性能评估
y_pred = np.maximum(svr_model.predict(X_test), 0) # 修正负值

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
plt.rcParams['font.sans-serif'] = ['SimHei'] # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
print(f"\n--- 进阶 SVR (滑动窗口=10) 预测结果 ---")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

# 8. 结果可视化
plt.figure(figsize=(15, 6))
plt.plot(y_test, color='darkorange', label='真实寿命 (Actual RUL)', marker='o', linewidth=1)
plt.plot(y_pred, color='navy', label='进阶SVR预测 (Smooth SVR)', marker='x', linewidth=1)
plt.title('基于滑动平均特征增强的 SVR 寿命预测 (FD001)', fontsize=14)
plt.xlabel('发动机单元编号 (Unit Number)')
plt.ylabel('剩余循环数 (Cycles)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()