import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
class ELM:
    """
    极限学习机（Extreme Learning Machine）实现
    
    ELM的核心思想：
    - 隐层输出矩阵：H = g(aX + b)
    - 输出权重：β = H⁺T
    其中H⁺是Moore-Penrose广义逆
    """
    
    def __init__(self, n_hidden=100, activation='sigmoid', random_state=42):
        """
        参数:
            n_hidden: 隐层节点数
            activation: 激活函数类型 ('sigmoid', 'relu', 'tanh')
            random_state: 随机种子
        """
        self.n_hidden = n_hidden
        self.activation = activation
        self.random_state = random_state
        self.input_weights = None
        self.biases = None
        self.output_weights = None
        
    def _activation_function(self, x):
        """激活函数 g(x)"""
        if self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        elif self.activation == 'relu':
            return np.maximum(0, x)
        elif self.activation == 'tanh':
            return np.tanh(x)
        else:
            raise ValueError(f"不支持的激活函数: {self.activation}")
    
    def fit(self, X, y):
        """
        训练ELM模型
        
        步骤:
        1. 随机初始化输入权重a和偏置b
        2. 计算隐层输出矩阵H
        3. 通过广义逆计算输出权重β
        """
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        
        # 随机初始化输入层到隐层的权重和偏置
        self.input_weights = np.random.randn(n_features, self.n_hidden)
        self.biases = np.random.randn(self.n_hidden)
        
        # 计算隐层输出矩阵 H
        H = self._calculate_hidden_output(X)
        
        # 计算输出权重 β = H⁺T
        # 使用Moore-Penrose广义逆
        self.output_weights = np.linalg.pinv(H) @ y.reshape(-1, 1)
        
        return self
    
    def _calculate_hidden_output(self, X):
        """
        计算隐层输出矩阵H
        \[H = g(aX + b)\]
        """
        # H的维度: (N × L)，N是样本数，L是隐层节点数
        linear_output = X @ self.input_weights + self.biases
        H = self._activation_function(linear_output)
        return H
    
    def predict(self, X):
        """
        预测输出
        \[Y = Hβ\]
        """
        H = self._calculate_hidden_output(X)
        predictions = H @ self.output_weights
        return predictions.flatten()


class RULPredictor:
    """剩余使用寿命预测器"""
    
    def __init__(self, max_rul=125):
        """
        参数:
            max_rul: RUL的最大值（用于截断）
        """
        self.max_rul = max_rul
        self.scaler = MinMaxScaler()
        self.model = None
        self.feature_cols = None
        
    def load_data(self, train_path, test_path, rul_path):
        """加载NASA C-MAPSS数据集"""
        # 列名定义
        columns = ['unit', 'cycle'] + [f'setting{i}' for i in range(1, 4)] + \
                  [f'sensor{i}' for i in range(1, 22)]
        
        # 读取数据
        train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=columns)
        test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=columns)
        rul_df = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['RUL'])
        
        return train_df, test_df, rul_df
    
    def add_rul_labels(self, df):
        """
        为训练数据添加RUL标签
        RUL = max_cycle - current_cycle
        """
        # 计算每个引擎的最大周期
        max_cycles = df.groupby('unit')['cycle'].max().reset_index()
        max_cycles.columns = ['unit', 'max_cycle']
        
        # 合并并计算RUL
        df = df.merge(max_cycles, on='unit', how='left')
        df['RUL'] = df['max_cycle'] - df['cycle']
        
        # 截断RUL到最大值
        df['RUL'] = df['RUL'].clip(upper=self.max_rul)
        
        return df
    
    def preprocess_data(self, train_df, test_df):
        """
        数据预处理和特征工程
        
        步骤:
        1. 移除常量特征
        2. 添加滚动统计特征
        3. 数据归一化
        """
        # 移除unit和cycle列
        drop_cols = ['unit', 'cycle']
        
        # 识别常量或低方差特征
        train_std = train_df.std()
        constant_cols = train_std[train_std < 0.01].index.tolist()
        drop_cols.extend(constant_cols)
        
        # 保留的特征列
        self.feature_cols = [col for col in train_df.columns 
                            if col not in drop_cols and col != 'RUL' and col != 'max_cycle']
        
        print(f"使用的特征数量: {len(self.feature_cols)}")
        print(f"移除的特征: {constant_cols}")
        
        # 添加滚动统计特征（可选）
        train_df = self._add_rolling_features(train_df)
        test_df = self._add_rolling_features(test_df)
        
        # 更新特征列
        rolling_cols = [col for col in train_df.columns if 'rolling' in col]
        self.feature_cols.extend(rolling_cols)
        
        # 提取特征和标签
        X_train = train_df[self.feature_cols].values
        y_train = train_df['RUL'].values
        X_test = test_df[self.feature_cols].values
        
        # 归一化
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        return X_train, y_train, X_test
    
    def _add_rolling_features(self, df):
        """添加滚动窗口统计特征"""
        window_size = 5
        sensor_cols = [col for col in df.columns if 'sensor' in col]
        
        for col in sensor_cols[:5]:  # 只对前5个传感器添加，避免特征过多
            df[f'{col}_rolling_mean'] = df.groupby('unit')[col].transform(
                lambda x: x.rolling(window=window_size, min_periods=1).mean()
            )
            df[f'{col}_rolling_std'] = df.groupby('unit')[col].transform(
                lambda x: x.rolling(window=window_size, min_periods=1).std()
            ).fillna(0)
        
        return df
    
    def prepare_test_data(self, test_df, rul_df):
        """准备测试数据的真实RUL标签"""
        # 获取每个引擎的最后一个周期
        last_cycles = test_df.groupby('unit')['cycle'].max().reset_index()
        last_cycles['RUL'] = rul_df['RUL'].values
        
        # 合并到测试数据
        test_df = test_df.merge(last_cycles[['unit', 'RUL']], on='unit', how='left')
        
        return test_df
    
    def train(self, X_train, y_train, n_hidden=100, activation='sigmoid'):
        """训练ELM模型"""
        print(f"\n训练ELM模型...")
        print(f"隐层节点数: {n_hidden}")
        print(f"激活函数: {activation}")
        
        self.model = ELM(n_hidden=n_hidden, activation=activation)
        self.model.fit(X_train, y_train)
        
        print("模型训练完成!")
        
    def evaluate(self, X_test, y_test):
        """评估模型性能"""
        y_pred = self.model.predict(X_test)
        
        # 计算评估指标
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        
        # 计算PHM08评分函数
        score = self._calculate_score(y_test, y_pred)
        
        print(f"\n模型评估结果:")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"PHM08 Score: {score:.2f}")
        
        return {'rmse': rmse, 'mae': mae, 'score': score, 'predictions': y_pred}
    
    def _calculate_score(self, y_true, y_pred):
        """
        计算PHM08竞赛评分函数
        
        评分规则:
        - 如果预测值 < 真实值（早预测）: s = exp(-d/13) - 1
        - 如果预测值 >= 真实值（晚预测）: s = exp(d/10) - 1
        其中d是预测误差的绝对值
        """
        d = y_pred - y_true
        score = np.sum(np.where(d < 0, np.exp(-d/13) - 1, np.exp(d/10) - 1))
        return score
    
    def plot_predictions(self, y_test, y_pred, n_samples=100):
        """可视化预测结果"""
        plt.figure(figsize=(12, 5))
        
        # 选择部分样本进行可视化
        indices = np.random.choice(len(y_test), min(n_samples, len(y_test)), replace=False)
        indices = np.sort(indices)
        
        plt.subplot(1, 2, 1)
        plt.scatter(y_test[indices], y_pred[indices], alpha=0.5)
        plt.plot([0, max(y_test)], [0, max(y_test)], 'r--', lw=2)
        plt.xlabel('真实RUL')
        plt.ylabel('预测RUL')
        plt.title('预测值 vs 真实值')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        errors = y_pred[indices] - y_test[indices]
        plt.hist(errors, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('预测误差')
        plt.ylabel('频数')
        plt.title('预测误差分布')
        plt.axvline(x=0, color='r', linestyle='--', lw=2)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('elm_rul_prediction.png', dpi=300, bbox_inches='tight')
        print("\n预测结果图已保存为 'elm_rul_prediction.png'")
        plt.show()


def main():
    """主函数：完整的RUL预测流程"""
    
    print("="*60)
    print("基于极限学习机的涡扇发动机剩余寿命预测")
    print("="*60)
    
    # 数据路径（请根据实际情况修改）
    dataset = 'FD001'  # 可选: FD001, FD002, FD003, FD004
    train_path = f'train_{dataset}.txt'
    test_path = f'test_{dataset}.txt'
    rul_path = f'RUL_{dataset}.txt'
    
    # 初始化预测器
    predictor = RULPredictor(max_rul=125)
    
    # 加载数据
    print(f"\n加载数据集: {dataset}")
    train_df, test_df, rul_df = predictor.load_data(train_path, test_path, rul_path)
    print(f"训练集大小: {train_df.shape}")
    print(f"测试集大小: {test_df.shape}")
    
    # 添加RUL标签
    train_df = predictor.add_rul_labels(train_df)
    test_df = predictor.prepare_test_data(test_df, rul_df)
    
    # 数据预处理
    print("\n数据预处理...")
    X_train, y_train, X_test = predictor.preprocess_data(train_df, test_df)
    
    # 获取测试集最后一个周期的RUL作为真实标签
    y_test = test_df.groupby('unit')['RUL'].last().values
    
    print(f"训练样本数: {X_train.shape[0]}")
    print(f"测试样本数: {len(y_test)}")
    print(f"特征维度: {X_train.shape[1]}")
    
    # 训练模型
    predictor.train(X_train, y_train, n_hidden=100, activation='sigmoid')
    
    # 预测测试集最后一个周期
    test_last = test_df.groupby('unit').tail(1)
    X_test_last = test_last[predictor.feature_cols].values
    X_test_last = predictor.scaler.transform(X_test_last)
    
    # 评估模型
    results = predictor.evaluate(X_test_last, y_test)
    
    # 可视化结果
    predictor.plot_predictions(y_test, results['predictions'])
    
    # 保存预测结果
    results_df = pd.DataFrame({
        'unit': test_last['unit'].values,
        'true_RUL': y_test,
        'predicted_RUL': results['predictions'],
        'error': results['predictions'] - y_test
    })
    results_df.to_csv(f'elm_predictions_{dataset}.csv', index=False)
    print(f"\n预测结果已保存为 'elm_predictions_{dataset}.csv'")
    
    print("\n" + "="*60)
    print("预测完成!")
    print("="*60)


if __name__ == "__main__":
    main()
