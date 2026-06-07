import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from pathlib import Path
import time
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class CMAPSSPredictor:
    """基于SVR的CMAPSS数据集RUL预测器"""
    
    def __init__(self, max_rul=125):
        self.max_rul = max_rul
        self.scaler = StandardScaler()
        self.model = None
        self.sensor_cols = None
        self.selected_sensors = None
        
    def load_data(self, train_path, test_path, rul_path):
        """加载CMAPSS数据集"""
        train_path = Path(train_path)
        test_path = Path(test_path)
        rul_path = Path(rul_path)
        
        columns = ['unit', 'cycle'] + \
                  [f'setting{i}' for i in range(1, 4)] + \
                  [f'sensor{i}' for i in range(1, 22)]
        
        self.train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=columns, engine='python')
        self.test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=columns, engine='python')
        self.rul_true = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['RUL'], engine='python')
        
        print(f"训练数据: {len(self.train_df)} 条记录, {self.train_df['unit'].nunique()} 个引擎")
        print(f"测试数据: {len(self.test_df)} 条记录, {self.test_df['unit'].nunique()} 个引擎")
        
        return self
    
    def add_rul_labels(self, df, is_train=True):
        """为数据添加RUL标签"""
        df = df.copy()
        
        if is_train:
            max_cycles = df.groupby('unit')['cycle'].max().reset_index()
            max_cycles.columns = ['unit', 'max_cycle']
            df = df.merge(max_cycles, on='unit', how='left')
            df['RUL'] = df['max_cycle'] - df['cycle']
            df['RUL'] = df['RUL'].apply(lambda x: min(x, self.max_rul))
            df = df.drop('max_cycle', axis=1)
        
        return df
    
    def feature_engineering(self, train_df, test_df):
        """特征工程"""
        self.sensor_cols = [col for col in train_df.columns if col.startswith('sensor')]
        setting_cols = [col for col in train_df.columns if col.startswith('setting')]
        
        sensor_var = train_df[self.sensor_cols].var()
        self.selected_sensors = sensor_var[sensor_var > 0.01].index.tolist()
        
        print(f"原始传感器数量: {len(self.sensor_cols)}")
        print(f"选择的传感器数量: {len(self.selected_sensors)}")
        
        feature_cols = setting_cols + self.selected_sensors
        
        train_features = train_df[feature_cols].values
        test_features = test_df[feature_cols].values
        
        self.scaler.fit(train_features)
        train_scaled = self.scaler.transform(train_features)
        test_scaled = self.scaler.transform(test_features)
        
        train_processed = train_df[['unit', 'cycle']].copy()
        test_processed = test_df[['unit', 'cycle']].copy()
        
        for i, col in enumerate(feature_cols):
            train_processed[col] = train_scaled[:, i]
            test_processed[col] = test_scaled[:, i]
        
        if 'RUL' in train_df.columns:
            train_processed['RUL'] = train_df['RUL'].values
        
        self.feature_cols = feature_cols
        
        return train_processed, test_processed
    
    def prepare_test_data(self, test_df):
        """准备测试数据"""
        last_cycles = test_df.groupby('unit').last().reset_index()
        X_test = last_cycles[self.feature_cols].values
        return X_test, last_cycles
    
    def train_fast(self, train_df):
        """快速训练模式（不使用交叉验证）"""
        X_train = train_df[self.feature_cols].values
        y_train = train_df['RUL'].values
        
        print("\n开始SVR模型训练（快速模式 - 无交叉验证）...")
        start_time = time.time()
        
        # 使用经验参数
        self.model = SVR(
            kernel='rbf',
            C=100,
            epsilon=0.1,
            gamma='scale',
            cache_size=1000
        )
        
        self.model.fit(X_train, y_train)
        
        elapsed = time.time() - start_time
        print(f"训练耗时: {elapsed:.2f}秒")
        
        y_pred_train = self.model.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        train_mae = mean_absolute_error(y_train, y_pred_train)
        
        print(f"训练集RMSE: {train_rmse:.2f}")
        print(f"训练集MAE: {train_mae:.2f}")
        
        return self
    
    def train_balanced(self, train_df, cv_folds=3):
        """平衡训练模式（简化的交叉验证）"""
        X_train = train_df[self.feature_cols].values
        y_train = train_df['RUL'].values
        
        print("\n开始SVR模型训练（平衡模式 - 简化交叉验证）...")
        start_time = time.time()
        
        # 减少参数搜索范围：2*1*2 = 4种组合 * 3折 = 12次训练
        param_grid = {
            'C': [50, 100],
            'epsilon': [0.1],
            'gamma': ['scale', 0.01]
        }
        
        svr = SVR(kernel='rbf', cache_size=1000)
        
        grid_search = GridSearchCV(
            svr, 
            param_grid, 
            cv=cv_folds,
            scoring='neg_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.model = grid_search.best_estimator_
        
        elapsed = time.time() - start_time
        print(f"训练耗时: {elapsed:.2f}秒")
        print(f"\n最佳超参数: {grid_search.best_params_}")
        print(f"交叉验证最佳RMSE: {np.sqrt(-grid_search.best_score_):.2f}")
        
        y_pred_train = self.model.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        train_mae = mean_absolute_error(y_train, y_pred_train)
        
        print(f"训练集RMSE: {train_rmse:.2f}")
        print(f"训练集MAE: {train_mae:.2f}")
        
        return self
    
    def train_full(self, train_df, cv_folds=5):
        """完整训练模式（完整交叉验证）"""
        X_train = train_df[self.feature_cols].values
        y_train = train_df['RUL'].values
        
        print("\n开始SVR模型训练（完整模式 - 完整交叉验证）...")
        print("警告：这可能需要较长时间...")
        start_time = time.time()
        
        param_grid = {
            'C': [10, 50, 100, 200],
            'epsilon': [0.01, 0.1, 0.5],
            'gamma': ['scale', 'auto', 0.001, 0.01]
        }
        
        svr = SVR(kernel='rbf', cache_size=1000)
        
        grid_search = GridSearchCV(
            svr, 
            param_grid, 
            cv=cv_folds,
            scoring='neg_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.model = grid_search.best_estimator_
        
        elapsed = time.time() - start_time
        print(f"训练耗时: {elapsed:.2f}秒 ({elapsed/60:.2f}分钟)")
        print(f"\n最佳超参数: {grid_search.best_params_}")
        print(f"交叉验证最佳RMSE: {np.sqrt(-grid_search.best_score_):.2f}")
        
        y_pred_train = self.model.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        train_mae = mean_absolute_error(y_train, y_pred_train)
        
        print(f"训练集RMSE: {train_rmse:.2f}")
        print(f"训练集MAE: {train_mae:.2f}")
        
        return self
    
    def predict(self, test_df):
        """预测测试集RUL"""
        X_test, last_cycles = self.prepare_test_data(test_df)
        predictions = self.model.predict(X_test)
        predictions = np.maximum(predictions, 0)
        return predictions
    
    def evaluate(self, predictions, true_rul):
        """评估预测结果"""
        rmse = np.sqrt(mean_squared_error(true_rul, predictions))
        mae = mean_absolute_error(true_rul, predictions)
        
        errors = predictions - true_rul
        score = 0
        for error in errors:
            if error < 0:
                score += np.exp(-error / 13) - 1
            else:
                score += np.exp(error / 10) - 1
        
        print(f"\n测试集评估结果:")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"NASA Score: {score:.2f}")
        
        return {'RMSE': rmse, 'MAE': mae, 'Score': score}
    
    def plot_results(self, predictions, true_rul, save_path=None):
        """可视化预测结果"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].scatter(true_rul, predictions, alpha=0.5)
        axes[0].plot([0, max(true_rul)], [0, max(true_rul)], 'r--', lw=2)
        axes[0].set_xlabel('真实RUL', fontsize=12)
        axes[0].set_ylabel('预测RUL', fontsize=12)
        axes[0].set_title('预测值 vs 真实值', fontsize=14)
        axes[0].grid(True, alpha=0.3)
        
        errors = predictions - true_rul
        axes[1].hist(errors, bins=30, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('预测误差', fontsize=12)
        axes[1].set_ylabel('频数', fontsize=12)
        axes[1].set_title('预测误差分布', fontsize=14)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n图表已保存至: {save_path}")
        
        plt.show()


def main():
    """主函数"""
    dataset = 'FD001'
    data_dir = Path('D:\AAALabATE-code\数据驱动的故障预测\CMAPSS')
    
    train_path = data_dir / f'train_{dataset}.txt'
    test_path = data_dir / f'test_{dataset}.txt'
    rul_path = data_dir / f'RUL_{dataset}.txt'
    
    print("="*60)
    print("基于SVR的CMAPSS航空发动机RUL预测")
    print("="*60)
    print("\n训练模式选择:")
    print("1. 快速模式（无交叉验证，约30秒）")
    print("2. 平衡模式（简化交叉验证，约2-3分钟）")
    print("3. 完整模式（完整交叉验证，约10-15分钟）")
    
    mode = input("\n请选择模式 (1/2/3，默认1): ").strip() or '1'
    
    predictor = CMAPSSPredictor(max_rul=125)
    predictor.load_data(train_path, test_path, rul_path)
    
    print("\n添加RUL标签...")
    train_df = predictor.add_rul_labels(predictor.train_df, is_train=True)
    
    print("\n特征工程...")
    train_processed, test_processed = predictor.feature_engineering(train_df, predictor.test_df)
    
    # 根据选择的模式训练
    if mode == '1':
        predictor.train_fast(train_processed)
    elif mode == '2':
        predictor.train_balanced(train_processed, cv_folds=3)
    else:
        predictor.train_full(train_processed, cv_folds=5)
    
    print("\n预测测试集RUL...")
    predictions = predictor.predict(test_processed)
    
    true_rul = predictor.rul_true['RUL'].values
    metrics = predictor.evaluate(predictions, true_rul)
    
    predictor.plot_results(predictions, true_rul, save_path=f'svr_results_{dataset}.png')
    
    results_df = pd.DataFrame({
        'Unit': range(1, len(predictions) + 1),
        'True_RUL': true_rul,
        'Predicted_RUL': predictions,
        'Error': predictions - true_rul
    })
    results_df.to_csv(f'predictions_{dataset}.csv', index=False)
    print(f"\n预测结果已保存至: predictions_{dataset}.csv")
    
    print("\n" + "="*60)
    print("预测完成！")
    print("="*60)


if __name__ == '__main__':
    main()
