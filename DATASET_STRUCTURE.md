# 数据集结构说明

本项目共整理了 5 类数据集，统一放在 `dataset/` 目录下。它们分别对应伺服控制精度退化、制冷机温控性能退化、光电探测灵敏度下降、图像质量下降以及 C-MAPSS 发动机退化公开数据。

其中 `sensitivity` 和 `image_quality` 来自原始光电探测仿真数据目录：

```text
D:\AAALabATE-code\数据驱动的故障预测\光电探测项目仿真数据集\DegradationData\DegradationData
```

原始 DegradationData 中包含多种退化模式。本项目根据实验任务将其中与灵敏度下降相关的模式整理为 `sensitivity` 数据集，将与成像质量下降相关的模式整理为 `image_quality` 数据集。整理后的数据既保留了面向训练和测试的 `client_large` 大样本表，也保留了用于外部验证和可视化展示的 `dense_single_unit` 单元密集采样表。

## 总览

| 数据集 | 项目路径 | 主要任务 | 核心规模 |
| --- | --- | --- | --- |
| `sifuqi` | `dataset/sifuqi/` | 伺服跟踪精度退化预测 | 4 个退化等级 CSV，共 24,000 行 |
| `zhilengji` | `dataset/zhilengji/` | 制冷机温控性能退化预测 | 10 个仿真 group，共 8,010 行 |
| `sensitivity` | `dataset/sensitivity/` | 探测器灵敏度下降预测 | large 42,978 行；dense 607 行 |
| `image_quality` | `dataset/image_quality/` | 图像质量退化预测 | large 71,232 行；dense 999 行 |
| `cmapss` | `dataset/cmapss/` | 发动机 RUL 预测公开对照 | FD001-FD004 四个子集 |

## 1. `sifuqi`：伺服控制精度退化数据

该数据集模拟二自由度伺服控制系统在长期运行过程中的控制精度退化。每个 CSV 对应一个退化等级，包含方位轴和俯仰轴的指令、实际响应、误差、电流、温度、振动和 MTF 等字段。

### 文件结构

```text
dataset/sifuqi/
├── servo_normal.csv       # 正常工况，6000 行
├── servo_mild.csv         # 轻度退化，6000 行
├── servo_moderate.csv     # 中度退化，6000 行
├── servo_severe.csv       # 重度退化，6000 行
├── summary.json           # 退化参数与指标摘要
├── README.md              # 原始数据说明
└── *.png                  # 各等级可视化图
```

### 数据规模

| 文件 | 行数 | 列数 | 时间范围 |
| --- | ---: | ---: | --- |
| `servo_normal.csv` | 6,000 | 13 | `timestamp` 0-59.99 |
| `servo_mild.csv` | 6,000 | 13 | `timestamp` 0-59.99 |
| `servo_moderate.csv` | 6,000 | 13 | `timestamp` 0-59.99 |
| `servo_severe.csv` | 6,000 | 13 | `timestamp` 0-59.99 |

### 主要字段

| 字段 | 含义 |
| --- | --- |
| `timestamp` | 采样时间 |
| `azimuth_cmd`, `pitch_cmd` | 方位轴、俯仰轴指令值 |
| `azimuth_actual`, `pitch_actual` | 方位轴、俯仰轴实际响应 |
| `azimuth_error`, `pitch_error` | 方位轴、俯仰轴跟踪误差 |
| `azimuth_current`, `pitch_current` | 两个轴的电机电流 |
| `temperature` | 温度 |
| `vibration` | 振动信号 |
| `mtf` | 调制传递函数相关指标 |
| `label` | `normal` 或 `degraded` |

代码中主要使用 `azimuth_error`、`pitch_error` 等控制误差字段构造退化特征，并根据文件名中的 normal、mild、moderate、severe 信息形成退化等级、HI 和故障标签。

## 2. `zhilengji`：制冷机温控性能退化数据

该数据集描述斯特林制冷机在不同仿真组下的温控性能退化。每个 group 是一条完整退化序列，主要关注稳态温度、制冷时间和温度波动。

### 文件结构

```text
dataset/zhilengji/
├── all_simulation.csv          # 合并后的完整数据，8010 行
├── simulation_group_0.csv
├── ...
├── simulation_group_9.csv      # 10 个独立仿真 group
├── all_head_30.csv             # 每组前 30 个周期
├── all_tail_30.csv             # 每组后 30 个周期
└── group_*_head_30.csv / group_*_tail_30.csv
```

### 数据规模

| 文件 | 行数 | 说明 |
| --- | ---: | --- |
| `all_simulation.csv` | 8,010 | 10 个 group 合并，每个 group 801 个周期 |
| `simulation_group_*.csv` | 每个 801 | 单个仿真组完整退化过程 |
| `all_head_30.csv` | 300 | 10 个 group 的前 30 个周期 |
| `all_tail_30.csv` | 300 | 10 个 group 的后 30 个周期 |

### 主要字段

| 字段 | 含义 |
| --- | --- |
| `work_cycle` | 工作周期，范围 0-800 |
| `T_stable_K` | 稳态温度 |
| `t_cool_hours` | 制冷时间 |
| `sigma_T_K` | 温度波动程度 |
| `group_id` | 仿真组编号，0-9 |

代码中主要使用 `T_stable_K`、`t_cool_hours`、`sigma_T_K` 作为退化特征，并基于这些物理量计算 HI、RUL 和故障标签。

## 3. `sensitivity`：光电探测灵敏度下降数据

该数据集由原始 DegradationData 拆解得到，保留与探测器灵敏度下降相关的退化模式。它主要描述探测器响应能力、噪声等指标随退化过程的变化。

### 文件结构

```text
dataset/sensitivity/
├── sensitivity_degradation_client_large.csv
├── sensitivity_degradation_dense_single_unit.csv
├── sensitivity_degradation_summary.csv
└── README.md
```

### 数据规模

| 文件 | 行数 | unit 数 | cycle 范围 | 用途 |
| --- | ---: | ---: | --- | --- |
| `sensitivity_degradation_client_large.csv` | 42,978 | 360 | 1-151 | 主要训练和测试数据 |
| `sensitivity_degradation_dense_single_unit.csv` | 607 | 3 | 1-213 | 单元密集采样外部验证/可视化 |
| `sensitivity_degradation_summary.csv` | 2 | - | - | 两个数据文件的摘要 |

### 退化模式分布

`client_large`：

| 模式 | 行数 |
| --- | ---: |
| `normal` | 11,831 |
| `sensitivity_degradation` | 14,171 |
| `coupled_severe_fault` | 16,976 |

`dense_single_unit`：

| 模式 | 行数 |
| --- | ---: |
| `normal` | 213 |
| `sensitivity_degradation` | 209 |
| `coupled_severe_fault` | 185 |

### 主要字段

| 字段 | 含义 |
| --- | --- |
| `unit` | 设备或仿真单元编号 |
| `cycle` | 退化周期 |
| `day` | 对应天数或时间尺度 |
| `fault_mode` | 故障/退化模式 |
| `severity_level` | 退化严重程度 |
| `avg_detectivity` | 平均探测率，灵敏度相关核心指标 |
| `NETD_mK` | 噪声等效温差 |
| `SiTF` | 信号传递函数相关指标 |
| `signal_gain` | 信号增益 |
| `read_noise_index` | 读出噪声指标 |
| `sensitivity_health` | 灵敏度健康指标 |
| `physical_degradation_index` | 物理退化程度 |
| `health_index` | 统一健康指标 |
| `binary_label` | 二分类标签，0 为 normal，1 为 degraded |
| `binary_label_name` | 二分类标签名称 |
| `domain_label` | 领域故障标签 |

代码中主要使用 `avg_detectivity`、`NETD_mK` 等灵敏度特征，以及 `health_index`、`binary_label`、`fault_mode` 等标签字段。

## 4. `image_quality`：光电图像质量退化数据

该数据集同样由原始 DegradationData 拆解得到，保留与图像质量退化相关的模式，包括 MTF 下降、非均匀性、坏点退化和复合严重故障等。

### 文件结构

```text
dataset/image_quality/
├── image_quality_degradation_client_large.csv
├── image_quality_degradation_dense_single_unit.csv
├── image_quality_degradation_summary.csv
└── README.md
```

### 数据规模

| 文件 | 行数 | unit 数 | cycle 范围 | 用途 |
| --- | ---: | ---: | --- | --- |
| `image_quality_degradation_client_large.csv` | 71,232 | 600 | 1-151 | 主要训练和测试数据 |
| `image_quality_degradation_dense_single_unit.csv` | 999 | 5 | 1-232 | 单元密集采样外部验证/可视化 |
| `image_quality_degradation_summary.csv` | 2 | - | - | 两个数据文件的摘要 |

### 退化模式分布

`client_large`：

| 模式 | 行数 |
| --- | ---: |
| `normal` | 11,831 |
| `mtf_degradation` | 14,058 |
| `nonuniformity_degradation` | 14,170 |
| `bad_pixel_degradation` | 14,197 |
| `coupled_severe_fault` | 16,976 |

`dense_single_unit`：

| 模式 | 行数 |
| --- | ---: |
| `normal` | 213 |
| `mtf_degradation` | 217 |
| `nonuniformity_degradation` | 232 |
| `bad_pixel_degradation` | 152 |
| `coupled_severe_fault` | 185 |

### 主要字段

| 字段 | 含义 |
| --- | --- |
| `unit` | 设备或仿真单元编号 |
| `cycle` | 退化周期 |
| `day` | 对应天数或时间尺度 |
| `fault_mode` | 故障/退化模式 |
| `severity_level` | 退化严重程度 |
| `MTF50` | MTF50 指标 |
| `MTF_Nyquist` | Nyquist 频率处 MTF |
| `mtf_quality` | MTF 综合质量指标 |
| `defocus_index` | 离焦程度指标 |
| `low_pass_cutoff_ratio` | 低通截止比例 |
| `bad_pixel_rate` | 坏点率 |
| `random_bad_pixel_rate` | 随机坏点率 |
| `cluster_bad_pixel_rate` | 聚簇坏点率 |
| `row_col_defect_rate` | 行列缺陷率 |
| `response_nonuniformity` | 响应非均匀性 |
| `PRNU` | 光响应非均匀性 |
| `DSNU` | 暗信号非均匀性 |
| `FPN_index` | 固定图案噪声指标 |
| `stripe_noise_index` | 条纹噪声指标 |
| `image_quality_health` | 图像质量健康指标 |
| `physical_degradation_index` | 物理退化程度 |
| `health_index` | 统一健康指标 |
| `binary_label` | 二分类标签，0 为 normal，1 为 degraded |
| `binary_label_name` | 二分类标签名称 |
| `domain_label` | 领域故障标签 |

代码中主要使用 MTF、坏点、非均匀性和噪声相关字段构造图像质量退化特征，并使用 `health_index` 和 `binary_label` 作为 HI 预测与故障分类目标。

## 5. `cmapss`：C-MAPSS 发动机退化数据

`cmapss` 是 NASA Turbofan Engine Degradation Simulation 数据集，在本项目中主要作为公开 benchmark 对照数据。原始数据包含 FD001-FD004 四个子集，每个子集都有 train、test 和对应的 RUL 标签文件。

### 文件结构

```text
dataset/cmapss/
├── train_FD001.txt
├── test_FD001.txt
├── RUL_FD001.txt
├── train_FD002.txt
├── test_FD002.txt
├── RUL_FD002.txt
├── train_FD003.txt
├── test_FD003.txt
├── RUL_FD003.txt
├── train_FD004.txt
├── test_FD004.txt
├── RUL_FD004.txt
└── readme.txt / docs / 原始参考代码
```

### 数据规模

| 子集 | train 行数 | test 行数 | RUL 行数 | train/test 列数 |
| --- | ---: | ---: | ---: | ---: |
| FD001 | 20,631 | 13,096 | 100 | 26 |
| FD002 | 53,759 | 33,991 | 259 | 26 |
| FD003 | 24,720 | 16,596 | 100 | 26 |
| FD004 | 61,249 | 41,214 | 248 | 26 |

### 主要字段

C-MAPSS 原始 txt 文件没有表头，代码中按标准格式解析：

| 字段组 | 含义 |
| --- | --- |
| 第 1 列 | `engine_id`，发动机编号 |
| 第 2 列 | `cycle`，运行周期 |
| 第 3-5 列 | operating settings，工况设置 |
| 第 6-26 列 | sensor measurements，21 个传感器测量值 |
| `RUL_FD*.txt` | 测试集中每台发动机最后一个周期对应的剩余寿命 |

本项目中 C-MAPSS 主要用于 RUL 预测与故障预测算法对照。默认运行 `--dataset all` 时不会包含 C-MAPSS，需要显式使用 `--include-cmapss` 或单独指定 `--dataset cmapss`。

## 代码使用字段摘要

| 数据集 | 时间列 | 单元/分组列 | 健康指标列 | 主要特征 |
| --- | --- | --- | --- | --- |
| `sifuqi` | `timestamp` | 代码内按连续片段构造 `sequence_id` | 由退化等级构造 | `azimuth_error`, `pitch_error`, `temperature`, `vibration`, `mtf` |
| `zhilengji` | `work_cycle` | `group_id` | 由温控性能退化计算 | `T_stable_K`, `t_cool_hours`, `sigma_T_K` |
| `sensitivity` | `day` / `cycle` | `unit` | `health_index` / `sensitivity_health` | `avg_detectivity`, `NETD_mK`, `SiTF`, `signal_gain`, `read_noise_index` |
| `image_quality` | `day` / `cycle` | `unit` | `health_index` / `image_quality_health` | MTF、坏点、非均匀性、噪声相关字段 |
| `cmapss` | `cycle` | `engine_id` | 由 RUL 构造 HI | operating settings + sensor measurements |

## dense single-unit 数据说明

`sensitivity` 和 `image_quality` 中的 dense single-unit 文件不是默认训练集，而是更密集的单元退化轨迹。它们适合用于观察模型在完整退化过程上的预测曲线和误差分布。

当前代码的默认逻辑是：先在 `client_large` 上训练模型，再将训练好的模型应用到 `dense_single_unit` 上进行外部验证或可视化。因此 dense 结果可以反映模型对采样密度、单元分布和时间尺度变化的适应能力，但不等同于在 dense 数据上重新训练得到的结果。
