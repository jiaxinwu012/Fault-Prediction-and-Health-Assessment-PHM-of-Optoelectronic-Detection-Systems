# 光电探测灵敏度下降数据集

## 概述

本目录整理的是光电探测系统中与探测灵敏度下降相关的退化数据。数据来自原始 `DegradationData/DegradationData/outputs` 仿真输出，经过筛选和字段统一后，用于故障分类、健康指标 HI 预测和剩余寿命 RUL 预测等任务。

灵敏度数据主要描述探测器响应能力、噪声水平、信号增益等指标随退化过程的变化。数据中同时保留了大样本训练/测试表和密集单元退化轨迹表。

## 文件说明

```text
sensitivity/
├── sensitivity_degradation_client_large.csv       # 大样本训练/测试数据
├── sensitivity_degradation_dense_single_unit.csv  # 单元密集采样数据，用于外部验证和可视化
├── sensitivity_degradation_summary.csv            # 数据规模和标签分布摘要
└── README.md                                      # 本说明文件
```

## 数据规模

| 文件 | 行数 | unit 数 | cycle 范围 | 用途 |
| --- | ---: | ---: | --- | --- |
| `sensitivity_degradation_client_large.csv` | 42,978 | 360 | 1-151 | 主要训练和测试数据 |
| `sensitivity_degradation_dense_single_unit.csv` | 607 | 3 | 1-213 | 单元密集采样外部验证/可视化 |
| `sensitivity_degradation_summary.csv` | 2 | - | - | 两个数据文件的摘要 |

## 退化模式

| `fault_mode` | 含义 |
| --- | --- |
| `normal` | 正常状态 |
| `sensitivity_degradation` | 灵敏度下降退化 |
| `coupled_severe_fault` | 多因素耦合的严重故障状态 |

### `client_large` 模式分布

| 模式 | 行数 |
| --- | ---: |
| `normal` | 11,831 |
| `sensitivity_degradation` | 14,171 |
| `coupled_severe_fault` | 16,976 |

### `dense_single_unit` 模式分布

| 模式 | 行数 |
| --- | ---: |
| `normal` | 213 |
| `sensitivity_degradation` | 209 |
| `coupled_severe_fault` | 185 |

## 主要字段

| 字段 | 含义 |
| --- | --- |
| `unit` | 设备或仿真单元编号 |
| `cycle` | 退化周期 |
| `day` | 对应天数或时间尺度 |
| `fault_mode` | 故障/退化模式 |
| `severity_level` | 退化严重程度，如 `normal`、`degraded`、`severe` |
| `avg_detectivity` | 平均探测率，反映探测器灵敏度水平 |
| `NETD_mK` | 噪声等效温差，数值越大通常表示探测性能越差 |
| `SiTF` | 信号传递函数相关指标 |
| `signal_gain` | 信号增益 |
| `read_noise_index` | 读出噪声指标 |
| `sensitivity_health` | 灵敏度健康指标 |
| `physical_degradation_index` | 物理退化程度指标 |
| `health_index` | 统一健康指标，当前与 `sensitivity_health` 对齐 |
| `binary_label` | 二分类标签，0 表示 normal，1 表示 degraded |
| `binary_label_name` | 二分类标签名称，`normal` 或 `degraded` |
| `domain_label` | 领域故障标签 |

## 标签说明

- `binary_label` 用于故障二分类任务：`0 = normal`，`1 = degraded`。
- `fault_mode` 用于多模式退化识别。
- `health_index` 用于 HI 预测，数值越高表示健康状态越好。
- `physical_degradation_index` 用于描述物理退化程度，数值越高表示退化越严重。

## 在本项目中的使用

项目代码默认将 `sensitivity_degradation_client_large.csv` 作为主要训练和测试数据。`sensitivity_degradation_dense_single_unit.csv` 更适合用于训练后模型的外部验证、退化曲线展示和预测效果可视化，不作为默认重新训练数据。

常用特征包括：

```text
avg_detectivity, NETD_mK, SiTF, signal_gain, read_noise_index
```

常用目标包括：

```text
health_index, binary_label, fault_mode
```
