# 光电图像质量退化数据集

## 概述

本目录整理的是光电探测系统中与成像质量下降相关的退化数据。数据来自原始 `DegradationData/DegradationData/outputs` 仿真输出，经过筛选和字段统一后，用于故障分类、健康指标 HI 预测和剩余寿命 RUL 预测等任务。

图像质量数据覆盖 MTF 下降、非均匀性、坏点退化以及多因素耦合严重故障等模式，能够反映光电成像链路在退化过程中的空间响应、噪声、坏点和综合图像质量变化。

## 文件说明

```text
image_quality/
├── image_quality_degradation_client_large.csv       # 大样本训练/测试数据
├── image_quality_degradation_dense_single_unit.csv  # 单元密集采样数据，用于外部验证和可视化
├── image_quality_degradation_summary.csv            # 数据规模和标签分布摘要
└── README.md                                        # 本说明文件
```

## 数据规模

| 文件 | 行数 | unit 数 | cycle 范围 | 用途 |
| --- | ---: | ---: | --- | --- |
| `image_quality_degradation_client_large.csv` | 71,232 | 600 | 1-151 | 主要训练和测试数据 |
| `image_quality_degradation_dense_single_unit.csv` | 999 | 5 | 1-232 | 单元密集采样外部验证/可视化 |
| `image_quality_degradation_summary.csv` | 2 | - | - | 两个数据文件的摘要 |

## 退化模式

| `fault_mode` | 含义 |
| --- | --- |
| `normal` | 正常状态 |
| `mtf_degradation` | MTF/空间频率响应下降 |
| `nonuniformity_degradation` | 响应非均匀性退化 |
| `bad_pixel_degradation` | 坏点退化 |
| `coupled_severe_fault` | 多因素耦合的严重故障状态 |

### `client_large` 模式分布

| 模式 | 行数 |
| --- | ---: |
| `normal` | 11,831 |
| `mtf_degradation` | 14,058 |
| `nonuniformity_degradation` | 14,170 |
| `bad_pixel_degradation` | 14,197 |
| `coupled_severe_fault` | 16,976 |

### `dense_single_unit` 模式分布

| 模式 | 行数 |
| --- | ---: |
| `normal` | 213 |
| `mtf_degradation` | 217 |
| `nonuniformity_degradation` | 232 |
| `bad_pixel_degradation` | 152 |
| `coupled_severe_fault` | 185 |

## 主要字段

| 字段 | 含义 |
| --- | --- |
| `unit` | 设备或仿真单元编号 |
| `cycle` | 退化周期 |
| `day` | 对应天数或时间尺度 |
| `fault_mode` | 故障/退化模式 |
| `severity_level` | 退化严重程度，如 `normal`、`degraded`、`severe` |
| `MTF50` | MTF50 指标，反映中频成像清晰度 |
| `MTF_Nyquist` | Nyquist 频率处的 MTF 指标 |
| `mtf_quality` | MTF 综合质量指标 |
| `defocus_index` | 离焦程度指标 |
| `low_pass_cutoff_ratio` | 低通截止比例 |
| `bad_pixel_rate` | 总坏点率 |
| `random_bad_pixel_rate` | 随机坏点率 |
| `cluster_bad_pixel_rate` | 聚簇坏点率 |
| `row_col_defect_rate` | 行列缺陷率 |
| `response_nonuniformity` | 响应非均匀性 |
| `PRNU` | 光响应非均匀性 |
| `DSNU` | 暗信号非均匀性 |
| `FPN_index` | 固定图案噪声指标 |
| `stripe_noise_index` | 条纹噪声指标 |
| `image_quality_health` | 图像质量健康指标 |
| `physical_degradation_index` | 物理退化程度指标 |
| `health_index` | 统一健康指标，当前与 `image_quality_health` 对齐 |
| `binary_label` | 二分类标签，0 表示 normal，1 表示 degraded |
| `binary_label_name` | 二分类标签名称，`normal` 或 `degraded` |
| `domain_label` | 领域故障标签 |

## 标签说明

- `binary_label` 用于故障二分类任务：`0 = normal`，`1 = degraded`。
- `fault_mode` 用于多模式退化识别。
- `health_index` 用于 HI 预测，数值越高表示健康状态越好。
- `physical_degradation_index` 用于描述物理退化程度，数值越高表示退化越严重。

## 在本项目中的使用

项目代码默认将 `image_quality_degradation_client_large.csv` 作为主要训练和测试数据。`image_quality_degradation_dense_single_unit.csv` 更适合用于训练后模型的外部验证、完整退化轨迹展示和预测效果可视化，不作为默认重新训练数据。

常用特征包括：

```text
MTF50, MTF_Nyquist, mtf_quality, defocus_index, low_pass_cutoff_ratio,
bad_pixel_rate, random_bad_pixel_rate, cluster_bad_pixel_rate,
row_col_defect_rate, response_nonuniformity, PRNU, DSNU,
FPN_index, stripe_noise_index
```

常用目标包括：

```text
health_index, binary_label, fault_mode
```
