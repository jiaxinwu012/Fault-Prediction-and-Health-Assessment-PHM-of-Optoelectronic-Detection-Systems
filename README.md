# 光电探测系统故障预测与健康状态评估

本项目实现了面向光电探测系统的故障预测与健康状态评估算法：一方面使用 ELM、SVR、LSTM 和 HSMM 对不同退化数据集进行故障类别识别、剩余寿命 RUL 预测和健康指标 HI 预测；另一方面使用 GMM 和 HSMM 对多子系统健康状态进行建模，并进一步得到系统级健康评估结果。


## 项目内容

### 故障预测

故障预测部分位于 `src/prediction/`，主要完成三类任务：

- RUL prediction：预测设备或部件距离失效还剩余的寿命；
- HI prediction：预测健康指标 Health Indicator；
- fault classification：判断当前样本是否处于故障或退化状态。

当前包含 4 类预测算法：

| 算法参数 | 算法名称 | 说明 |
| --- | --- | --- |
| `elm` | Extreme Learning Machine | 基于特征映射的快速预测模型 |
| `svr` | Support Vector Regression / SVM | 基于核方法的回归与分类模型 |
| `lstm` | Long Short-Term Memory | 面向时间序列退化过程的深度学习模型 |
| `hsmm` | Hidden Semi-Markov Model | 显式考虑状态持续时间的退化状态模型 |

### 健康状态评估

健康评估部分位于 `src/assessment/`。这部分对应原始代码中的 GMM、`health_common` 以及 `HSMM_FD001.py` 相关逻辑，整理后统一称为 assessment。

当前包含 2 类健康评估算法：

| 算法参数 | 算法名称 | 说明 |
| --- | --- | --- |
| `gmm` | Gaussian Mixture Model | 对子系统健康状态进行聚类/概率建模，并融合为系统健康状态 |
| `hsmm` | Hidden Semi-Markov Model | 利用隐状态转移和状态持续时间描述健康退化过程 |

## 数据集

项目中已经将 5 个数据集复制到 `dataset/` 下，运行代码时默认从该目录读取数据。

| 数据集参数 | 含义 |
| --- | --- |
| `sifuqi` | 伺服控制精度退化数据 |
| `zhilengji` | 制冷机性能退化数据 |
| `sensitivity` | 光电探测灵敏度下降数据 |
| `image_quality` | 光电成像质量退化数据 |
| `cmapss` | C-MAPSS 航空发动机退化公开数据 |

其中 `sifuqi`、`zhilengji`、`sensitivity` 和 `image_quality` 是本项目主要关注的 4 个光电探测相关退化数据集。`cmapss` 保留为公开数据集对照。

对于 `sensitivity` 和 `image_quality`，目录中还包含 dense single-unit 数据。当前代码主要将 dense 数据作为训练后模型的外部验证或展示数据使用，而不是默认在 dense 数据上重新训练模型。

更完整的数据规模、文件结构和字段说明见 [DATASET_STRUCTURE.md](DATASET_STRUCTURE.md)。

## 目录结构

```text
phm_fault_health_benchmark/
├── configs/                 # 配置说明与后续扩展配置
├── dataset/                 # 5 个数据集的本地副本
│   ├── sifuqi/
│   ├── zhilengji/
│   ├── sensitivity/
│   ├── image_quality/
│   └── cmapss/
├── results/                 # 统一实验输出目录
│   ├── prediction/
│   ├── assessment/
│   └── logs/
├── scripts/
│   ├── run.py               # 统一运行入口
│   └── test_all.py          # 快速检查和完整测试脚本
├── src/
│   ├── config.py            # 公共路径、数据集名和算法名
│   ├── prediction/          # ELM、SVR、LSTM、HSMM 预测代码
│   └── assessment/          # GMM、HSMM 健康评估代码
├── requirements.txt
└── README.md
```

整理后的代码尽量使用相对路径：数据从 `dataset/` 读取，结果写入 `results/`，公共路径和算法映射集中在 `src/config.py` 中。这样整个文件夹可以作为一个独立项目放到 GitHub，也方便在其他电脑上重新配置环境后运行。

## 环境配置

建议使用 Conda 创建独立环境，例如：

```powershell
conda create -n phm python=3.11
conda activate phm
pip install -r requirements.txt
```

当前主要依赖写在 `requirements.txt` 中：

```text
numpy
pandas
matplotlib
scikit-learn
tensorflow
```

Windows 下如果遇到中文路径或控制台输出乱码，可以在运行前设置：

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUTF8='1'
```

运行 GMM 时如果出现 sklearn 关于 KMeans 和 MKL 的 warning，一般不是代码错误。可以设置：

```powershell
$env:OMP_NUM_THREADS='1'
```

## 运行入口

项目没有使用额外的包管理式 CLI，所有实验从 `scripts/run.py` 进入。

查看支持的算法和数据集：

```powershell
python scripts\run.py list
```

运行一个预测实验：

```powershell
python scripts\run.py prediction --algorithm elm --dataset sifuqi
```

运行 4 个预测算法在 4 个光电探测数据集上的实验：

```powershell
python scripts\run.py prediction --algorithm all --dataset all
```

运行健康状态评估：

```powershell
python scripts\run.py assessment --algorithm all
```

汇总已有实验指标：

```powershell
python scripts\run.py summarize --kind all
```

如果只是想检查项目结构、数据目录和入口脚本是否正常，可以运行：

```powershell
python scripts\test_all.py
```

## 运行参数

### prediction 参数

```text
python scripts\run.py prediction [参数]
```

| 参数 | 可选值 | 说明 |
| --- | --- | --- |
| `--algorithm` | `elm` / `svr` / `lstm` / `hsmm` / `all` | 选择预测算法 |
| `--dataset` | `sifuqi` / `zhilengji` / `sensitivity` / `image_quality` / `cmapss` / `all` | 选择数据集 |
| `--split` | `random` / `temporal` | 数据划分方式，默认 `random` |
| `--include-cmapss` | 无取值 | 当 `--dataset all` 时，额外包含 C-MAPSS |
| `--proposed-features-only` | 无取值 | 只使用代码中定义的 proposed features |
| `--sequence-length` | 整数 | LSTM 和 HSMM 的序列窗口长度 |
| `--epochs` | 整数 | LSTM 训练轮数 |
| `--states` | 整数 | HSMM 隐状态数量 |

说明：`--dataset all` 默认只运行 4 个光电探测相关数据集，不包含 C-MAPSS。如果希望一起运行 C-MAPSS，需要显式加上 `--include-cmapss`。

### assessment 参数

```text
python scripts\run.py assessment [参数]
```

| 参数 | 可选值 | 说明 |
| --- | --- | --- |
| `--algorithm` | `gmm` / `hsmm` / `all` | 选择健康评估算法，默认 `all` |

### summarize 参数

```text
python scripts\run.py summarize [参数]
```

| 参数 | 可选值 | 说明 |
| --- | --- | --- |
| `--kind` | `prediction` / `assessment` / `all` | 选择汇总哪类结果 |
| `--output` | 文件路径 | 指定汇总 CSV 的保存位置 |

## 结果保存

所有新运行的实验结果都会保存到项目内的 `results/` 下。

```text
results/prediction/elm_results/
results/prediction/svr_results/
results/prediction/lstm_results/
results/prediction/hsmm_results/
results/assessment/gmm_results/
results/assessment/hsmm_results/
```

每次运行会创建一个带时间戳的文件夹，例如：

```text
results/prediction/elm_results/ELM_sensitivity_20260529_2106/
results/assessment/gmm_results/GMM_health_20260529_2126/
```

预测实验一般会保存指标表、预测结果表、实验 summary 和可视化图；健康评估实验一般会保存子系统指标、系统级指标和对应诊断结果。健康评估的可视化同时输出 G（退化程度，范围 0→1 上升）和 HI（健康指数，范围 100→0 下降）两类曲线图，其中 HI = 100 × (1 − G)。汇总后的指标表默认保存为：

```text
results/summary_metrics.csv
```
