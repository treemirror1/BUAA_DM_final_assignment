# Weather OT 时间序列预测

基于 weather.csv 的 10 分钟间隔气象指标，使用过去 2 小时（12 个时间点）的特征来预测下一时刻室外温度（OT）。

![预测示例](forecast_plot.png)

```mermaid
flowchart LR
    A[weather.csv] --> B[缺失值处理<br/>-9999 -> NaN + 插值]
    B --> C[滑动窗口<br/>12 时间点]
    C --> D[标准化]
    D --> E[HistGradientBoostingRegressor]
    E --> F[预测 OT]
    F --> G[评估: MAE / RMSE / R2]
```

## 目录结构

- `weather.csv`: 原始数据集
- `weather_forecast.py`: 训练 + 评估脚本
- `weather_visualize.py`: 可视化脚本（输出预测曲线图）

## 环境依赖

建议使用 Python 3.9+：

```bash
pip install numpy pandas scikit-learn matplotlib
```

如果使用 conda：

```bash
conda install -y numpy pandas scikit-learn matplotlib
```

## 快速开始

训练 + 评估（默认窗口 12、测试集 20%）：

```bash
python weather_forecast.py --max-iter 60
```

可视化（输出图片 `forecast_plot.png`）：

```bash
python weather_visualize.py --max-iter 60 --plot-len 500 --output forecast_plot.png
```

## 脚本说明

### 1) `weather_forecast.py`

功能：
- 读取 `weather.csv`
- 将 `-9999` 作为缺失值并进行线性插值
- 滑动窗口切分（12 个时间点）
- 特征标准化
- 训练模型并输出评估指标

使用算法：
- `HistGradientBoostingRegressor`（梯度提升树回归）

输出示例：
```
samples: 26188
features per sample: 240
MAE: 8.1539
RMSE: 12.3747
R2: 0.7002
```

参数说明（常用）：
- `--window`: 滑动窗口大小（默认 12）
- `--test-ratio`: 测试集比例（默认 0.2）
- `--max-iter`: 提升轮数
- `--max-depth`: 树深度
- `--learning-rate`: 学习率

### 2) `weather_visualize.py`

功能：
- 复用相同预处理与模型训练流程
- 在测试集上绘制“真实 OT vs 预测 OT”曲线
- 输出图片文件

参数说明（常用）：
- `--plot-len`: 绘图点数（默认 500）
- `--output`: 输出图片文件名

## 设计思路

1. 时序转监督：用过去 12 步（2 小时）构造特征，预测下一时刻 OT。
2. 标准化：训练集拟合标准化器，避免时序泄露。
3. 模型选择：梯度提升树可拟合非线性关系，训练速度快，适合作为强基线。
4. 评估指标：MAE、RMSE、R2，分别度量平均误差、平方误差与解释性。

## 常见问题

1) `ModuleNotFoundError: No module named 'numpy'`
- 说明依赖未安装，运行：
  - `pip install numpy pandas scikit-learn matplotlib`
  - 或 `conda install -y numpy pandas scikit-learn matplotlib`

2) 运行很慢或超时
- 尝试减小 `--max-iter` 或 `--max-depth`

3) 输出图为空或缺失
- 确认 `weather_visualize.py` 已运行并生成 `forecast_plot.png`
- 检查 `--plot-len` 是否过小或测试集为空

4) 指标看起来偏大
- 这是未调参的基线结果，可调参或更换模型比较

## 备注

如果需要更高精度，可以尝试：
- 增加特征工程（如风向周期编码）
- 引入 LSTM/Transformer 等时序模型
- 增加交叉验证或滚动验证
