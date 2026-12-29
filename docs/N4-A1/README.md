# EviRet N4-A1 运行指南

在 EviRet 仓库根目录执行。正式训练以 [configs/n4_a1.json](../../configs/n4_a1.json) 为寿命分支配置，叠加对应的 `configs/seed_*.json`。原 N3-A3 仍使用 `src/run.py`。

## 训练主机准备

**启动前请手动迁移仓库根目录的 `data/` 和 `weights/`，并保持相对路径不变。** 五组共需 70 个特征与划分文件、10 个权重文件，合计约 1.13 GiB。Git 已忽略这些文件，仅同步代码无法启动训练。

例如只跑 seed 42 时，可以只迁移以下三项。训练主机若已有同一批 N3-A3 归档，可以直接复用。

| 路径 | 在 N4-A1 中的用途 |
| --- | --- |
| `data/seed_42/` | 原始观测、掩码、基线、CPAKF 轨迹特征、标签和器件划分 |
| `weights/seed_42.pt` | 已训练的 N3-A3 网络。A0 用完整网络做对照，A1-S 和 A1 复用其中冻结的轨迹嵌入、Retention 编解码器和高斯头 |
| `weights/seed_42_time.pt` | 同一划分的时间索引适配器，融合轨迹均值并保留原方差 |

新寿命分支的门控、嵌入、共享 Retention 和输出层按 `train_seed` 重新初始化，统计参数由本次训练器件拟合。旧版寿命头只参与 A0 对照。完整入口会在训练前加载归档并核对器件划分和特征导出 ID。请按划分编号选择权重，即使多个划分的初始化种子相同，也不能混用。

- 同步完整的 `src/`、`configs/` 和 `pyproject.toml`，尤其是 `src/retention_moe/data/` 下的 Python 文件。旧版 Git 忽略规则曾排除该目录。
- 另行复制每个划分的 `data/seed_<编号>/device_split.json`、全部 `*_hi_prior.npz`、`weights/seed_<编号>.pt` 和 `weights/seed_<编号>_time.pt`。训练和对比直接读取现有特征包中的观测与 CPAKF 导出。原 `datasets/` 和 `reference/` 仅在追溯原始数据或做旧版归档核对时需要。
- 使用 Python 3.10+，按训练主机 CUDA 环境安装 PyTorch 2.6+。本地通过测试的组合为 Python 3.10.17、PyTorch 2.7.1+cu118、NumPy 2.2.6、SciPy 1.15.3。建议在独立环境中运行。

```powershell
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

本机 CUDA 测试使用已有的 `conda activate lotus` 环境。Windows 上的 N4 入口默认在本次进程内设置 `MKL_THREADING_LAYER=SEQUENTIAL`，避免 NumPy MKL 和 PyTorch 重复加载 OpenMP。已设置的环境变量优先。其他入口遇到 OpenMP Error #15 时可在当前 PowerShell 会话设置 `$env:MKL_THREADING_LAYER = "SEQUENTIAL"`。

## 测试

```powershell
python -m unittest discover -s tests -v
python src/run_n4_a1.py --seed 42 --device cuda:0 --smoke
```

`--smoke` 每器件两个窗口，训练用首尾窗口，验证和测试用最早两个连续窗口以保持 A0 的递推顺序。早期窗口没有晚期标签时，Late MAE 留空。以下命令用相同划分跑完整窗口的一轮，可单独使用。

```powershell
python src/run_n4_a1.py --seed 42 --device cuda:0 --smoke all --output-root runs/N4-A1-window-check
```

两种测试都只跑一轮，保留原始窗口、步距和网络宽度，输出至对应输出根目录的 `smoke/seed_42/`，不参与正式汇总。CPU 运行时将 `--device cuda:0` 换为 `--device cpu`。两种模式都检查折外器件隔离、预测锚点一致性、轨迹均值与对数方差、分布边界及有限性。

## 正式训练与对比

先运行 42、44，确认训练日志和验证指标稳定后固定配置。

```powershell
python src/run_n4_a1.py --seed 42 --device cuda:0
python src/run_n4_a1.py --seed 44 --device cuda:0
```

再运行其余划分和汇总。

```powershell
python src/run_n4_a1.py --seed 45 --device cuda:0
python src/run_n4_a1.py --seed 46 --device cuda:0
python src/run_n4_a1.py --seed 47 --device cuda:0
python src/run_n4_a1.py --summarize
```

### 用 PowerShell 一次执行五组

Python 入口每次接收一个划分。配置已固定、五个正式输出目录均为空时，可在仓库根目录执行下面整段命令，按顺序运行五组。任一组失败即停止，全部成功后汇总测试集。已单独跑过 42 和 44 时，把循环列表改为 `45, 46, 47`。

```powershell
& {
    foreach ($seed in 42, 44, 45, 46, 47) {
        python src/run_n4_a1.py --seed $seed --device cuda:0
        if ($LASTEXITCODE -ne 0) { throw "Seed $seed failed" }
    }
    python src/run_n4_a1.py --summarize
}
```

每条命令都可加 `--output-root 路径`。默认根目录是 `runs/N4-A1/`。目标 seed 目录非空时会拒绝覆盖。若改动配置，请在新目录重跑受影响的划分，汇总时指向同一组配置对应的输出根目录。汇总需五份正式测试表，且会核对 N4 配置。

划分编号与初始化种子分别从 `seed` 和 `train_seed` 读取。每个划分在同一批锚点上计算未后校准的 A0（原 N3-A3）、A1-S（仅统计寿命基准）和 A1（完整模型）。校准器件不参与训练、早停和评估。

## 输出和检查

每轮在验证集计算损失、NLL、CRPS 和平均门值。恢复最佳权重后，分别在 `val/` 和 `test/` 输出 A0、A1-S、A1 的完整寿命统计及预测。两套评估完成后自动生成 300 dpi PNG 和轨迹误差表，绘图时间不计入推理耗时。五组 `--summarize` 只读取测试集表格。

每个正式划分写入 `runs/N4-A1/seed_<编号>/`。

| 文件或目录 | 内容 |
| --- | --- |
| `config.json`、`command.txt`、`A0/` | N4 与原始配置、复现命令、原始划分及特征导出 ID |
| `cache/fit_without_*.json`、`cache/fit_full.json` | 留一器件及全训练集的 BFRE、Gamma 参数和拟合器件清单 |
| `cache/grid.npz`、`cache/{train,val,test}/*.npz` | 小时网格、锚点、逐通道特征、基准 CDF、基准似然、PIT 和 CRPS 积分矩阵 |
| `training.json`、`lifetime.pt` | 每轮损失分项、最佳轮次与寿命网络权重。轨迹继续引用 `weights/` 中原权重和适配器 |
| `val/`、`test/` | 每器件每方案的预测 NPZ，以及 `devices.csv` 和 `comparison.csv` |
| `training_curves.png` | 训练和验证的总目标、NLL、CRPS、平均门值与选中轮次 |
| `{val,test}/figures/{A0,A1-S,A1}/` | 逐器件 RUL 均值与原始 80% 区间、散点图、存活概率和失效 CDF。可靠性曲线统一从相同的时间格端点插值展示 |
| `{val,test}/figures/pit_calibration.png` | 三种方案的 PIT 直方图和经验校准曲线，器件等权，虚线表示理想校准 |
| `{val,test}/figures/{device_forecasts,anchor_fan_charts}/` | 共享四通道轨迹在最后一个预测步的总览及早、中、晚锚点的预测扇形图，含实测值与原始 95% 高斯区间 |
| `{val,test}/trajectory_horizons.csv` | 逐器件、预测步和通道的有效观测数、归一化 RMSE、基线误差、Gaussian CRPS、去常数项 NLL、95% 覆盖率及宽度。仅计真实观测 |

### 从已有预测重绘

保留该划分的 `data/seed_<编号>/`、结果目录中的 `config.json`、`training.json`、`A0/split_info.json` 和 `val/`、`test/` 下的预测 NPZ。重绘会核对数据来源，只更新图和轨迹误差表，无需 `weights/`、`lifetime.pt` 或 GPU。

```powershell
python src/run_n4_a1.py --seed 42 --plot-only
```

重绘冒烟结果时加 `--smoke`。使用自定义输出根目录时加上原来的 `--output-root 路径`。

### 统计口径

汇总在输出根目录生成 `per_seed.csv` 和 `summary.csv`。先在每个器件内计算，再按器件等权平均，最后按五组计算均值和样本标准差。时间、RUL、MAE、区间宽度和 CRPS 以小时计。Late MAE 取真实寿命最后 20% 的锚点。IBS 沿用 A0 的可评分时间格，默认 20 至 1280 h，每 20 h 一格。PIT 同时保存逐锚点数值、均值、标准差及十个等宽区间的频率。80% 区间由 0.1 和 0.9 分位数给出。

参数量包括冻结轨迹、时间适配器和各方案使用的寿命参数，A1-S 和 A1 另计全训练集统计参数。`trainable` 仅统计本轮训练更新的参数。耗时为同步计时后每器件每锚点的平均毫秒数。A1-S、A1 均计入共享轨迹前向和分摊的 BFRE、Gamma 计算，另计各自的分布输出和神经计算，不计磁盘读写、统计拟合和评分。批处理均摊耗时与单次在线响应时间有区别。

## N4-A1 的实现约定

- 四路轨迹复用原 CPAKF 趋势、独立 Retention 编解码器、高斯头和时间索引适配器。适配器只改均值。寿命不读取 CFP、HI、旧阈值外推或动态 EOL 状态。
- `candidates` 默认 Von、VF、Vth、Rth。`failure_criteria` 按现有数据的失效定义取 Von 和 Rth，依次采用划分清单中的 5% 和 20% 阈值。沿用归档的首次失效标签。单点噪声越阈不会重写标签。两份清单分开配置，神经门控只影响候选输入。
- 在健康基线可用后，以真实观测拟合器件三次曲线，在共同时间网格上做秩一分解。用标准正态个体先验和逐通道噪声更新后验。缺测不增加后验精度。斜率按实际小时用过去 48、192 h 的观测最小二乘估计，送入网络前乘以各自窗口长度。
- 用拟合器件的 24 h 分块中位数拟合指数退化时钟，利用损伤增量残差估计 Gamma 尺度。阈值余量取 48 h 局部线性趋势与条件群体曲线的加权估计，存活锚点的最小余量为归一化阈值的 1%。局部斜率修正时钟速率，随缺测逐渐退回条件群体曲线。各判据条件生存率先相乘，再用 12 点 Gauss–Hermite 求积。
- 训练器件逐一留出拟合统计参数，验证和测试共用全训练集拟合。用同一套 128 维、4 头、2 层、FFN 256 的因果 Retention 处理两路门控与 Base/Full 历史，相对时间编码沿用原配置。两输出层置零初始化，任一路在全部历史上无激活时该路输出保持零。
- 按器件等权优化 `NLL + CRPS / 100 + 0.01 × 平均门值`。完整 NLL 包括基准密度和 Beta 混合导数，基准密度由事件时刻附近的生存率差分计算。CDF 网格在零附近加密，常规间隔 2 h，尾部延伸到 20000 h 并检查剩余概率。CRPS 对分段线性 CDF 积分，在标签时刻拆分区间。AdamW 学习率 3e-4，批量 8，梯度范数上限 1，最多 100 轮，以验证目标最小值选择权重，耐心 15 轮。
