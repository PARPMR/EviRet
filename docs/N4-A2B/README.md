# EviRet N4-A2B 运行指南

从仓库根目录运行 [独立入口](../../src/run_n4_a2b.py)。[寿命分支配置](../../configs/n4_a2b.json) 叠加到对应的 `configs/seed_<编号>.json`。完整模型默认写入 `runs/N4-A2B/`，均值消融写入 `runs/N4-A2B-mu/`。[N4-A1](../N4-A1/README.md) 和 N3-A3 仍用原有入口及输出目录。训练无需任何旧 `runs/`。

## 迁移与环境

**训练前请手动迁移仓库根目录的 `data/` 和 `weights/`，保留相对路径。** 这两个目录由 Git 忽略。五组需要 42、44、45、46、47 各自的特征、划分、主干权重和时间适配器。只跑 seed 42 时，复制下表三项即可。

| 路径 | 用途 |
| --- | --- |
| `data/seed_42/` | `device_split.json` 及全部 `*_hi_prior.npz`，包括独立校准器件 |
| `weights/seed_42.pt` | 同一划分的 N3-A3 网络，用于 A0 和冻结的四通道轨迹预测 |
| `weights/seed_42_time.pt` | 匹配的时间索引适配器，修正轨迹均值并保留原方差 |

同步完整的 `src/`、`configs/`、`tests/` 和 `pyproject.toml`。按划分编号选择归档，入口会核对器件清单和特征导出 ID。`train_seed` 只控制初始化与训练顺序。使用 Python 3.10+、PyTorch 2.6+ 和适配训练主机的 CUDA 环境。以下为 PowerShell 命令，CPU 运行时把 `--device cuda:0` 改成 `--device cpu`。

```powershell
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

## 单轮冒烟

建议用 seed 42 的全窗口单轮检查校准样本、晚期指标和完整曲线。

```powershell
python src/run_n4_a2b.py --seed 42 --device cuda:0 --smoke all
```

快速检查可改用下列命令。训练器件取首尾两个窗口，其他器件取最早两个连续窗口，以保持 A0 递推顺序。没有晚期锚点时 Late MAE 留空。两种模式均只跑一轮，冒烟目录不参与正式汇总。

```powershell
python src/run_n4_a2b.py --seed 42 --device cuda:0 --smoke --output-root runs/N4-A2B-quick
```

## 正式训练

### 分阶段配置

CFP-HI、轨迹分支和寿命分支可以分别设置网络容量与训练超参数。当前 A2B 入口仅训练寿命分支。

| 模块 | 参数在哪里设置 | A2B 如何使用 |
| --- | --- | --- |
| CFP-HI | 上游特征生成阶段的 [TrainableHIPriorNet 和 train_hi_net](../../src/retention_moe/cfp_hi/features.py)，可单独设置 `hidden_dim` 等参数 | 读取已导出的特征包。调整上游网络后需要重新导出特征，并使用与新导出 ID 匹配的轨迹权重和时间适配器 |
| 轨迹分支 | `configs/seed_<编号>.json`，当前为 512 维、8 头、编码器和解码器各 2 层、FFN 1024 | 加载并冻结 N3-A3 主干及时间适配器。改变网络结构时需先训练匹配的主干并重新拟合适配器 |
| 寿命分支 | [configs/n4_a2b.json](../../configs/n4_a2b.json)，当前为 128 维、4 头、2 层、FFN 256 | 独立设置网络宽度、层数、学习率、批量和早停等参数，可复用已有特征及冻结权重 |

寿命分支未显式指定的 `dropout`、`weight_decay` 等参数沿用对应 seed 配置。需要单独调节时，在 `n4_a2b.json` 中增加同名字段即可。比较寿命分支容量时可保持上游归档和器件划分不变，分别用不同的 `--output-root` 保存各组结果。

### 单组与五组命令

单组训练和 A2B-μ 消融可以分别运行。`--mean-only` 将 `c` 固定为零，保留均值修正与独立校准。两次运行各自恢复验证损失最低的权重，随后自动生成 `val/` 和 `test/` 的表格与图片。

```powershell
python src/run_n4_a2b.py --seed 42 --device cuda:0
python src/run_n4_a2b.py --seed 42 --device cuda:0 --mean-only
```

一次运行五组并汇总时使用下列命令。若已单独运行 42，从循环中去掉 42。入口拒绝覆盖非空的 seed 目录。更改配置后可用 `--output-root 路径` 选择新目录，并在汇总和重绘时使用同一路径。

```powershell
& {
    foreach ($seed in 42, 44, 45, 46, 47) {
        python src/run_n4_a2b.py --seed $seed --device cuda:0
        if ($LASTEXITCODE -ne 0) { throw "Seed $seed failed" }
    }
    python src/run_n4_a2b.py --summarize
}
```

五组均值消融可在上述训练和汇总命令中都加上 `--mean-only`。

## 汇总与重绘

五组正式结果齐全后可单独汇总。程序检查 seed、模型和配置，在输出根目录下的 `val/` 和 `test/` 分别写入 `per_seed.csv` 和 `summary.csv`。先对每个器件的指标等权平均，再对五组等权求均值和样本标准差。

```powershell
python src/run_n4_a2b.py --summarize
```

如已保存 A1 的五组原始结果，可选用下列命令把 A1 加入汇总。程序读取旧目录的 `A0/split_info.json`、两套 `devices.csv` 和 A1 预测 NPZ，逐组核对器件划分、导出 ID、锚点、标签和轨迹均值。旧 A1 仅列原始指标，校准列留空。旧目录不会被写入。

```powershell
python src/run_n4_a2b.py --summarize --a1-root runs/N4-A1
```

从预测重绘正式结果或全窗口冒烟结果时，分别使用下列命令。保留对应 `data/seed_42/` 及运行目录的 `config.json`、`training.json`、`A0/split_info.json` 和两套预测 NPZ。重绘只更新图片和 `trajectory_horizons.csv`，无需模型权重或 GPU，也不会重新拟合 CQR。

```powershell
python src/run_n4_a2b.py --seed 42 --plot-only
python src/run_n4_a2b.py --seed 42 --smoke all --plot-only
```

## 分布、损失与校准

- A0 沿用归档的 N3-A3。A1-S 仅用 BFRE 和 Gamma 过程。A2B 复用 A1 的双路门控和共享因果 Retention，两个读出头零初始化。训练器件逐一留出拟合统计模型，校准、验证和测试均用全训练集拟合的参数。每个锚点仅使用当时可见的观测。
- 令 $Z=R_0/\mu_0$、$p=e^c$，输出 $R_\theta=\mu_0e^a Z^p/E_0[Z^p]$。用基准 CDF 每格的概率质量，在格内按线性 CDF 积分幂矩，归一化矩参与反向传播。均值为 $\mu_0e^a$，改变 $c$ 只调节分布形状。分位数正向变换，固定小时端点的 CDF 通过逆变换求值。
- 对标签 $y$ 计算逆变换 $x$。事件对数似然为 $\log f_0(x)+\log x-\log y-c$，右删失用 $\log S_0(x)$。沿用 Gamma 过程的连续似然，对对数时间用中心差分求导。CRPS 在变换后的时间轴上按标签拆分积分，右删失仅积到删失时刻。A2B 无需 Beta 混合评分缓存。
- 每器件等权优化 `NLL + CRPS / 100 + 0.01 × 平均门值 + correction_l2 × (a² + c²)`。`correction_l2` 默认 0.01，设为 0 即关闭。默认最多 100 轮，验证目标连续 15 轮未改善则早停。
- 恢复最佳权重后，A0、A1-S 和本次训练模型各自在两只独立校准器件上拟合一次[窗口级 CQR](../../src/retention_moe/analysis/interval_calibration.py)。把有效窗口的 `max(Q10 − y, y − Q90)` 升序排列，取第 `ceil(0.8 × (n + 1))` 项与 0 的较大值作为扩展量 $d$。同一模型对验证和测试统一使用 $[\max(0,Q10-d),Q90+d]$。验证和测试标签不参与拟合。CQR 只改区间端点，原始均值、分位数、CDF、PIT 和 CRPS 均保留。

## 输出与指标

正式结果位于 `runs/N4-A2B/seed_<编号>/`。冒烟结果位于输出根目录的 `smoke/seed_<编号>/`。

| 文件或目录 | 内容 |
| --- | --- |
| `config.json`、`command.txt`、`A0/` | 实际配置、命令、原始划分和特征导出 ID |
| `cache/` | 留一器件和全训练集的拟合清单、时间网格、锚点、因果特征、基准 CDF 和条件 Gamma 参数 |
| `training.json`、`lifetime.pt`、`training_curves.png` | 损失分项、最佳轮次、寿命权重和训练曲线 |
| `calibration/`、`interval_calibration.json` | 逐器件校准窗口、模型分位数、有效窗口数、秩和各模型的扩展量 `rul_offset_h` |
| `{val,test}/*.npz` | 各器件、各模型的预测、评分及 `rul_interval_raw`、`rul_interval_calibrated` |
| `{val,test}/devices.csv`、`{val,test}/comparison.csv` | 逐器件结果和各模型的器件等权汇总 |
| `{val,test}/trajectory_horizons.csv` | 逐器件、预测步和通道的实测轨迹误差与高斯评分 |
| `{val,test}/figures/` | 逐器件原始与 CQR 区间叠图、散点图、存活与失效曲线、PIT 图、四通道轨迹总览和扇形图 |

轨迹 `trajectory_rmse` 和 `trajectory_mae` 在每器件内合并所有窗口、预测步和四通道的有效实测位置，以归一化单位计算。RUL `bias_h` 为预测均值减真实值，正值表示高估剩余寿命。`mae_h`、`rmse_h`、`late_mae_h`、`crps_h` 以小时计，晚期取失效前最后 20% 的寿命。各器件偏差可能相互抵消，判断系统偏差时请同时查看 `devices.csv`。

`picp80_*` 为闭区间覆盖比例，`mpiw80_*_h` 为平均宽度，`interval_score80_*_h` 为平均区间评分。`raw` 和 `calibrated` 分别对应原始与校准端点。单窗评分等于宽度加上真实值到区间的距离乘以 10。重叠窗口的经验覆盖率应结合区间宽度和逐器件结果解读。
