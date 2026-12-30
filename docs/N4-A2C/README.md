# EviRet N4-A2C 实验指南

本实验检验修正未来损伤速率和尺度后，逐器件的系统偏差能否减小。主要看五组测试集的 **`abs_bias_h_mean`**，再结合校准后 PICP80、MPIW80 和区间评分判断区间质量。只有覆盖率都接近 80% 时，较窄的区间才有可比性。保留每组覆盖率，避免五组平均掩盖个别划分的欠覆盖。

[独立入口](../../src/run_n4_a2c.py) 将 [寿命分支配置](../../configs/n4_a2c.json) 叠加到 `configs/seed_<编号>.json`。完整模型写入 `runs/N4-A2C/`，速率消融写入 `runs/N4-A2C-rate/`。训练只读取本项目的配置、数据和权重。旧版 [N4-A2B](../N4-A2B/README.md) 和 N4-A1 可继续用各自的入口运行。

## 环境与手动迁移

**换机器时请手动复制仓库根目录的 `data/` 和 `weights/`，保留相对路径。** Git 忽略这两个目录。单跑 42 需要以下三项，五组实验按 42、44、45、46、47 分别准备。

| 路径 | 内容 |
| --- | --- |
| `data/seed_42/` | `device_split.json` 和全部 `*_hi_prior.npz`，含两只独立校准器件 |
| `weights/seed_42.pt` | 同一划分的 N3-A3 归档，用于 A0 与冻结的四通道轨迹主干 |
| `weights/seed_42_time.pt` | 与特征导出 ID 匹配的时间适配器 |

同步 `src/`、`configs/`、`tests/` 和 `pyproject.toml`。使用 Python 3.10+ 与 PyTorch 2.6+，以下命令在仓库根目录用 PowerShell 执行。CPU 环境可将 `--device cuda:0` 改为 `--device cpu`。

```powershell
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

## 运行

### 单轮冒烟

全窗口冒烟会跑一轮训练，恢复该轮权重，完成独立校准并分别生成 val 和 test 图表。结果位于 `runs/N4-A2C/smoke/seed_42/`，不参与正式汇总。只做快速连通性检查时可把 `--smoke all` 改成 `--smoke`，训练器件取首尾窗口，其余器件取最早两个连续窗口。快速模式可能没有晚期样本。

```powershell
python src/run_n4_a2c.py --seed 42 --device cuda:0 --smoke all
```

### 单组正式训练与消融

默认在第 1 轮、每 10 轮和最后一轮（含早停）打印训练进度。`--log-every 5` 可改为每 5 轮，`--log-every 0` 关闭轮次打印。`training.json` 始终保留每轮指标。

以下两条命令分别启动完整模型与 A2C-rate。消融冻结第二个读出头并固定 $c_t=0$，其余训练和校准流程相同。

```powershell
python src/run_n4_a2c.py --seed 42 --device cuda:0
python src/run_n4_a2c.py --seed 42 --device cuda:0 --rate-only
```

### 五组正式训练

按需选择以下两个代码块。若单组已完成，从对应循环中移除已跑的编号。入口拒绝覆盖非空的 seed 目录。需要另存时，训练、汇总和重绘均传入同一个 `--output-root 路径`，两种模型使用不同路径。

完整模型

```powershell
& {
    foreach ($seed in 42, 44, 45, 46, 47) {
        python src/run_n4_a2c.py --seed $seed --device cuda:0
        if ($LASTEXITCODE -ne 0) { throw "A2C seed $seed failed" }
    }
    python src/run_n4_a2c.py --summarize
}
```

速率消融

```powershell
& {
    foreach ($seed in 42, 44, 45, 46, 47) {
        python src/run_n4_a2c.py --seed $seed --device cuda:0 --rate-only
        if ($LASTEXITCODE -ne 0) { throw "A2C-rate seed $seed failed" }
    }
    python src/run_n4_a2c.py --summarize --rate-only
}
```

### 单独汇总与只读对比

五组正式结果齐全后可重复汇总。前两条分别汇总完整模型与消融，第三条在完整模型汇总中加入旧 A2B。消融对比也可同时传入 `--rate-only` 和 `--a2b-root`。

```powershell
python src/run_n4_a2c.py --summarize
python src/run_n4_a2c.py --summarize --rate-only
python src/run_n4_a2c.py --summarize --a2b-root runs/N4-A2B
```

程序逐组检查模型、配置和划分编号。指定旧目录时，额外核对器件划分、特征导出 ID、器件名单、逐窗口锚点索引与时间、标签、删失标记和轨迹均值，并从旧预测重算 Bias 与区间指标。只在 A2C 对应的输出根目录写入 `{val,test}/per_seed.csv` 和 `{val,test}/summary.csv`。

### 从已保存的预测重绘

保留原 `data/seed_42/`、运行目录的 `config.json`、`training.json`、`A0/split_info.json` 和两套预测 NPZ。重绘只更新图片和 `trajectory_horizons.csv`，无需权重和 GPU，也不会重新拟合 CQR。分别使用以下命令重绘正式模型、消融和全窗口冒烟。

```powershell
python src/run_n4_a2c.py --seed 42 --plot-only
python src/run_n4_a2c.py --seed 42 --rate-only --plot-only
python src/run_n4_a2c.py --seed 42 --smoke all --plot-only
```

## 分布与训练

| 模型 | 寿命预测 |
| --- | --- |
| A0 | 归档 N3-A3 的原始寿命分支 |
| A1-S | BFRE 后验与融合局部速率后的条件 Gamma 时钟 |
| A2C | 在 A1-S 上用两个零初始化读出头修正未来损伤速率与尺度 |
| A2C-rate | 只修正未来损伤速率 |

所有模型共用冻结的轨迹主干和时间适配器。训练时逐一留出预测器件，用其余训练器件拟合统计参数。验证、校准、测试统一使用全训练集拟合。每个锚点仅使用截至当时的观测。双路门控和共享因果 Retention 根据 Von、VF、Vth、Rth 历史输出 $a_t,c_t$。两项失效判据 Von、Rth 和全部 Gauss–Hermite 节点共用一对修正量，预测期内保持固定。

[Gamma 时钟](../../src/retention_moe/statistics/gamma_clock.py) 先融合局部速率，再对未来增量使用

$$
M_k^*(r,b)=e^{a_t}M_k(r,b),\qquad
\theta_k^*=e^{c_t}\theta_k,\qquad
\Delta D_k(r)\mid b\sim\operatorname{Gamma}
\left(\mathrm{shape}=M_k^*/\theta_k^*,\ \mathrm{scale}=\theta_k^*\right).
$$

增长系数、阈值余量和 BFRE 后验保持原值。固定 $c_t$ 时，增大 $a_t$ 会加快损伤累积。固定 $a_t$ 时，改变 $c_t$ 会改变损伤方差 $M_k^*\theta_k^*$，RUL 均值也可变化。给定个体效应后先将两项未越阈概率相乘，再按原权重求积。直接从修正分布计算全部寿命输出，无 Beta 混合或幂时间变换。

[评分与梯度](../../src/retention_moe/models/shared/gamma_process.py) 使用双精度计算。事件似然用标签时刻的生存函数对时间求负导数，右删失用该时刻的生存概率。CRPS 在分段线性 CDF 上按标签拆分后精确积分，删失仅积到删失时刻。积分网格末端剩余概率须不超过 $10^{-9}$。反向传播用步长 $10^{-4}$ 分别扰动两个对数乘数，计算 CDF 和连续似然的中心差分。PyTorch 对 CRPS 积分和网络求导。[单元测试](../../tests/test_n4_a2c.py) 使用独立的条件生存公式、不同差分步长与 Simpson 积分核对两路梯度。

寿命分支默认 128 维、4 头、2 层，FFN 维度 256。优化目标为器件等权的 `NLL + CRPS / 100 + 0.01 × 平均门值 + correction_l2 × (a² + c²)`。`correction_l2` 默认为 0.01。AdamW 学习率为 0.0003，批量为 8，最多 100 轮。验证目标连续 15 轮未改善时早停，恢复验证目标最低的权重。

## 校准与读表

每次运行中，A0、A1-S 和本次训练模型各在两只独立校准器件上拟合一次窗口级 CQR。合并有效窗口的 $\max(Q_{10}-y,y-Q_{90})$，升序取第 $\lceil0.8(n+1)\rceil$ 项并与 0 取较大值，得到扩展量 $d$。同一模型的 val/test 共用 $[\max(0,Q_{10}-d), Q_{90}+d]$。校准只改区间端点，原始均值、分位数、CDF、PIT 和评分所用的分布均保留。

正式结果位于相应根目录下的 `seed_<编号>/`。

| 路径 | 用途 |
| --- | --- |
| `config.json`、`command.txt`、`A0/`、`cache/` | 运行配置、命令、划分、拟合器件清单、因果特征、条件参数和积分网格 |
| `lifetime.pt`、`training.json`、`training_curves.png` | 最佳权重、各轮损失分项和训练曲线 |
| `calibration/`、`interval_calibration.json` | 校准预测、有效窗口数、秩及各模型的 `rul_offset_h` |
| `{val,test}/*.npz` | 逐锚点预测和评分，含原始与校准端点。训练模型的 `a`、`c` 对应 $a_t,c_t$，校准预测也保留这两列 |
| `{val,test}/devices.csv`、`comparison.csv` | 逐器件指标和该划分的器件等权均值 |
| `{val,test}/trajectory_horizons.csv`、`figures/` | 各器件、预测步和通道的轨迹评分，轨迹总览与扇形图，RUL 区间叠图、散点图、存活与失效曲线及 PIT 图 |

对每只器件，在已知真实 RUL 的锚点上求预测均值减真实值的平均数，记为 `bias_h`。正值表示高估。该器件的 `abs_bias_h` 为这个平均数的绝对值。组内先对各器件的 `abs_bias_h` 等权平均，组间再计算五组均值和样本标准差（分母为 4）。例如两只器件的 Bias 分别为 +30 h 和 −30 h，组内绝对偏差为 30 h，带符号的平均偏差为 0 h。

在 `summary.csv` 中对照 `abs_bias_h_mean`、`abs_bias_h_std` 及 MAE、Late MAE、CRPS。区间列 `picp80_*` 为覆盖比例，`mpiw80_*_h` 为平均宽度，`interval_score80_*_h` 为平均区间评分，分别保留 `raw` 和 `calibrated`。单窗区间评分等于宽度加上真实值到闭区间的距离乘以 10，越小越好。两只校准器件和重叠窗口下的经验覆盖率可能偏离 80%，应同时查看 `per_seed.csv` 与逐器件结果。
