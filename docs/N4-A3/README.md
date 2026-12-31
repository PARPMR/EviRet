# N4-A3 实验方案 · CFP–HI 物理辅助监督

**研究问题**　[A2C 的五组测试](../N4-A2C/RESULTS.md) 中有四组的速率、尺度对数修正量组内标准差均小于 0.01。保持 [寿命预测路径](../N4-A2C/README.md) 不变，用退化顺序和阶段边界监督共享表示，能否让修正量随退化状态变化，同时降低 RUL MAE 和 CRPS？

## 1. 方案 B · 一个 HI 辅助头

- **主任务**　四通道历史经 BFRE、双路门控和共享因果 Retention 得到两路融合表示 $f_a,f_c$。保留 A2C 的两个读出头，用 $a,c$ 修正条件 Gamma 过程的速率和尺度，输出 RUL 分布。冻结轨迹分支和时间适配器。四通道均提供退化信息，Gamma 越阈判据仍用 Von、Rth，保持 RUL 标签一致。
- **辅助任务**　训练时增加 $q=\sigma(W[f_a;f_c]+b)$，数值越大表示退化越深。CFP 是构建 HI 的观测证据，无需单独预测。HI 梯度通过共享表示传递到门控和编码器。寿命头不接收 CFP、HI 或 $q$，部署时移除辅助头，无需在线递推 HI。

## 2. 离线构建弱监督

仅对训练器件在 CPU 上按时间顺序计算并缓存。复用 [原始观测和基线](../../src/retention_moe/cfp_hi/features.py)，基线就绪后只使用锚点及以前的有效实测值。排除失效时刻、寿命比例及旧版 `target_hi`。

1. **CFP 观测证据**　以健康基线绝对值为分母计算相对变化。Von、Rth 取正向增量，分别除以 5%、20%。VF、Vth 取绝对变化，均除以 20%。各通道截到 $[0,1]$ 后取过去 24 h 的中位数 $m_{k,t}$，合成 $o_t=1-\prod_k(1-m_{k,t})$。该值是有界退化证据，不作失效概率解释。
2. **HI 累积状态**　从 $z_0=0$ 开始，按原始时间网格递推 $z_t=z_{t-1}+(1-e^{-\Delta t/\tau})[o_t-z_{t-1}]_+$，$\tau=24\,\mathrm{h}$。任一通道窗口内少于 3 次实测时保持状态并跳过该点监督。持续退化推动状态上升，短时回落不会抹去既有损伤。
3. **排序与边界**　同批不同器件、运行时间相差不超过 100 h 且 $z_i-z_j\ge0.1$ 时，要求 $q_i-q_j\ge0.1$。当 $z\le0.1$ 时要求 $q\le0.2$，当 $z\ge0.8$ 时要求 $q\ge0.8$。$L_H$ 为所有适用约束的平均违反量，已满足计零，无约束则跳过辅助更新。允许 HI 与剩余寿命呈非线性关系。

**训练集预检**　按上述初值检查五组 A2C 训练锚点，每组 204–226 个，全部可生成标签。随机无放回抽取 8 个锚点，按合格对占比推算每批期望有 2.11–2.82 对。每组仅 10–11 个高退化锚点，应单列末期表现。这些初值尚未调优。

## 3. 主任务优先的约束优化

沿用 [A2C 器件等权损失](../../src/retention_moe/training/losses.py) $L_R=\mathrm{NLL}+\mathrm{CRPS}/100+0.01L_{\rm gate}+0.01(a^2+c^2)$。借鉴 [Du 等的辅助梯度相似性](https://arxiv.org/abs/1812.02224) 和 [Yu 等的 PCGrad](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)，A3 采用单向投影，仅调整辅助梯度。

对全部共享参数记 $g=\nabla L_R,\ h=\nabla L_H$。尽量保留物理监督，同时约束它与主梯度的夹角及幅值。首轮固定 $\rho=0.25$。

$$
v^*=\arg\min_v \tfrac12\|v-h\|^2
\quad \text{s.t.}\quad g^\top v\ge0,\qquad \|v\|\le\rho\|g\|.
$$

先去掉冲突分量，再限幅。交给优化器的共享梯度为 $d$。

$$
p=h-\frac{\min(0,g^\top h)}{\|g\|^2}g,\qquad
v^*=p\min\left(1,\frac{\rho\|g\|}{\|p\|}\right),\qquad d=g+v^*.
$$

$g$ 或 $p$ 为零时取 $v^*=0$。两个任务的私有头各用自身梯度，HI 头单独裁剪。由 $g^\top d\ge\|g\|^2$，沿 $-d$ 的主损失一阶下降量至少与沿 $-g$ 相同。该结论仅适用于当前批次、裁剪及 AdamW 变换前的方向，无法保证测试指标改善。

## 4. 配对实验与判定

| 实验 | 唯一改动或参照 | 回答的问题 |
| --- | --- | --- |
| N4-A2C | 原版，无辅助监督 | 寿命预测基线 |
| A3-CFP | 用 $o_t$ 替代 $z_t$，沿用同一辅助头和投影 | 相对 A2C，观测证据监督是否有用 |
| **N4-A3** | 完整 CFP → HI 监督与单向投影 | 与 A3-CFP 比较递推的贡献，与 A2C 比较整体收益 |
| A3-NoProj | 在完整 A3 中令 $p=h$，保留限幅 | 冲突投影是否减少负迁移 |

- **公平对照**　固定划分 42、44、45、46、47，复用 [A2C 配置](../../configs/n4_a2c.json)、锚点、主干初始化、批次顺序与逐器件留出拟合。按验证集 $L_R$ 早停并恢复最佳权重。每组各模型用相同的两只独立校准器件分别拟合 CQR，val/test 分开自动绘图并输出逐器件及汇总统计。
- **双目标判定**　先器件等权，再划分等权。报告五组配对差值、改善组数和均值 ± 样本标准差。MAE、CRPS 均不升且至少一项下降，记为均值上的 Pareto 改善。若有取舍则分别报告，测试集不参与选模。[A2C 测试均值](../N4-A2C/RESULTS.md) 分别为 **81.19 h、57.65 h**。
- **补充诊断**　保留 RMSE、Late MAE、Bias、逐器件绝对偏差，以及原始和 CQR 后的 PICP80、MPIW80、Interval Score。覆盖率接近 80% 时再比较宽度。记录有效排序对数、梯度冲突率、$\|v^*\|/\|g\|$ 及 $a,c$ 的组内和器件内标准差。修正量波动增大本身不算预测改善。

## 5. 运行与复核

[入口](../../src/run_n4_a3.py) 使用 [N4-A3 配置](../../configs/n4_a3.json) 和 `configs/seed_<编号>.json`。与 [A2C](../N4-A2C/README.md) 共用数据和归档权重。每组准备 `data/seed_<编号>/`、`weights/seed_<编号>.pt` 和 `weights/seed_<编号>_time.pt`。训练从头拟合统计模型，只在汇总时读取 A2C 结果。以下 PowerShell 命令从仓库根目录运行，使用项目 Python 环境。默认有 CUDA 时用第一块 GPU，也可显式传入 `--device cpu`。

### 单组与两项消融

```powershell
python src/run_n4_a3.py --seed 42
python src/run_n4_a3.py --seed 42 --variant cfp
python src/run_n4_a3.py --seed 42 --variant no-proj
```

| 参数 | 输出目录 | 排序和边界信号 | 共享辅助梯度 |
| --- | --- | --- | --- |
| `--variant full`（默认） | `runs/N4-A3/` | HI | 单向投影，限幅 |
| `--variant cfp` | `runs/N4-A3-CFP/` | CFP | 单向投影，限幅 |
| `--variant no-proj` | `runs/N4-A3-NoProj/` | HI | 仅限幅 |

每次正式运行写入相应目录的 `seed_<编号>/`。程序拒绝覆盖非空目录。另存时，对三个变体、汇总和重绘统一传入 `--output-root 路径`，该路径替换上表中的 **`runs/` 父目录**。A2C 基线目录单独用 `--a2c-root` 指定。

### 学习率调度

原命令默认保持固定学习率。三个变体都支持 `--lr-scheduler`，每种策略使用独立目录。以下示例分别启动完整 A3 的两种调度实验。

```powershell
python src/run_n4_a3.py --seed 42 --lr-scheduler plateau
python src/run_n4_a3.py --seed 42 --lr-scheduler cosine
```

| 策略 | 更新规则 | 完整 A3 输出目录 |
| --- | --- | --- |
| `none`（默认） | 始终使用 0.0003 | `runs/N4-A3/` |
| `plateau` | ReduceLROnPlateau 监测验证集主损失。默认 `lr_patience=3`，连续 4 轮未严格改善后，下一轮学习率减半，最低 0.000003 | `runs/lr-plateau/N4-A3/` |
| `cosine` | CosineAnnealingLR 每轮更新一次，周期参数 `T_max=epochs`，默认 100 轮，最低 0.000003，无重启 | `runs/lr-cosine/N4-A3/` |

初始学习率、最低学习率、平台期耐心值和衰减因子由 [n4_a3.json](../../configs/n4_a3.json) 控制。共享层和私有头使用同一个 AdamW。每轮验证后更新学习率，`training.json` 的 `history[].lr` 记录该轮训练实际使用的值。三种策略均保留验证集主损失连续 15 轮未改善时早停和最佳权重恢复。提前停止时，余弦调度可能尚未降到最低值。

五组循环中的训练命令、汇总和重绘须使用相同的 `--lr-scheduler`。例如采用 `plateau` 时，消融、重绘和汇总命令如下。

```powershell
python src/run_n4_a3.py --seed 42 --variant cfp --lr-scheduler plateau
python src/run_n4_a3.py --seed 42 --variant no-proj --lr-scheduler plateau
python src/run_n4_a3.py --seed 42 --lr-scheduler plateau --plot-only
python src/run_n4_a3.py --summarize --lr-scheduler plateau
```

汇总兼容早期未记录调度字段的固定学习率结果，并检查三个变体及各划分的调度设置是否一致。A2C 仍使用固定学习率。评估调度本身的贡献时，应对比同一 A3 变体在相同划分下的固定与调度结果。

### 单测和全窗口冒烟

```powershell
python -m unittest discover -s tests -v
foreach ($variant in 'full', 'cfp', 'no-proj') {
    python src/run_n4_a3.py --variant $variant --seed 42 --smoke all
    if ($LASTEXITCODE -ne 0) { throw "$variant smoke failed" }
}
```

`--smoke all` 只训练一轮，随后恢复权重、校准、评估和绘图，写入各变体目录下的 `smoke/seed_42/`。只传 `--smoke` 时，每只训练器件取首尾锚点，其余器件取最早两个连续锚点。冒烟目录与正式汇总隔离。重复冒烟时可另设 `--output-root runs/recheck`。

### 五组正式训练和配对汇总

以下循环包含全部 15 次训练。若已完成部分单组实验，从循环中排除对应组合。只跑完整 A3 时，将外层列表改为 `'full'`。

```powershell
foreach ($variant in 'full', 'cfp', 'no-proj') {
    foreach ($seed in 42, 44, 45, 46, 47) {
        python src/run_n4_a3.py --variant $variant --seed $seed --log-every 10
        if ($LASTEXITCODE -ne 0) { throw "$variant seed $seed failed" }
    }
}
```

五组正式 A2C 和三个变体齐全后，运行以下命令。默认基线为 `runs/N4-A2C`。

```powershell
python src/run_n4_a3.py --summarize --a2c-root runs/N4-A2C
```

汇总核对正式运行标记、模型配置、器件划分、特征导出 ID、步长、训练锚点及留出名单、校准器件和校准锚点。对于 val 和 test，还逐锚点核对索引、时间、真实 RUL、删失标记与冻结轨迹预测。请保留每组的 `config.json`、`A0/split_info.json`、`cache/train/`、`interval_calibration.json`、`calibration/`、`training.json` 和两套评估结果。

### 从保存的预测重绘

```powershell
python src/run_n4_a3.py --seed 42 --plot-only
python src/run_n4_a3.py --seed 42 --variant cfp --plot-only
python src/run_n4_a3.py --seed 42 --variant no-proj --plot-only
python src/run_n4_a3.py --seed 42 --smoke all --plot-only
```

重绘使用原始数据、运行配置、划分记录、训练日志和已保存的预测，只更新图和 `trajectory_horizons.csv`，无需模型权重或重新校准。

## 6. 输出和统计口径

- **训练缓存**　[弱标签](../../src/retention_moe/cfp_hi/weak_labels.py)使用闭区间 $[t-24\,\mathrm{h},t]$ 和每个原始相邻时间点的步长。仅 `cache/train/<器件>.npz` 包含 `cfp`、`hi`、`hi_valid`。窗口不足时 CFP 以零占位，HI 保持原值，两种监督都由掩码跳过。
- **训练日志**　`training.json` 每轮记录主损失及分项。默认打印第 1 轮、每 10 轮和最后一轮，`--log-every 0` 关闭轮次打印。训练项中 `aux_loss` 对全部适用约束取平均，`ranking_pairs`、`boundary_constraints` 是约束总数。`aux_batches` 只计有约束的批次。`conflict_rate` 统计这些批次中投影前内积为负的比例，`aux_grad_ratio` 是限幅后、主分支整体裁剪前的平均范数比。汇总时计数跨轮累加，两项比率按有效批次数加权。
- **选模与评估**　只以验证集主损失选取 `lifetime.pt`。恢复最佳轮次后，A0、A1-S 及当前变体各在两只校准器件上拟合一次只扩不缩的 CQR，扩展量记录在 `interval_calibration.json`。同一模型的 val 和 test 共用扩展量。两套目录各有逐锚点 NPZ、`devices.csv`、`comparison.csv`、`trajectory_horizons.csv` 和 `figures/`。评估时跳过辅助头。部署时可从寿命分支权重中去掉 `hi_head.` 前缀的参数，加载到 A2C 寿命分支。
- **修正量**　`a_device_std` 和 `c_device_std` 是每只器件各锚点的总体标准差，划分表中报告其器件等权平均。`a_group_std` 和 `c_group_std` 对同组全部锚点计算总体标准差，每只器件总权重相同。器件内波动和器件间均值差异都会影响组内标准差。
- **预测指标**　Late MAE 统计已知失效时间的最后 20% 寿命区间。Bias 是预测均值减真实 RUL，`abs_bias_h` 先在每只器件内求 Bias 的绝对值，再按器件等权。`raw` 和 `calibrated` 分别保留原始和 CQR 的覆盖率、宽度、区间评分。PICP80 按比例记录。

[配对汇总](../../src/retention_moe/analysis/n4_a3.py)分别写入 `runs/N4-A3/val/` 和 `runs/N4-A3/test/`。每套包含以下文件。

| 文件 | 内容 |
| --- | --- |
| `report.md` | 主要指标的均值 ± 样本标准差，四组对比的配对差值、改善组数及 Pareto 判定 |
| `devices.csv`、`per_seed.csv`、`summary.csv` | 逐器件、逐划分、五组等权结果。跨划分标准差使用分母 4 |
| `paired_deltas.csv` | 每组每项指标取 `variant` 减 `reference`，负的 MAE 或 CRPS 差值表示改善 |
| `paired_summary.csv` | 差值的均值与样本标准差、各误差项严格下降的组数、`pareto_splits` 和 `pareto_on_means` |

四项对比依次为 CFP 对 A2C、完整 A3 对 A2C、完整 A3 对 CFP、完整 A3 对 NoProj。两个目标一升一降时分别查看差值，两项持平也不计作 Pareto 改善。测试集仅用于最终报告。

## 7. 实现验收记录

在五组原始训练器件上复算弱标签，所有训练锚点均有效，锚点索引与 A2C 归档一致。每批期望排序对数按从该组全部锚点中无放回抽取 8 个计算。

| 划分 | 训练锚点 | HI ≥ 0.8 的锚点 | 每批期望排序对数 |
| --- | ---: | ---: | ---: |
| 42 | 212 | 11 | 2.819 |
| 44 | 204 | 11 | 2.112 |
| 45 | 217 | 10 | 2.765 |
| 46 | 211 | 10 | 2.410 |
| 47 | 226 | 11 | 2.534 |

划分 42 的三个变体各完成一轮全窗口冒烟，每轮均有 27 个含有效约束的批次。下表记录该轮训练诊断。

| 变体 | 排序对 | 边界约束 | 投影前冲突率 | 平均辅助梯度范数比 |
| --- | ---: | ---: | ---: | ---: |
| A3 | 71 | 77 | 51.85% | 0.2184 |
| A3-CFP | 78 | 75 | 55.56% | 0.2344 |
| A3-NoProj | 71 | 77 | 51.85% | 0.2185 |

每个变体均使用 D06 和 D03 的 311 个校准窗口，CQR 取第 250 项。验证集 124 个锚点，测试集 481 个锚点。已核对三次运行的校准端点、同锚点预测文件、分集图表和器件等权统计。冒烟仅验证流程，预测收益需按第 4 节用五组正式结果判定。
