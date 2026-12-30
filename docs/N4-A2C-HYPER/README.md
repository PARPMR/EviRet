# N4-A2C-HYPER 五组联合超参数优化

一个 Optuna Study 为 **42、44、45、46、47** 选择一套共享超参数。保留各组原有的器件划分和 [A2C 预测公式](../N4-A2C/README.md)。每个 trial 只采样一次，依次训练五个寿命分支，分别早停并恢复各自的最佳权重。100 个联合 trial 最多训练 500 次。全部搜索完成后，从同一个入选 trial 保留五份权重。

## 运行

从仓库根目录用 PowerShell 执行。需要 Python 3.10+、PyTorch 2.6+ 和 Optuna 4.x。使用项目虚拟环境时可将 `python` 换成 `.\.venv\Scripts\python.exe`。没有 CUDA 时使用 `--device cpu`。

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
```

每组需要 `data/seed_<编号>/device_split.json` 和对应的 `*_hi_prior.npz`。评估还需要两只校准器件、测试器件的特征，以及配套的 `weights/seed_<编号>.pt` 和 `weights/seed_<编号>_time.pt`。汇总需要原 `runs/N4-A2C/seed_<编号>/` 中的配置、A0 划分、逐器件表和预测 NPZ。迁移时请一并复制这些本地文件。

### 搜索、评估和汇总

[入口](../../src/run_n4_a2c_hyper.py) 默认一次执行五组联合搜索，随后对入选五份权重分别做校准、val/test 评估和绘图。正式搜索不传 `--seed`，无需循环调用。

```powershell
python src/run_n4_a2c_hyper.py --device cuda:0
python src/run_n4_a2c_hyper.py --summarize
```

默认输出目录为 `runs/N4-A2C-HYPER/`。旧版各组独立搜索的 SQLite 记录无法拼成联合 trial。若目录内已有旧结果，使用新的 `--output-root 路径`，续跑、评估和汇总沿用同一路径。汇总默认只读 `runs/N4-A2C/`，可用 `--a2c-root 路径` 切换原始对照目录。

### 暂停、续跑和单独评估

下面三步依次新增最多 10 个联合 trial、补足至 100 个、加载已锁定的权重评估全部五组。需要单独重做某组评估时，在最后一条附加 `--seed 42` 等编号。

```powershell
python src/run_n4_a2c_hyper.py --search-only --max-trials 10 --device cuda:0
python src/run_n4_a2c_hyper.py --search-only --device cuda:0
python src/run_n4_a2c_hyper.py --evaluate --device cuda:0
```

- 每个 Study 同时只允许一个写入进程。重复默认命令会补足剩余预算，并跳过已完成的评估。显式 `--evaluate` 会重新生成指定范围的评估结果。
- 任一组失败，整个 trial 失败，已完成的组不会单独参与比较。失败计入预算。硬中断遗留的 RUNNING 记录在续跑时标为失败，从下一次提案继续。计划暂停时建议使用 `--max-trials`，让当前联合 trial 完整结束。
- 每个 trial 打印一行，列出进度、状态、各 seed 最佳轮次/实际轮数、平均 MAE、平均 CRPS、联合 Pareto 前沿大小、耗时和预计剩余时间。失败时附原因。默认 `--log-every 0` 关闭逐轮打印。设为 10 可打印首轮、每 10 轮和末轮（含早停）的学习率、训练和验证损失及最佳轮次。

### 快速冒烟

冒烟仅以 seed 42 做两次单轮训练，输出到 `runs/N4-A2C-HYPER/smoke/`，与正式联合 Study 隔离。训练器件取首尾窗口，其余器件取最早两个连续窗口，Late MAE 可能为空。五组均值、整组失败、共享配置和五份权重的恢复由[合成数据测试](../../tests/test_n4_a2c_hyper.py)覆盖。

```powershell
python src/run_n4_a2c_hyper.py --smoke --max-trials 1 --search-only --log-every 10
python src/run_n4_a2c_hyper.py --smoke --search-only
python src/run_n4_a2c_hyper.py --smoke --evaluate
```

## 选模与评估

1. [联合搜索](../../src/retention_moe/experiments/n4_a2c_hyper.py) 将[离散候选值](../../configs/n4_a2c_hyper.json)叠加在各组 `seed_*.json` 和 [A2C 配置](../../configs/n4_a2c.json) 上。多目标 TPE 初始探索数为 15，关闭剪枝。第 0 次沿用 A2C 参数，dropout 取 0.15，调度器取 none。采样随机种子由 `sampler_seed` 和 trial 序号决定。每组每次训练重置 `train_seed=42`。
2. 每组搜索只加载本组训练和验证器件。训练按器件留一拟合 BFRE 与 Gamma，验证使用本组全部训练器件拟合。因果特征、条件参数和积分网格分组缓存。搜索跳过轨迹推理、校准、测试和逐 trial 绘图。
3. CUDA 用 512 维、3 层、最大 dropout 预检显存。必要时将逻辑批量拆成小批，按实际窗口数加权累积梯度，合并后裁剪并更新一次。预检不占用 trial 预算。
4. 固定 AdamW、4 头、`d_ff = 2 × d_model`、梯度裁剪 1.0。训练沿用器件等权的 `NLL + CRPS / 100 + 0.01 × 平均门值 + correction_l2 × (a² + c²)`。每组以验证集 `NLL + CRPS / 100` 独立选择最佳轮次、驱动 Plateau 和早停。最多 100 轮，早停耐心 15 轮。调度器按轮更新，最低学习率为初始值的 1%。Plateau 耐心在 2 至 5 中取整数，系数 0.5。Cosine 的 T_max 为 100。
5. 恢复每组最佳权重后，在本组验证集先按器件等权计算 MAE 和 CRPS，再向 Optuna 提交 `(sum(MAE_s)/5, sum(CRPS_s)/5)`，两者均最小化。各组权重均为 20%，与窗口数无关。样本标准差、Late MAE、Bias、绝对 Bias、RMSE、NLL 及原始 PICP80、MPIW80、Interval Score80 只用于分析。
6. 每次 SQLite 提交后，保留联合 Pareto 前沿每个 trial 的全部五份权重，清除失败和被支配 trial 的权重。[选模程序](../../src/retention_moe/analysis/n4_a2c_hyper.py) 只在联合前沿内对两个均值分别作 min–max 归一化，常数列记 0。取距原点欧氏距离最小的 trial，并列取较早者。确认该 trial 全部权重可加载后写入统一的 `selected.json` 并清理临时权重。
7. 每组仅对入选模型、A0 和 A1-S 分别用本组两只独立校准器件拟合窗口级 CQR，val 和 test 共用各模型的扩展量。轨迹分支和时间适配器始终冻结。汇总时核对统一的参数、trial 编号和各组轮次，并与原 A2C 比对器件划分、特征导出 ID、锚点、时间、标签、删失标记和轨迹均值。先对器件等权平均，再对五组计算均值和样本标准差（分母 4）。

### 如何解读五组结果

五个编号对应五种已有器件划分。按 42、44、45、46、47 排列，验证器件分别为 D05、D02、D09、D10、D05，因此 D05 占联合目标的 40%。D02、D09、D10 也出现在其他组的测试集中。程序未将任何测试分数用于选模，但这些器件的验证表现会影响共享参数。报告时应将五组结果描述为重叠划分下的比较，标准差表示组间波动，不能当作五次独立外部测试的误差估计。

### 若另做固定测试集和校准集的八折交叉验证

本入口保持原划分。若以后固定 3 只测试器件和 2 只校准器件，可让剩余 8 只器件逐一留出验证。每折的 7 只训练器件内仍需按器件留一拟合统计模型，验证器件用全部 7 只拟合的模型。

- 仅调 A2C 寿命分支时，[寿命输入](../../src/retention_moe/cfp_hi/features.py)使用原始观测、掩码、时间和器件健康前缀基线，不用学习得到的 CFP 和 HI。可复用与划分无关的观测，按折重建 BFRE、Gamma 和因果特征缓存。
- 若每折对比依赖 CFP-HI 的 A0，[上游网络](../../src/retention_moe/cfp_hi/features.py)联合训练 CFP 观测层与 HI 状态层。上游配置固定时每折训练一次并缓存导出，供全部寿命 trial 复用。应确保留出器件不参与上游拟合或上游早停，也要准备匹配该折的轨迹权重和时间适配器。若只在最后对比完整模型，可在选定超参数后用全部 8 只开发器件拟合最终流程，再用固定校准集和测试集评估。

## 输出目录

| 相对路径 | 内容 |
| --- | --- |
| `search.json`、`search_command.txt`、`preflight.json` | 五组划分、特征导出 ID、配置、初始命令和显存预检 |
| `study.sqlite3`、`trials.csv` | 唯一的 Study 和每个 trial 的参数、状态、目标均值及样本标准差 |
| `trial_seeds.csv`、`trials/trial_*/seed_*/training.json` | 每次提案各组验证指标、轮次及完整训练历史 |
| `pareto.csv`、`pareto.png`、`selected.json` | 统一前沿、归一化距离、共享超参数和各组最佳轮次 |
| `seed_*/cache/`、`seed_*/lifetime.pt`、`seed_*/training.json` | 每组独立缓存、同一 trial 的最佳权重和对应训练历史 |
| `seed_*/` 下的 `A0/`、`config.json`、`command.txt`、`training_curves.png` | 归档信息、评估配置和命令、训练曲线 |
| `seed_*/` 下的 `calibration/`、`interval_calibration.json`、`evaluation.json` | 校准预测、CQR 扩展量和评估完成记录 |
| `seed_*/{val,test}/` | 逐器件预测 NPZ、`devices.csv`、`comparison.csv`、`trajectory_horizons.csv` 及 `figures/` |
| `selected_params.csv`、`{val,test}/per_seed.csv`、`{val,test}/summary.csv` | 汇总时导出的单行参数表和四种模型的分组及跨组结果 |
