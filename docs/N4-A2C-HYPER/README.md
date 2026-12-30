# N4-A2C-HYPER 超参数优化

目标是在保持 [A2C 预测公式](../N4-A2C/README.md) 和数据划分不变的条件下，比较验证集 RUL MAE 与 CRPS 的折中。每组先用 train/val 搜索并锁定一个模型，随后才加载归档轨迹主干和时间适配器，做独立校准和 val/test 评估。原 A2C 保留为单独的同锚点对照。

## 准备

在仓库根目录使用 PowerShell、Python 3.10+、PyTorch 2.6+ 和 Optuna 4.x。依赖在 [pyproject.toml](../../pyproject.toml) 中。下文的 `python` 指安装好依赖的解释器。使用项目虚拟环境时也可以直接写 `.\.venv\Scripts\python.exe`。没有 CUDA 时改用 `--device cpu`。

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
```

各组需要 `data/seed_<编号>/device_split.json` 和对应的 `*_hi_prior.npz`。评估还需要 `weights/seed_<编号>.pt`、`weights/seed_<编号>_time.pt` 和两只独立校准器件的数据。汇总需要完整的原始 `runs/N4-A2C/seed_<编号>/`，包括配置、A0 划分、逐器件表和预测 NPZ。迁移机器时请一并复制这些本地文件。

## 运行与续跑

[入口](../../src/run_n4_a2c_hyper.py) 默认在 `runs/N4-A2C-HYPER/seed_<编号>/` 独立建库。以下命令完成单组搜索、选模、评估和绘图。中断后重复同一命令即可。重新运行已完成的一组会跳过训练和评估。

```powershell
python src/run_n4_a2c_hyper.py --seed 42 --device cuda:0
```

也可以分阶段运行。第一条只新增最多 10 个 trial，第二条继续补足本组的 100 次预算，两条都推迟校准与测试。第三条只加载已锁定的权重进行评估，可用于重新生成结果。

```powershell
python src/run_n4_a2c_hyper.py --seed 42 --search-only --max-trials 10 --device cuda:0
python src/run_n4_a2c_hyper.py --seed 42 --search-only --device cuda:0
python src/run_n4_a2c_hyper.py --seed 42 --evaluate --device cuda:0
```

每个 seed 同时只允许一个写入进程。已结束的 trial（包括失败）计入预算，硬中断遗留的 RUNNING 记录在续跑时标为失败。续跑从下一个 trial 开始。若想在完整 trial 之间暂停，使用 `--max-trials`。修改配置、划分或特征导出后须另选 `--output-root 路径`，后续搜索、评估与汇总沿用该路径。

搜索默认只逐 trial 打印 seed、进度、状态、最佳轮次/实际轮数、MAE、CRPS、前沿大小、耗时和预计剩余时间。失败会记录原因。`--log-every 10` 额外打印首轮、每 10 轮及末轮（含早停）的学习率、训练和验证损失、最佳轮次，同一轮只打印一次。`--log-every 0` 关闭轮次输出。原 A2C 正式训练入口默认每 10 轮打印。搜索入选后直接恢复该 trial 的最佳权重，无需重训。

### 五组正式实验

每组可选不同参数。下面的循环会自动续跑尚未完成的组，最后汇总。

```powershell
& {
    foreach ($seed in 42, 44, 45, 46, 47) {
        python src/run_n4_a2c_hyper.py --seed $seed --device cuda:0
        if ($LASTEXITCODE -ne 0) { throw "N4-A2C-HYPER seed $seed failed" }
    }
    python src/run_n4_a2c_hyper.py --summarize --a2c-root runs/N4-A2C
}
```

只重新汇总时运行 `python src/run_n4_a2c_hyper.py --summarize`。默认只读对照目录 `runs/N4-A2C`，可用 `--a2c-root` 指定其他归档。程序逐组核对正式配置、入选记录、数据划分、特征导出 ID、器件名、逐窗口索引、锚点时间、RUL、删失标记和轨迹均值。先对各器件等权平均，再对五组计算均值和样本标准差（分母 4）。`abs_bias_h` 在每只器件内先求有符号平均误差再取绝对值。

### 两次单轮冒烟

仅限 seed 42。以下三步依次验证暂停、续跑选模和独立评估。第一步应有一个 trial 权重，第二步结束后应有两份训练历史、两条 SQLite 记录和一份入选权重。训练器件取首尾窗口，其他器件取最早两个连续窗口，因此 Late MAE 可能为空。结果在 `runs/N4-A2C-HYPER/smoke/seed_42/`，不参与正式汇总。

```powershell
python src/run_n4_a2c_hyper.py --seed 42 --smoke --max-trials 1 --search-only --log-every 10
python src/run_n4_a2c_hyper.py --seed 42 --smoke --search-only
python src/run_n4_a2c_hyper.py --seed 42 --smoke --evaluate
```

## 搜索与选模规则

1. [搜索配置](../../configs/n4_a2c_hyper.json) 叠加在各组 `seed_*.json` 和 [A2C 配置](../../configs/n4_a2c.json) 上。五个 SQLite study 各 100 次，共 500 次。双目标 TPE 的初始探索数为 15，关闭剪枝。第 0 次采用 A2C 配置，dropout 取 0.15，调度器取 none。采样随机种子由划分号和 trial 序号确定。每次重新设置训练随机种子 42 并初始化寿命分支。
2. [搜索阶段](../../src/retention_moe/experiments/n4_a2c_hyper.py) 只加载训练和验证器件的特征文件。训练按器件留一拟合 BFRE 与 Gamma，验证使用全部训练器件拟合。因果特征、条件参数和积分网格按组缓存。所有 trial 跳过轨迹推理、校准、测试及逐 trial 绘图。
3. CUDA 先以 512 维、3 层和最大 dropout 做前向、反向及 AdamW 显存预检。根据可用显存确定每次实际处理的窗口数。必要时对同一逻辑批量分批累积梯度，按各小批窗口数加权，合并后裁剪并更新一次，末批按实际窗口数处理。预检不占用 trial 预算。更换显卡时建议检查已保存的 `preflight.json`。
4. 固定 AdamW、4 头、`d_ff = 2 × d_model`、梯度裁剪 1.0。训练沿用器件等权的 `NLL + CRPS / 100 + 0.01 × 平均门值 + correction_l2 × (a² + c²)`。最多 100 轮。仅以验证集 `NLL + CRPS / 100` 选最佳权重、驱动 Plateau 并在连续 15 轮未改善时早停。调度器每轮结束更新。Plateau 只在被选中时采样 2 至 5 的整数耐心，系数 0.5。Cosine 的 T_max 为 100。两者最低学习率均为初始值的 1%。
5. 恢复同一最佳轮次后，按器件等权计算验证集 MAE 和 CRPS，两项都最小化。Late MAE、Bias、绝对 Bias、RMSE、NLL 及原始 PICP80、MPIW80、Interval Score80 只用于分析。每次写入 SQLite 后只保留当前 Pareto 前沿的权重。
6. 预算完成后，[选模程序](../../src/retention_moe/analysis/n4_a2c_hyper.py) 在组内前沿上分别对 MAE 和 CRPS 作 min–max 归一化。常数列计 0，取到原点欧氏距离最小者，并列取较早的 trial。确认入选权重能严格加载后清除其余 trial 权重。测试集不参与选模。
7. 锁定后，A0、A1-S、A2C-HYPER 分别在本组两只校准器件上拟合一次窗口级 CQR。每个模型在 val 和 test 共用自己的扩展量，保留原始分布和原始、校准两套区间。轨迹分支与时间适配器始终冻结，统一按原归档的批量大小评估。

## 输出

| 位置 | 内容 |
| --- | --- |
| `seed_*/search.json`、`search_command.txt`、`preflight.json` | 划分、导出 ID、配置、初始命令和显存预检 |
| `seed_*/study.sqlite3`、`trials/trial_*/training.json` | 每次提交的状态、参数、指标，以及逐轮学习率、训练与验证分项 |
| `seed_*/trials.csv`、`pareto.csv`、`pareto.png` | 每次搜索命令正常结束时导出的全表、非支配解、归一化距离及散点图 |
| `seed_*/selected.json`、`lifetime.pt`、`training.json` | 锁定的参数、目标值、轮次、权重及对应训练历史 |
| `seed_*/cache/`、`A0/`、`config.json`、`command.txt`、`training_curves.png` | 共享缓存、归档信息、评估配置和命令、训练曲线 |
| `seed_*/calibration/`、`interval_calibration.json`、`evaluation.json` | 校准预测、各模型 CQR 结果及评估完成记录 |
| `seed_*/{val,test}/` | 逐器件预测 NPZ、`devices.csv`、`comparison.csv`、`trajectory_horizons.csv` 与 `figures/` 中的轨迹、区间、散点、可靠性及 PIT 图 |
| 根目录 `selected_params.csv`、`{val,test}/per_seed.csv`、`{val,test}/summary.csv` | 各组入选参数和四种模型的分组、跨组结果 |
