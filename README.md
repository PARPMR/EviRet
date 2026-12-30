# EviRet · N4-A3、N4-A2C、N4-A2B、N4-A1 与 N3-A3

[N4-A3 实验方案与运行指南](docs/N4-A3/README.md) 介绍训练期的 CFP–HI 辅助监督、单向梯度投影、两项消融和五组 A2C 配对汇总。单组入口为 `python src/run_n4_a3.py --seed 42`。

[N4-A2C-HYPER 运行指南](docs/N4-A2C-HYPER/README.md) 介绍一个 Optuna Study 联合优化五组验证集的平均 MAE 和 CRPS、SQLite 续跑、独立 CQR 和原 A2C 同锚点对比。`python src/run_n4_a2c_hyper.py` 一次运行五组，共享一套超参数，保留五份权重。

[N4-A2C 运行指南](docs/N4-A2C/README.md) 介绍条件 Gamma 速率与尺度修正、速率消融、逐器件绝对偏差及同锚点 A2B 对比。单轮冒烟使用 `python src/run_n4_a2c.py --seed 42 --smoke all`。

[N4-A2B 运行指南](docs/N4-A2B/README.md) 包含单调时间变换、A2B-μ 消融、独立器件 CQR 和验证集与测试集的分开汇总。入口为 `python src/run_n4_a2b.py --seed 42`，默认输出至 `runs/N4-A2B/`。

[N4-A1 运行指南](docs/N4-A1/README.md) 包含单轮冒烟测试、五组正式训练和对比汇总命令。新入口为 `python src/run_n4_a1.py --seed 42`，输出至 `runs/N4-A1/`。以下为原 N3-A3 入口说明。

## N3-A3

Evidence-Guided Retention Network。以原项目 former_results/E01_W3_D3_N3/N3-A3 的五组正式实验为基准。原命令为 python src/run.py e01-w3-d3-n3 --a3。新入口直接使用各组实际参数，省去对照组和旧结果目录依赖。

## 环境与检查

在本目录使用独立环境，避免与旧项目同名包冲突。已验证 Python 3.10.16、PyTorch 2.6.0+cu118 的 CPU 路径。用 python -m pip install -e . 安装依赖，保留完整工作目录。Git 默认忽略 data、weights、reference，迁移时请一起复制。

以下 PowerShell 命令分别检查归档、导出测试预测、重训主干、重新拟合时间索引。后两条按顺序使用，输出目录应为空。

    42,44,45,46,47 | ForEach-Object { python src/run.py check --seed $_ --device cpu }
    python src/run.py predict --seed 42
    python src/run.py train --seed 42
    python src/fit_time_index.py --run-dir runs/train/seed_42 --feature-dir data/seed_42 --output runs/adapted/seed_42 --device cpu

check 比较每组前两个测试窗口的 anchor_index、forecast_mu、rul_mu、rul_quantiles，rtol 和 atol 均为 1e-4。predict 固定读取 weights 中原始主干和适配器，输出 runs/predict/seed_42/predictions.npz，未额外应用归档区间校准。新模型请查看 fit_time_index 输出。修改架构后原权重可能无法加载。

## 修改入口

- configs/seed_*.json 保存实际训练参数。seed 是划分编号，train_seed 是初始化种子。保留 relative_time_encoding=true 对应 A3。
- src/retention_moe 保留旧导入名。models/retnet/model.py 组织前向传播，task_grouped.py 实现分支，RetNet_encdec2.py 实现 Retention，adaptation.py 负责时间索引融合。
- training/shape_crps.py、dynamic_weighting.py 和 taskwise.py 控制 N3 损失、动态权重与任务训练。experiments/exp_retnet.py 管理训练与评估。
- data/seed_* 为原 E01_Overall_Performance/CFP_HI 导出的特征与划分。此项目从特征开始，不包含原始测量数据生成流程。
- reference 保存原始指标、划分、校准参数和预测，用于追溯。归档内的历史路径仅供参考，运行时从本项目读取文件。请保留原始副本。
