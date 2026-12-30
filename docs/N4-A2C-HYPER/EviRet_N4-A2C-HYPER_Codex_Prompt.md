# EviRet N4-A2C-HYPER 修改提示词

请基于 [N4-A2C](../N4-A2C/README.md) 增加 Optuna 双目标搜索。保留原入口、模型公式和历史结果。新增 `configs/n4_a2c_hyper.json`、`src/run_n4_a2c_hyper.py`，输出至 `runs/N4-A2C-HYPER/seed_<编号>/`。

## 1. 独立搜索

- 42、44、45、46、47 各建一个独立 study，每组 100 个 trial，共 500 个。使用多目标 TPE，前 15 次为初始探索。固定训练随机种子，SQLite 断点续跑只补足剩余预算。
- 冻结轨迹分支与时间适配器。每组复用训练器件留一拟合及验证集全训练拟合的 BFRE、Gamma 和因果特征缓存，每次重新初始化寿命分支。搜索只使用本组 train/val，跳过轨迹推理、CQR、测试及逐 trial 绘图。
- 使用下列离散候选值。首个 trial 采用接近 A2C 的配置，dropout 就近取 0.15，其余沿用原值，scheduler 取 none。原始 A2C 单独对比。

| 参数 | 候选值 |
| --- | --- |
| d_model | 96, 128, 192, 256, 384, 512 |
| e_layers | 1, 2, 3 |
| batch_size | 4, 8, 16 |
| lr | 0.00001, 0.00003, 0.00005, 0.0001, 0.0002, 0.0003, 0.0005, 0.0007, 0.001 |
| dropout | 0 至 0.40，步长 0.05 |
| weight_decay | 0.000001, 0.00001, 0.0001, 0.001, 0.01 |
| correction_l2 | 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3 |
| lr_scheduler | none, plateau, cosine |

固定 AdamW、4 头、`d_ff = 2 × d_model`、梯度裁剪 1.0。预检大模型显存。接入按 epoch 更新的调度器，最低学习率为初始值的 1%。Plateau 的 patience 在 2–5 中取整数，衰减系数 0.5。Cosine 的 T_max 为 100。

## 2. 选模与 Pareto 分析

- 保留 A2C 器件等权训练损失。用不含正则项的验证集 `NLL + CRPS / 100` 控制最佳权重、Plateau 和早停。最多 100 轮，早停耐心 15 轮，关闭 Optuna 剪枝。
- 恢复同一最佳轮次的权重，向 Optuna 返回验证集 **(RUL MAE, CRPS)**，两者均最小化。另记 Late MAE、Bias、绝对 Bias、RMSE、NLL、原始 PICP80、MPIW80 和 Interval Score80，仅供分析。
- 导出全部 trial 和 Pareto 前沿的 CSV，绘制前沿散点图。每组在前沿内分别对两目标做 min–max 归一化，取距原点欧氏距离最小的解。常数列记 0，并列取较早 trial。保存入选参数、轮次和权重，禁止按测试结果选模。

## 3. 动态清理

- 每个 trial 结束并写入 SQLite 后，更新本组 Pareto 前沿，删除已被支配或失败的 trial 权重。搜索期间仅保留当前前沿各解的最佳权重。
- 本组搜索完成且确认入选权重可加载后，删除其余 trial 权重。保留 SQLite、全部 trial 的参数、指标、训练历史 JSON、Pareto 分析结果及每组一份共享缓存。

## 4. 进度与交付

- 复用 [训练循环](../../src/retention_moe/training/taskwise.py) 的 `log_every`。搜索默认关闭逐 epoch 输出和 Optuna 重复日志，每个 trial 结束立即打印一行，含 seed、进度、状态、最佳轮次/实际轮数、MAE、CRPS、前沿解数、耗时和预计剩余时间。失败时保留原因。完整逐轮指标写入文件。
- 提供 `--log-every N`，0 关闭轮次输出。正式训练默认每 10 轮及首末轮各打印一次，显示当前学习率、训练与验证损失、最佳轮次。早停时打印最后一轮，避免重复。
- 每组锁定参数后，仅对入选模型及 A0、A1-S 执行独立 CQR，分别生成 val/test 全套图表和统计。允许各组最优超参数不同，汇总五组均值与样本标准差，并与原 A2C 同锚点对比。
- 补充依赖、测试和 README，说明搜索、续跑、评估及汇总命令。仅用 seed 42 做两次单轮 trial 冒烟并验证续跑、选模、权重清理和输出，清理冒烟产物。正式搜索留给用户。
