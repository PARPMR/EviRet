# EviRet N4-A2C 修改提示词

请基于 [N4-A2B](../N4-A2B/README.md) 实现 N4-A2C，将神经修正移入条件 Gamma 退化过程，替换 A2B 的幂时间变换。重点检验逐器件系统偏差能否减小，并在覆盖率接近 80% 时比较区间宽度。保留旧版入口和结果，训练不依赖旧 `runs/`。

## 1. 修正未来损伤过程

保留冻结的四通道轨迹主干与时间适配器、BFRE、双路门控和共享因果 Retention。沿用训练器件逐一留出拟合，验证、校准和测试使用全训练集拟合的统计参数。每个锚点只使用当时及以前的观测。

在 [Gamma 时钟](../../src/retention_moe/statistics/gamma_clock.py) 完成局部速率融合后，两个零初始化输出头给出 $a_t,c_t$。同一锚点的 Von、Rth 和所有求积节点共享这两个量，预测期内固定。对未来 $r$ 小时的基准期望损伤增量 $M_k(r,b)$ 和尺度 $\theta_k$ 作如下修正。

$$
M_k^*=e^{a_t}M_k(r,b),\qquad \theta_k^*=e^{c_t}\theta_k,\qquad
\Delta D_k(r)\mid b\sim\operatorname{Gamma}
\left(\mathrm{shape}=\frac{M_k^*}{\theta_k^*},\ \mathrm{scale}=\theta_k^*\right).
$$

- 等价于只缩放 `rate` 和 `scale`，保持 `growth`、阈值余量和 BFRE 后验不变。$a_t>0$ 加快损伤累积。固定 $a_t$ 时，$c_t$ 改变损伤方差 $M_k^*\theta_k^*$，允许 RUL 均值随之变化。支持 `--rate-only` 固定 $c_t=0$。
- 给定个体效应，先将两项判据未越阈的概率相乘，再按原 Gauss–Hermite 权重积分。由同一修正分布生成全部寿命输出和评分，不叠加 Beta 或幂时间变换。

## 2. 训练和验收

沿用 A2B 的器件等权损失、正则与早停。按修正后的 Gamma 参数重算事件密度、右删失生存概率和 CRPS。A2B 的 Gamma 似然接口仅对查询时间求导，A2C 需让 NLL 和 CRPS 均能对 $a_t,c_t$ 求导。用非退化样例与独立中心差分核对两路梯度，检查零修正还原 A1-S、固定 $c_t$ 增大 $a_t$ 时 RUL 均值不升、CDF 单调且尾部充分收敛。

## 3. 评估和交付

- 恢复最佳权重后，A0、A1-S、A2C 各用两只独立校准器件拟合一次只扩不缩的窗口级 CQR。val/test 共用各模型的扩展量，仅修正区间端点。两套数据分别自动生成 A2B 全套图表和统计，保留原始与校准后 PICP80、MPIW80、区间评分。
- 保存逐锚点 $a_t,c_t$。逐器件计算 Bias（预测均值减真实 RUL 的平均值），先取各器件 Bias 的绝对值再等权平均，最后汇总五组均值和样本标准差。可只读对比同划分、同锚点的 A2B 结果。
- 新增 `configs/n4_a2c.json`、`src/run_n4_a2c.py`，完整模型和速率消融分别写入 `runs/N4-A2C/` 和 `runs/N4-A2C-rate/`。仅跑 seed 42 单轮冒烟，核对 val/test 图表后清理本次冒烟产物。正式训练留给用户。在 `docs/N4-A2C/README.md` 记录手动迁移 `data/`、`weights/` 及冒烟、单组、五组（42、44、45、46、47）、消融、汇总和重绘命令。不要提交数据、权重或运行产物。
