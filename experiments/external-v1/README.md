# 真实笔迹独立外测 · external-v1

[项目首页](../../README.md) · [三阶段实验索引](../README.md) · [锁定方案](locked.json) · [完整外测包 ZIP](outputs/G04-external-v1.zip) · [原始汇总 CSV](outputs/external/summary.csv) · [按人统计](outputs/external/by-writer.csv)

**E6 在三个种子下均答对 80/80。** 同样采用平移增强的 C1 分别答对 78、77 和 79 张。E6 比 C1 的平均宏 F1 高 2.538 个百分点，但在 848 张公开测试图上低 0.005 个百分点。双投影在这批受控书写样本中表现更好，现有证据不足以推断它对任意书写者都有同样的收益。

![七组模型在公开测试与笔迹外测的表现](outputs/figures/01-generalization.png)

## 评估设计

- 五人各写 16 张，每人每类两张，合计 80 张。10 份 JSON 是 5 对原件及同伴复核件。[采集说明](../../data/handwriting/README.md) · [收件明细](outputs/收件核对.csv) · [标准化输入](outputs/verified.npz)
- 书写轨迹按原流程转为 24 × 24 灰度图。全部通过盲审和像素去重。初次外测前已锁定 [clean-v1 权重](../clean-v1/results/runs)、种子和指标。只按验证集宏 F1 选轮，外测不参与训练、筛选或调参。
- 指标为三种子的均值 ± 样本标准差，逐组计算宏 F1 后再取平均。下表差值为外测宏 F1 减公开宏 F1，单位为百分点，按未舍入数值计算。相同的 80 张图被评估了 21 次。
- 这是一次小样本外测。八类样本均衡、采集有提示、书写环境一致，和公开数据的分布不同。外测高于公开测试不能解释为模型又取得了训练收益。

## 七种配置

| 配置 | 模型 | 种子 42 正确数 | 137 | 2026 | 外测准确率（%） | 外测宏 F1（%） | 宏 F1 差值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | MLP | 77 | 77 | 78 | 96.67 ± 0.72 | 96.65 ± 0.73 | +2.649 |
| E2 | 基础 CNN | 78 | 80 | 78 | 98.33 ± 1.44 | 98.32 ± 1.45 | +2.849 |
| E3 | CNN + 行投影 | 79 | 80 | 78 | 98.75 ± 1.25 | 98.75 ± 1.25 | +3.209 |
| E4 | CNN + 列投影 | 78 | 80 | 79 | 98.75 ± 1.25 | 98.74 ± 1.26 | +2.821 |
| E5 | CNN + 双投影 | 80 | 80 | 78 | 99.17 ± 1.44 | 99.17 ± 1.45 | +3.417 |
| E6 | 双投影 + 平移 | 80 | 80 | 80 | 100.00 ± 0.00 | 100.00 ± 0.00 | +3.723 |
| C1 | CNN + 平移 | 78 | 77 | 79 | 97.50 ± 1.25 | 97.46 ± 1.29 | +1.180 |

[逐种子与均值](outputs/figures/泛化对比.csv) · [逐类 F1](outputs/figures/逐类F1.csv) · [配对差值](outputs/figures/外测配对.csv) · [完整指标与混淆矩阵](outputs/external/results.json) · [对比图 SVG](outputs/figures/01-generalization.svg)

## 双投影与平移增强

| 外测宏 F1 差值（百分点） | 种子 42 | 137 | 2026 | 均值 |
| --- | ---: | ---: | ---: | ---: |
| E5 − E2，无增强时加入双投影 | +2.525 | +0.000 | +0.000 | +0.842 |
| C1 − E2，基础 CNN 加平移 | +0.000 | -3.836 | +1.250 | -0.862 |
| E6 − C1，有增强时加入双投影 | +2.525 | +3.836 | +1.253 | +2.538 |

E6 和 C1 的差异集中在 4 张图上。C1 的前两个种子把部分 ⊂ 判成 ⊆，种子 2026 把 D-16 的 ⊃ 判成 ⊇。E6 在这些图上都判断正确。种子间结果相互关联，不能把重复预测当成独立证据。C1 是观察首轮公开结果后追加的探索性对照。

![三个种子的外测宏 F1 与配对比较](outputs/figures/02-paired.png)

## 9 张出现过误判的笔迹

共 26 次错误预测，其中 ⊃ → ⊇ 有 13 次，⊇ → ∃ 有 8 次，⊂ → ⊆ 有 5 次。B-06 和 C-05 合计占 12 次。请结合样本原图讨论，单凭预测类别无法确定错误的成因。

| 笔迹编号 | 真实 → 预测 | 误判次数 | 对应错例图 |
| --- | --- | ---: | --- |
| B-06 | ⊇ → ∃ | 7 | [E1_42](outputs/figures/E1_42/errors-01.png) · [E1_137](outputs/figures/E1_137/errors-01.png) · [E1_2026](outputs/figures/E1_2026/errors-01.png) · [E2_2026](outputs/figures/E2_2026/errors-01.png) · [E3_2026](outputs/figures/E3_2026/errors-01.png) · [E4_2026](outputs/figures/E4_2026/errors-01.png) · [E5_2026](outputs/figures/E5_2026/errors-01.png) |
| C-05 | ⊃ → ⊇ | 5 | [E1_42](outputs/figures/E1_42/errors-01.png) · [E1_137](outputs/figures/E1_137/errors-01.png) · [E1_2026](outputs/figures/E1_2026/errors-01.png) · [E2_42](outputs/figures/E2_42/errors-01.png) · [E4_42](outputs/figures/E4_42/errors-01.png) |
| D-16 | ⊃ → ⊇ | 4 | [E2_2026](outputs/figures/E2_2026/errors-01.png) · [E3_2026](outputs/figures/E3_2026/errors-01.png) · [E5_2026](outputs/figures/E5_2026/errors-01.png) · [C1_2026](outputs/figures/C1_2026/errors-01.png) |
| D-05 | ⊃ → ⊇ | 3 | [E2_42](outputs/figures/E2_42/errors-01.png) · [E3_42](outputs/figures/E3_42/errors-01.png) · [E4_42](outputs/figures/E4_42/errors-01.png) |
| B-10 | ⊂ → ⊆ | 2 | [C1_42](outputs/figures/C1_42/errors-01.png) · [C1_137](outputs/figures/C1_137/errors-01.png) |
| D-10 | ⊂ → ⊆ | 2 | [C1_42](outputs/figures/C1_42/errors-01.png) · [C1_137](outputs/figures/C1_137/errors-01.png) |
| E-16 | ⊃ → ⊇ | 1 | [E1_42](outputs/figures/E1_42/errors-01.png) |
| E-09 | ⊇ → ∃ | 1 | [E1_137](outputs/figures/E1_137/errors-01.png) |
| C-10 | ⊂ → ⊆ | 1 | [C1_137](outputs/figures/C1_137/errors-01.png) |

## 21 组逐项证据

每人分母为 16。点击组号查看 80 条预测及八类概率，图表可直接放入答辩材料。混淆矩阵的行是真实类别、列是预测类别。没有误判的组保留零错例说明图。

| 组号 | 最佳轮 | 宏 F1 | A | B | C | D | E | 图表 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [E1_42](outputs/external/E1_42.csv) | 9 | 96.230% | 16 | 15 | 15 | 16 | 15 | [矩阵](outputs/figures/E1_42/matrix.png) · [错例](outputs/figures/E1_42/errors-01.png) |
| [E1_137](outputs/external/E1_137.csv) | 8 | 96.232% | 16 | 15 | 15 | 16 | 15 | [矩阵](outputs/figures/E1_137/matrix.png) · [错例](outputs/figures/E1_137/errors-01.png) |
| [E1_2026](outputs/external/E1_2026.csv) | 8 | 97.497% | 16 | 15 | 15 | 16 | 16 | [矩阵](outputs/figures/E1_2026/matrix.png) · [错例](outputs/figures/E1_2026/errors-01.png) |
| [E2_42](outputs/external/E2_42.csv) | 16 | 97.475% | 16 | 16 | 15 | 15 | 16 | [矩阵](outputs/figures/E2_42/matrix.png) · [错例](outputs/figures/E2_42/errors-01.png) |
| [E2_137](outputs/external/E2_137.csv) | 20 | 100.000% | 16 | 16 | 16 | 16 | 16 | [矩阵](outputs/figures/E2_137/matrix.png) · [错例](outputs/figures/E2_137/errors-01.png) |
| [E2_2026](outputs/external/E2_2026.csv) | 16 | 97.497% | 16 | 15 | 16 | 15 | 16 | [矩阵](outputs/figures/E2_2026/matrix.png) · [错例](outputs/figures/E2_2026/errors-01.png) |
| [E3_42](outputs/external/E3_42.csv) | 19 | 98.747% | 16 | 16 | 16 | 15 | 16 | [矩阵](outputs/figures/E3_42/matrix.png) · [错例](outputs/figures/E3_42/errors-01.png) |
| [E3_137](outputs/external/E3_137.csv) | 19 | 100.000% | 16 | 16 | 16 | 16 | 16 | [矩阵](outputs/figures/E3_137/matrix.png) · [错例](outputs/figures/E3_137/errors-01.png) |
| [E3_2026](outputs/external/E3_2026.csv) | 16 | 97.497% | 16 | 15 | 16 | 15 | 16 | [矩阵](outputs/figures/E3_2026/matrix.png) · [错例](outputs/figures/E3_2026/errors-01.png) |
| [E4_42](outputs/external/E4_42.csv) | 17 | 97.475% | 16 | 16 | 15 | 15 | 16 | [矩阵](outputs/figures/E4_42/matrix.png) · [错例](outputs/figures/E4_42/errors-01.png) |
| [E4_137](outputs/external/E4_137.csv) | 14 | 100.000% | 16 | 16 | 16 | 16 | 16 | [矩阵](outputs/figures/E4_137/matrix.png) · [错例](outputs/figures/E4_137/errors-01.png) |
| [E4_2026](outputs/external/E4_2026.csv) | 18 | 98.747% | 16 | 15 | 16 | 16 | 16 | [矩阵](outputs/figures/E4_2026/matrix.png) · [错例](outputs/figures/E4_2026/errors-01.png) |
| [E5_42](outputs/external/E5_42.csv) | 19 | 100.000% | 16 | 16 | 16 | 16 | 16 | [矩阵](outputs/figures/E5_42/matrix.png) · [错例](outputs/figures/E5_42/errors-01.png) |
| [E5_137](outputs/external/E5_137.csv) | 20 | 100.000% | 16 | 16 | 16 | 16 | 16 | [矩阵](outputs/figures/E5_137/matrix.png) · [错例](outputs/figures/E5_137/errors-01.png) |
| [E5_2026](outputs/external/E5_2026.csv) | 16 | 97.497% | 16 | 15 | 16 | 15 | 16 | [矩阵](outputs/figures/E5_2026/matrix.png) · [错例](outputs/figures/E5_2026/errors-01.png) |
| [E6_42](outputs/external/E6_42.csv) | 16 | 100.000% | 16 | 16 | 16 | 16 | 16 | [矩阵](outputs/figures/E6_42/matrix.png) · [错例](outputs/figures/E6_42/errors-01.png) |
| [E6_137](outputs/external/E6_137.csv) | 20 | 100.000% | 16 | 16 | 16 | 16 | 16 | [矩阵](outputs/figures/E6_137/matrix.png) · [错例](outputs/figures/E6_137/errors-01.png) |
| [E6_2026](outputs/external/E6_2026.csv) | 20 | 100.000% | 16 | 16 | 16 | 16 | 16 | [矩阵](outputs/figures/E6_2026/matrix.png) · [错例](outputs/figures/E6_2026/errors-01.png) |
| [C1_42](outputs/external/C1_42.csv) | 14 | 97.475% | 16 | 15 | 16 | 15 | 16 | [矩阵](outputs/figures/C1_42/matrix.png) · [错例](outputs/figures/C1_42/errors-01.png) |
| [C1_137](outputs/external/C1_137.csv) | 19 | 96.164% | 16 | 15 | 15 | 15 | 16 | [矩阵](outputs/figures/C1_137/matrix.png) · [错例](outputs/figures/C1_137/errors-01.png) |
| [C1_2026](outputs/external/C1_2026.csv) | 20 | 98.747% | 16 | 16 | 16 | 15 | 16 | [矩阵](outputs/figures/C1_2026/matrix.png) · [错例](outputs/figures/C1_2026/errors-01.png) |

## 复核与分发

1. 只看数据时，点击上表链接即可。答辩用图见 [PNG 与 SVG 目录](outputs/figures)。[ZIP](outputs/G04-external-v1.zip) 含图表、外测记录及公开结果对照。运行代码和模型权重需要下载整个仓库。
2. 新克隆仓库后，安装依赖并双击 [打开真实笔迹外测.cmd](../../打开真实笔迹外测.cmd)，默认使用只读归档。已有本地外测工作区时优先读取该工作区。
3. 在仓库根目录运行 `python -B src/verify_external.py`。该脚本在临时目录重建输入，按 [清洗后审计清单](../clean-v1/results/audit.json) 逐组复算，核对 1,680 行概率、105 行书写者统计和 ZIP 的 79 个条目。脚本不更新归档。
4. 目录保留原始 [预览记录](preview.json)、[锁定记录](locked.json) 和 [完成摘要](complete.json)。其中 `results/` 路径统一对应 [../clean-v1/results/](../clean-v1/results/)，同一批权重只保存一份。制图清单见 [index.json](outputs/figures/index.json)。

[复现步骤](../../docs/reproduction.md) · [外测脚本](../../src/external_session.py) · [可视化面板](../../tools/external_panel.py) · [导出程序](../../src/external_figures.py) · [数据使用边界](../../data/handwriting/README.md#使用边界)
