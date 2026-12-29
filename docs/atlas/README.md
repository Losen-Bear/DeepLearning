# 训练与评估图集

**42 组实验，840 条逐轮记录，230 张 PNG，另附 20 份 SVG。** 每组都保留 20 轮训练过程及最佳权重的公开评估。图片为 2400 × 1350，适配 16∶9。SVG 中的文字已转为路径，分歧样本图内嵌原始像素。

在 GitHub 点击下表查看原图。下载项目后双击本目录的 [index.html](index.html)，可以离线切换模型、种子、训练阶段和图片类型。原始数据版本为 [7f8588c](https://github.com/Losen-Bear/DeepLearning/tree/7f8588c98df1566ba2101242a714fe24b135a622/)。对应的 [逐轮原值](epochs.csv)保留全部 840 行，[运行清单](runs.csv)记录输入、训练代码和权重摘要。所有指标均从已保存的日志或预测重绘，图中有四舍五入。

## 论文和答辩选图

建议按 01 数据划分、02 裁定示例、03 配置、E6 曲线、04 公共测试、05 消融、06 清洗变化、07 类别短板的顺序讲解。说明准确率和宏 F1 的区别，并保留三种随机种子的波动。详细数值、错例和概率图适合放在附录。

| 主题 | 幻灯片用图 | 论文排版 |
| --- | --- | --- |
| 数据划分与人工清洗 | [PNG](overview/01-split.png) | [SVG](overview/01-split.svg) |
| 28 张分歧图与最终裁定 | [PNG](overview/02-review.png) | [SVG](overview/02-review.svg) |
| 七种模型与训练配置 | [PNG](overview/03-design.png) | [SVG](overview/03-design.svg) |
| 两轮准确率与宏 F1 | [PNG](overview/04-public.png) | [SVG](overview/04-public.svg) |
| 清洗后消融对照 | [PNG](overview/05-ablation.png) | [SVG](overview/05-ablation.svg) |
| 逐组宏 F1 变化 | [PNG](overview/06-change.png) | [SVG](overview/06-change.svg) |
| 清洗后逐类 F1 | [PNG](overview/07-labels.png) | [SVG](overview/07-labels.svg) |
| 四对符号互判 | [PNG](overview/08-confusion.png) | [SVG](overview/08-confusion.svg) |
| 最佳轮次与训练时长 | [PNG](overview/09-selection.png) | [SVG](overview/09-selection.svg) |
| 两轮数据与权重审计 | [PNG](overview/10-audit.png) | [SVG](overview/10-audit.svg) |
| E1 的两轮学习曲线 | [PNG](overview/model-E1.png) | [SVG](overview/model-E1.svg) |
| E2 的两轮学习曲线 | [PNG](overview/model-E2.png) | [SVG](overview/model-E2.svg) |
| E3 的两轮学习曲线 | [PNG](overview/model-E3.png) | [SVG](overview/model-E3.svg) |
| E4 的两轮学习曲线 | [PNG](overview/model-E4.png) | [SVG](overview/model-E4.svg) |
| E5 的两轮学习曲线 | [PNG](overview/model-E5.png) | [SVG](overview/model-E5.svg) |
| E6 的两轮学习曲线 | [PNG](overview/model-E6.png) | [SVG](overview/model-E6.svg) |
| C1 的两轮学习曲线 | [PNG](overview/model-C1.png) | [SVG](overview/model-C1.svg) |
| 种子 42 的逐组配对结果 | [PNG](overview/seed-42.png) | [SVG](overview/seed-42.svg) |
| 种子 137 的逐组配对结果 | [PNG](overview/seed-137.png) | [SVG](overview/seed-137.svg) |
| 种子 2026 的逐组配对结果 | [PNG](overview/seed-2026.png) | [SVG](overview/seed-2026.svg) |

## 图像证据的范围

- 横轴对应 1–20 轮。训练损失和准确率在每个批次更新前计算，按样本数加权。验证指标在该轮结束后计算。虚线标记验证宏 F1 最高的权重，同分取验证损失较低者。训练仍完成 20 轮。
- 单轮耗时由日志累计秒数作差得到，包含该间隔的验证等开销。不同软件环境、并发及机器负载会影响耗时。
- 每组的混淆矩阵、全部错例和预测概率都来自选中权重。两轮共 35,616 条测试预测，1,038 次误判。不同模型反复使用同一组 848 张图，图中编号可在逐图 CSV 检索。
- 日志没有逐批指标、训练集宏 F1 或逐轮测试结果。图表只呈现已记录数据及注明的派生值，并非原始屏幕截图。80 张真实笔迹未参与这些实验。
- 公开符号图来自 Martin Thoma 的 [HASYv2](https://zenodo.org/records/259444)，衍生数据库沿用 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)。

## 逐组原图

### 首轮

| 配置与种子 | 曲线 | 20 轮记录 | 公开测试 | 错例 | 测试概率 | 最佳轮 |
| --- | --- | --- | --- | --- | --- | ---: |
| E1_42 | [训练曲线](first/E1_42/01-curves.png) | [逐轮数值](first/E1_42/02-epochs.png) | [混淆矩阵](first/E1_42/03-test.png) | [全部错例](first/E1_42/04-errors.png) | [预测概率](first/E1_42/05-probabilities.png) | 11 |
| E1_137 | [训练曲线](first/E1_137/01-curves.png) | [逐轮数值](first/E1_137/02-epochs.png) | [混淆矩阵](first/E1_137/03-test.png) | [全部错例](first/E1_137/04-errors.png) | [预测概率](first/E1_137/05-probabilities.png) | 10 |
| E1_2026 | [训练曲线](first/E1_2026/01-curves.png) | [逐轮数值](first/E1_2026/02-epochs.png) | [混淆矩阵](first/E1_2026/03-test.png) | [全部错例](first/E1_2026/04-errors.png) | [预测概率](first/E1_2026/05-probabilities.png) | 10 |
| E2_42 | [训练曲线](first/E2_42/01-curves.png) | [逐轮数值](first/E2_42/02-epochs.png) | [混淆矩阵](first/E2_42/03-test.png) | [全部错例](first/E2_42/04-errors.png) | [预测概率](first/E2_42/05-probabilities.png) | 12 |
| E2_137 | [训练曲线](first/E2_137/01-curves.png) | [逐轮数值](first/E2_137/02-epochs.png) | [混淆矩阵](first/E2_137/03-test.png) | [全部错例](first/E2_137/04-errors.png) | [预测概率](first/E2_137/05-probabilities.png) | 18 |
| E2_2026 | [训练曲线](first/E2_2026/01-curves.png) | [逐轮数值](first/E2_2026/02-epochs.png) | [混淆矩阵](first/E2_2026/03-test.png) | [全部错例](first/E2_2026/04-errors.png) | [预测概率](first/E2_2026/05-probabilities.png) | 19 |
| E3_42 | [训练曲线](first/E3_42/01-curves.png) | [逐轮数值](first/E3_42/02-epochs.png) | [混淆矩阵](first/E3_42/03-test.png) | [全部错例](first/E3_42/04-errors.png) | [预测概率](first/E3_42/05-probabilities.png) | 17 |
| E3_137 | [训练曲线](first/E3_137/01-curves.png) | [逐轮数值](first/E3_137/02-epochs.png) | [混淆矩阵](first/E3_137/03-test.png) | [全部错例](first/E3_137/04-errors.png) | [预测概率](first/E3_137/05-probabilities.png) | 13 |
| E3_2026 | [训练曲线](first/E3_2026/01-curves.png) | [逐轮数值](first/E3_2026/02-epochs.png) | [混淆矩阵](first/E3_2026/03-test.png) | [全部错例](first/E3_2026/04-errors.png) | [预测概率](first/E3_2026/05-probabilities.png) | 19 |
| E4_42 | [训练曲线](first/E4_42/01-curves.png) | [逐轮数值](first/E4_42/02-epochs.png) | [混淆矩阵](first/E4_42/03-test.png) | [全部错例](first/E4_42/04-errors.png) | [预测概率](first/E4_42/05-probabilities.png) | 17 |
| E4_137 | [训练曲线](first/E4_137/01-curves.png) | [逐轮数值](first/E4_137/02-epochs.png) | [混淆矩阵](first/E4_137/03-test.png) | [全部错例](first/E4_137/04-errors.png) | [预测概率](first/E4_137/05-probabilities.png) | 17 |
| E4_2026 | [训练曲线](first/E4_2026/01-curves.png) | [逐轮数值](first/E4_2026/02-epochs.png) | [混淆矩阵](first/E4_2026/03-test.png) | [全部错例](first/E4_2026/04-errors.png) | [预测概率](first/E4_2026/05-probabilities.png) | 19 |
| E5_42 | [训练曲线](first/E5_42/01-curves.png) | [逐轮数值](first/E5_42/02-epochs.png) | [混淆矩阵](first/E5_42/03-test.png) | [全部错例](first/E5_42/04-errors.png) | [预测概率](first/E5_42/05-probabilities.png) | 19 |
| E5_137 | [训练曲线](first/E5_137/01-curves.png) | [逐轮数值](first/E5_137/02-epochs.png) | [混淆矩阵](first/E5_137/03-test.png) | [全部错例](first/E5_137/04-errors.png) | [预测概率](first/E5_137/05-probabilities.png) | 13 |
| E5_2026 | [训练曲线](first/E5_2026/01-curves.png) | [逐轮数值](first/E5_2026/02-epochs.png) | [混淆矩阵](first/E5_2026/03-test.png) | [全部错例](first/E5_2026/04-errors.png) | [预测概率](first/E5_2026/05-probabilities.png) | 19 |
| E6_42 | [训练曲线](first/E6_42/01-curves.png) | [逐轮数值](first/E6_42/02-epochs.png) | [混淆矩阵](first/E6_42/03-test.png) | [全部错例](first/E6_42/04-errors.png) | [预测概率](first/E6_42/05-probabilities.png) | 19 |
| E6_137 | [训练曲线](first/E6_137/01-curves.png) | [逐轮数值](first/E6_137/02-epochs.png) | [混淆矩阵](first/E6_137/03-test.png) | [全部错例](first/E6_137/04-errors.png) | [预测概率](first/E6_137/05-probabilities.png) | 18 |
| E6_2026 | [训练曲线](first/E6_2026/01-curves.png) | [逐轮数值](first/E6_2026/02-epochs.png) | [混淆矩阵](first/E6_2026/03-test.png) | [全部错例](first/E6_2026/04-errors.png) | [预测概率](first/E6_2026/05-probabilities.png) | 20 |
| C1_42 | [训练曲线](first/C1_42/01-curves.png) | [逐轮数值](first/C1_42/02-epochs.png) | [混淆矩阵](first/C1_42/03-test.png) | [全部错例](first/C1_42/04-errors.png) | [预测概率](first/C1_42/05-probabilities.png) | 19 |
| C1_137 | [训练曲线](first/C1_137/01-curves.png) | [逐轮数值](first/C1_137/02-epochs.png) | [混淆矩阵](first/C1_137/03-test.png) | [全部错例](first/C1_137/04-errors.png) | [预测概率](first/C1_137/05-probabilities.png) | 14 |
| C1_2026 | [训练曲线](first/C1_2026/01-curves.png) | [逐轮数值](first/C1_2026/02-epochs.png) | [混淆矩阵](first/C1_2026/03-test.png) | [全部错例](first/C1_2026/04-errors.png) | [预测概率](first/C1_2026/05-probabilities.png) | 19 |

### 清洗后

| 配置与种子 | 曲线 | 20 轮记录 | 公开测试 | 错例 | 测试概率 | 最佳轮 |
| --- | --- | --- | --- | --- | --- | ---: |
| E1_42 | [训练曲线](clean/E1_42/01-curves.png) | [逐轮数值](clean/E1_42/02-epochs.png) | [混淆矩阵](clean/E1_42/03-test.png) | [全部错例](clean/E1_42/04-errors.png) | [预测概率](clean/E1_42/05-probabilities.png) | 9 |
| E1_137 | [训练曲线](clean/E1_137/01-curves.png) | [逐轮数值](clean/E1_137/02-epochs.png) | [混淆矩阵](clean/E1_137/03-test.png) | [全部错例](clean/E1_137/04-errors.png) | [预测概率](clean/E1_137/05-probabilities.png) | 8 |
| E1_2026 | [训练曲线](clean/E1_2026/01-curves.png) | [逐轮数值](clean/E1_2026/02-epochs.png) | [混淆矩阵](clean/E1_2026/03-test.png) | [全部错例](clean/E1_2026/04-errors.png) | [预测概率](clean/E1_2026/05-probabilities.png) | 8 |
| E2_42 | [训练曲线](clean/E2_42/01-curves.png) | [逐轮数值](clean/E2_42/02-epochs.png) | [混淆矩阵](clean/E2_42/03-test.png) | [全部错例](clean/E2_42/04-errors.png) | [预测概率](clean/E2_42/05-probabilities.png) | 16 |
| E2_137 | [训练曲线](clean/E2_137/01-curves.png) | [逐轮数值](clean/E2_137/02-epochs.png) | [混淆矩阵](clean/E2_137/03-test.png) | [全部错例](clean/E2_137/04-errors.png) | [预测概率](clean/E2_137/05-probabilities.png) | 20 |
| E2_2026 | [训练曲线](clean/E2_2026/01-curves.png) | [逐轮数值](clean/E2_2026/02-epochs.png) | [混淆矩阵](clean/E2_2026/03-test.png) | [全部错例](clean/E2_2026/04-errors.png) | [预测概率](clean/E2_2026/05-probabilities.png) | 16 |
| E3_42 | [训练曲线](clean/E3_42/01-curves.png) | [逐轮数值](clean/E3_42/02-epochs.png) | [混淆矩阵](clean/E3_42/03-test.png) | [全部错例](clean/E3_42/04-errors.png) | [预测概率](clean/E3_42/05-probabilities.png) | 19 |
| E3_137 | [训练曲线](clean/E3_137/01-curves.png) | [逐轮数值](clean/E3_137/02-epochs.png) | [混淆矩阵](clean/E3_137/03-test.png) | [全部错例](clean/E3_137/04-errors.png) | [预测概率](clean/E3_137/05-probabilities.png) | 19 |
| E3_2026 | [训练曲线](clean/E3_2026/01-curves.png) | [逐轮数值](clean/E3_2026/02-epochs.png) | [混淆矩阵](clean/E3_2026/03-test.png) | [全部错例](clean/E3_2026/04-errors.png) | [预测概率](clean/E3_2026/05-probabilities.png) | 16 |
| E4_42 | [训练曲线](clean/E4_42/01-curves.png) | [逐轮数值](clean/E4_42/02-epochs.png) | [混淆矩阵](clean/E4_42/03-test.png) | [全部错例](clean/E4_42/04-errors.png) | [预测概率](clean/E4_42/05-probabilities.png) | 17 |
| E4_137 | [训练曲线](clean/E4_137/01-curves.png) | [逐轮数值](clean/E4_137/02-epochs.png) | [混淆矩阵](clean/E4_137/03-test.png) | [全部错例](clean/E4_137/04-errors.png) | [预测概率](clean/E4_137/05-probabilities.png) | 14 |
| E4_2026 | [训练曲线](clean/E4_2026/01-curves.png) | [逐轮数值](clean/E4_2026/02-epochs.png) | [混淆矩阵](clean/E4_2026/03-test.png) | [全部错例](clean/E4_2026/04-errors.png) | [预测概率](clean/E4_2026/05-probabilities.png) | 18 |
| E5_42 | [训练曲线](clean/E5_42/01-curves.png) | [逐轮数值](clean/E5_42/02-epochs.png) | [混淆矩阵](clean/E5_42/03-test.png) | [全部错例](clean/E5_42/04-errors.png) | [预测概率](clean/E5_42/05-probabilities.png) | 19 |
| E5_137 | [训练曲线](clean/E5_137/01-curves.png) | [逐轮数值](clean/E5_137/02-epochs.png) | [混淆矩阵](clean/E5_137/03-test.png) | [全部错例](clean/E5_137/04-errors.png) | [预测概率](clean/E5_137/05-probabilities.png) | 20 |
| E5_2026 | [训练曲线](clean/E5_2026/01-curves.png) | [逐轮数值](clean/E5_2026/02-epochs.png) | [混淆矩阵](clean/E5_2026/03-test.png) | [全部错例](clean/E5_2026/04-errors.png) | [预测概率](clean/E5_2026/05-probabilities.png) | 16 |
| E6_42 | [训练曲线](clean/E6_42/01-curves.png) | [逐轮数值](clean/E6_42/02-epochs.png) | [混淆矩阵](clean/E6_42/03-test.png) | [全部错例](clean/E6_42/04-errors.png) | [预测概率](clean/E6_42/05-probabilities.png) | 16 |
| E6_137 | [训练曲线](clean/E6_137/01-curves.png) | [逐轮数值](clean/E6_137/02-epochs.png) | [混淆矩阵](clean/E6_137/03-test.png) | [全部错例](clean/E6_137/04-errors.png) | [预测概率](clean/E6_137/05-probabilities.png) | 20 |
| E6_2026 | [训练曲线](clean/E6_2026/01-curves.png) | [逐轮数值](clean/E6_2026/02-epochs.png) | [混淆矩阵](clean/E6_2026/03-test.png) | [全部错例](clean/E6_2026/04-errors.png) | [预测概率](clean/E6_2026/05-probabilities.png) | 20 |
| C1_42 | [训练曲线](clean/C1_42/01-curves.png) | [逐轮数值](clean/C1_42/02-epochs.png) | [混淆矩阵](clean/C1_42/03-test.png) | [全部错例](clean/C1_42/04-errors.png) | [预测概率](clean/C1_42/05-probabilities.png) | 14 |
| C1_137 | [训练曲线](clean/C1_137/01-curves.png) | [逐轮数值](clean/C1_137/02-epochs.png) | [混淆矩阵](clean/C1_137/03-test.png) | [全部错例](clean/C1_137/04-errors.png) | [预测概率](clean/C1_137/05-probabilities.png) | 19 |
| C1_2026 | [训练曲线](clean/C1_2026/01-curves.png) | [逐轮数值](clean/C1_2026/02-epochs.png) | [混淆矩阵](clean/C1_2026/03-test.png) | [全部错例](clean/C1_2026/04-errors.png) | [预测概率](clean/C1_2026/05-probabilities.png) | 20 |

## 复核与重新绘制

从仓库根目录安装依赖和中文字体（微软雅黑或 Noto Sans CJK SC），依次执行以下命令。复核命令不需要重新训练或外测。重绘会更新本图集，不写入训练目录。绘图时不同系统的字体、压缩方式可能影响文件字节。

~~~bash
python -B src/audit.py
python -B src/verify_clean.py
python -B src/atlas.py --check
python -B src/atlas.py
~~~
