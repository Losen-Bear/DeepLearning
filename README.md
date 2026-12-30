# 一笔之差 · 手写数学符号识别

**深度学习课程第 4 组** · MiniDL 0.2.0 · HASYv2 第 6 折 · 八类单符号分类

手写的 **⊂** 和 **⊆** 只差一条底横。把字缩到 24 × 24 像素，再做两次池化，这条短横还够显眼吗？我们给卷积网络增加了一条路径，直接统计输入图像每行、每列的笔迹强度，再通过对照实验检验这条路径的作用。

**主要发现**　重训后，我们在固定的 848 张公开测试图上比较了两种模型。双投影加平移增强的 E6 与只加平移增强的 C1，平均宏 F1 仅差约 0.005 个百分点。换到 5 人按提示书写的 80 张笔迹上，E6 在三个种子下均为 80/80，平均宏 F1 高出 C1 **2.538 个百分点**。优势集中在 4 张图，尚不能推断换一批人也能达到满分。

[实验流程](#实验流程) · [模型与对照](#模型与对照) · [训练与选轮](#训练与选轮) · [人工清洗与重训](#人工清洗与重训) · [独立外测](#独立外测) · [结果总表](#结果总表) · [错误案例](#错误案例) · [快速开始](#快速开始) · [项目结构](#项目结构)

![四个手写符号的灰度图与投影。绿色条表示各行的笔迹强度，蓝色条表示各列的笔迹强度。](results/figures/行列投影示意.png)

*右侧绿色条显示行均值，上方蓝色条显示列均值。底部多一横，通常会让相应几行的均值升高。图像来自 Martin Thoma 的 [HASYv2](https://zenodo.org/records/259444)。*

## 组员阅读指南

| 你想做什么 | 从这里开始 | 看完应能回答 |
| --- | --- | --- |
| 第一次了解项目 | [实验流程](#实验流程) → [七种配置](#模型与对照) → [结果总表](#结果总表) | 为什么训练 42 次？为什么外测只用 21 份权重？ |
| 准备课堂演示 | [训练回放](#可视化训练面板) → [外测面板](#真实笔迹外测面板) → [D-16 错例](#错误案例) | 怎样选择权重？两个模型如何判断同一张图？ |
| 写报告或准备答辩 | [数据与划分](#数据与划分) · [清洗报告](experiments/clean-v1/README.md) · [泛化分析](experiments/generalization/README.md) · [图集](#论文与答辩图集) | 哪些结论有对照支持？哪些还需新数据验证？ |
| 复核或重跑 | [快速开始](#快速开始) · [复核已发布结果](#复核已发布结果) · [重新训练](#重新训练) | 如何核对归档？怎样避免覆盖原实验？ |

## 实验流程

分类器接收一张只含一个手写符号的图像，输出八个类别的分数和预测类别。任务范围限定为单符号识别，整页切分、公式结构和语义解析均在范围之外。

```mermaid
flowchart TD
    A["HASYv2 第 6 折 · 八类"] --> B["原始训练集 6,867 张"]
    A --> V["固定验证集 764 张"]
    A --> T["固定公开测试集 848 张"]
    B --> C["首轮训练 21 组"]
    V -->|选轮| C
    C --> D["首轮公开评估"]
    T --> D
    B --> E["抽检 800 张 · 复标 28 张"]
    E --> F["清洗后训练集 6,854 张"]
    F --> G["重训 21 组"]
    V -->|选轮| G
    G --> H["重训后公开评估"]
    T --> H
    D --> I["同配置同种子比较清洗前后"]
    H --> I
    H --> J["锁定重训权重与评估指标"]
    K["5 人采集与盲审 · 80 张"] --> L["独立外测"]
    J --> L
    H --> M["比较跨来源表现与错例"]
    L --> M
```

**两轮训练，三个实验阶段。** 每轮各跑 7 种配置 × 3 个随机种子，共 42 次训练、840 个训练轮次。第三阶段只加载清洗后的 21 份权重做推理。组名 `E6_2026` 表示模型配置 E6、随机种子 2026，所在目录决定它属于首轮还是重训。

| 阶段 | 这一阶段回答的问题 | 输出与证据 |
| --- | --- | --- |
| ① 建立公开基准 | 从 MLP 换成 CNN 后效果如何？投影、平移各有什么作用？ | [首轮日志与权重](results/runs) · [逐图预测](results/public) |
| ② 人工清洗后重训 | 复核可疑标签后，相同配置在相同测试图上的表现怎样变化？ | [裁定原件](data/annotations/H6-94F7C3667A) · [21 组配对表](experiments/clean-v1/results/paired.csv) |
| ③ 独立外测 | 固定模型后，换成同学实际书写的笔迹还能识别吗？ | [锁定清单](experiments/external-v1/locked.json) · [外测报告](experiments/external-v1/README.md) · [错例分析](experiments/generalization/README.md) |

## 数据与划分

### 为什么选这八类

| 类别编号 | 符号 | 区分线索 | 公开测试量 |
| --- | --- | --- | ---: |
| 0、1 | ∈、∉ | 斜杠是否穿过主体 | 230、131 |
| 2、3 | ⊂、⊆ | 开口向右，底部是否另有横线 | 77、158 |
| 4、5 | ⊃、⊇ | 开口向左，底部是否另有横线 | 41、40 |
| 6、7 | ∃、∄ | 否定斜杠是否清晰，是否与横线粘连 | 140、31 |

[预处理程序](src/prepare.py)从 HASYv2 第 6 折取出这八类共 8,479 张图片，保留官方测试集中的 848 张。从剩余 7,631 张按类分层，用种子 `20261226` 留出 764 张作验证，其余 6,867 张用于首轮训练。这里只报告这一折的结果。

1. **统一输入。** 将 32 × 32 灰度图反相，以笔迹强度大于 32 的像素确定边界。裁剪后等比例缩放，长边为 20 像素，居中放入 24 × 24 画布。读入模型时除以 255，得到形状为 `[批量, 1, 24, 24]` 的输入。
2. **检查数据。** 检查空白、异常灰度、相同像素和冲突标签。首轮[检查记录](results/data.json)显示自动剔除 0 张。模糊笔画和语义错标仍要靠人工抽检。
3. **固定用途。** 训练集更新模型参数，验证集选择权重，公开测试集比较模型。人工清洗只触及训练集。自采笔迹在外测前单独保管，不参与训练、选轮或调参。

[类别分布与预处理细节](docs/experiments.md#数据集来源与划分) · [原始输入清单](data/hasy8/manifest.csv) · [清洗后清单](experiments/clean-v1/data/hasy8/manifest.csv)

## 模型与对照

### 第 4 组的算子如何参与分类

课程各组共同实现 [MiniDL](MiniDL)。第 4 组负责[矩阵与形状操作](MiniDL/docs/tasks/G04.md)，涵盖矩阵乘法、归约、形状变换、拆拼、索引及对应的反向传播。分类器在 [`SymbolNet.forward`](src/train.py) 中直接使用了这些操作。数值计算在 CPU 上完成，训练、自动微分、推理和 Adam 更新均由 MiniDL 执行。

| E6 的计算路径 | 做了什么 | 每张图的输出 |
| --- | --- | --- |
| 卷积主干 | 两次执行 3 × 3 卷积、ReLU 和 2 × 2 最大池化，通道数依次为 8、16 | 1 × 24 × 24 → 8 × 11 × 11 → 16 × 4 × 4 |
| 展平 | `reshape` 把卷积特征排成向量 | 256 维 |
| 行列投影 | 从原始输入出发。`mean(axis=3)` 沿宽度求每行均值，`mean(axis=2)` 沿高度求每列均值 | 24 维行投影 + 24 维列投影 |
| 特征融合 | `concat` 沿特征轴拼接卷积和投影向量 | 256 + 24 + 24 = 304 维 |
| 分类头 | 全连接、ReLU、全连接。推理时对分数做 Softmax，取最大值对应的类别 | 304 → 64 → 8 |

投影保留笔画在各行、各列的分布，但会丢失局部方向。例如两张 2 × 2 图分别只点亮主对角线和副对角线，各行、各列的均值却同为 0.5。卷积分支可以补充这种空间信息。反向传播时，拼接操作先把梯度按原维度拆回各分支，均值操作再把梯度均分给参与计算的像素。

[本组算子实现](MiniDL/minidl/components/g04_matrix) · [框架单元测试](MiniDL/tests/groups/test_g04.py) · [投影与梯度推导](docs/experiments.md#模型原理) · [手算与程序核对](src/check_math.py)

### 七种配置分别验证什么

| 编号 | 模型配置 | 有效参数量 | 与谁比较、看什么 |
| --- | --- | ---: | --- |
| E1 | 多层感知机 MLP，576 → 32 → 8 | 18,728 | 将像素直接展平，作为基础参照 |
| E2 | 基础 CNN | 18,216 | 对照 E1，考察引入卷积结构后的表现 |
| E3 | CNN + 行投影 | 19,752 | 对照 E2，观察每行的笔迹强度能否提供帮助 |
| E4 | CNN + 列投影 | 19,752 | 对照 E2，观察每列的笔迹强度能否提供帮助 |
| E5 | CNN + 行列双投影 | 21,288 | 对照 E2、E3、E4，检验两种投影组合后的表现 |
| E6 | CNN + 双投影 + 平移增强 | 21,288 | 对照 E5，单独观察平移增强的作用 |
| C1 | CNN + 平移增强 | 18,216 | 对照 E2 看平移，对照 E6 看同样增强下的双投影 |

**为什么要补做 C1？** 如果只比较 E6 和 E2，投影与平移同时发生变化，无法区分两者的贡献。C1 在看过首轮 E1–E6 的公开结果后追加，属于探索性对照。训练时，E6 和 C1 将图像沿水平、垂直方向各随机移动 −1、0 或 1 像素，空白处补零。验证和测试不做随机平移。

所有 CNN 都保留 304 维分类头，未启用的投影位置填零，使同一种子下的对应层具有相同初始参数。每个 CNN 共 21,288 个参数，填零位置对应的连接梯度为零，所以上表另外列出有效参数量。

## 训练与选轮

每种配置使用 `42`、`137`、`2026` 三个种子。每次训练 20 轮，批量大小 64，学习率 0.001。每个批次依次清空梯度、前向计算、计算交叉熵损失、反向传播、检查梯度、执行 Adam 更新。每轮结束后在验证集上评估。

**选轮规则**　优先保存验证集宏 F1 最高的权重。宏 F1 相同时，优先选择验证损失更低的轮次。训练完毕后重新加载 `best.npz` 检查分数，再由[公开评估程序](src/evaluate.py)生成逐图预测。

### 可视化训练面板

用 [`E2_42` 首轮日志](results/runs/E2_42/history.json)可以解释一个常见疑问。为什么跑了 20 轮，却保留第 12 轮？

![首轮 E2_42 的训练损失和验证宏 F1，第 12 轮验证宏 F1 最高。](docs/figures/E2_42-replay.svg)

第 12 到第 20 轮，训练损失从 **0.0694 降至 0.0387**，验证宏 F1 却从 **98.66% 降至 97.73%**。模型对训练集拟合得更好，验证集表现却回落了。按选轮规则，[首轮配置](results/runs/E2_42/config.json)记录的最佳轮是 12，[重训配置](experiments/clean-v1/results/runs/E2_42/config.json)则是 16。

安装依赖后，运行 `python -B tools/training_panel.py` 或双击 [打开训练面板.cmd](打开训练面板.cmd)。面板与命令行共用训练、评估和审计脚本。

| 操作 | 面板行为 |
| --- | --- |
| 回放首轮 | 选 E2、种子 42，点击「回放首轮」。悬停可查逐轮数值。新克隆的仓库即使没有重训工作区也可回放。 |
| 开始单组训练 | 先按[重新训练](#重新训练)生成清洗副本。面板逐轮更新损失、准确率、验证宏 F1 和当前最佳轮。 |
| 补齐 21 组 | 串行执行，跳过已核验的组。点击「本组结束后暂停」可在组间暂停，之后继续剩余任务。 |
| 公开评估与审计 | 全部 21 组验证通过后启用。在同一批 848 张图上评估，重新加载权重复算逐图结果。 |

## 人工清洗与重训

我们只抽检首轮训练集。每类无放回抽取 100 张，合计 800 张，平均分成 5 份。公开数据的 P、R 编号分别指初标包和复标包，与外测书写者 A–E 的代号相互独立。

| 步骤 | 组内操作 | 处理结果 |
| --- | --- | --- |
| 初标 | 5 人分别打开[盲标页](tools/annotation/组员盲标)，每人判断 160 张。看不清时可以选「无法辨认」。 | 772 张与原标一致，13 张选了其他类，15 张无法辨认 |
| 复标 | 负责人[汇总初标](tools/annotation/汇总与清洗/G04-负责人汇总与清洗.html)，把有分歧的图交给另一人[独立复标](tools/annotation/review)。 | 28 张全部复标，保留 [P01–P05 与 R01–R05 结果](tools/annotation/结果) |
| 裁定 | 负责人对照字形和两轮判断，在[裁定工作台](tools/annotation/汇总与清洗/G04-第二轮复标与人工裁定.html)记录理由。模型预测不参与裁定。 | 分歧中 8 张保留、7 张改标、13 张剔除，待裁定 0 张 |
| 生成副本 | [清洗程序](src/clean.py)按图像 ID 应用[正式决定](data/annotations/H6-94F7C3667A/G04-训练集清洗决定.json)，验证与测试数组保持不变。 | 抽检样本中保留原标 780 张。改标不减少数量，因此新训练集为 6,867 − 13 = **6,854 张** |
| 配对重训 | 保持配置和种子一致，重新训练 21 组。每组与首轮对应的同一组比较。 | [变更清单](data/annotations/H6-94F7C3667A/G04-仅训练集变更.csv) · [逐组配对结果](experiments/clean-v1/results/paired.csv) |

**怎样读配对表？** 以 `E2_42` 为例，首轮答对 827 张，重训后答对 825 张。其中 2 张从错变对，4 张从对变错，净减少 2 张。保留逐图记录，才能看清相同总分背后是否有不同错误。

> **复核提示**　772/800 = 96.50% 是等量抽检的初标一致率，不能据此估计整个训练集的错标率。`v2-126500.png` 和 `v2-61779.png` 的初标与导出理由存在文字差异，详见[记录核对](data/annotations/H6-94F7C3667A/README.md#记录核对)。归档保留原记录，训练遵循最终裁定。

## 独立外测

1. **采集。** 5 位书写者使用[离线采集页](tools/collector/index.html)，每人按不同顺序写两轮八类符号，共 16 张。5 份原件与 5 份复核件对应同一批 **80 张**图。
2. **盲审与去重。** 由另一位组员按 A → B → C → D → E → A 的顺序独立判断。[收件程序](src/collect.py)核对会话、轨迹、标签和像素重复，把轨迹绘制为与公开集相同尺寸的灰度图。80 张全部通过，每类 10 张。盲审通过只说明样本符合收件条件。
3. **锁定。** 在运行模型前核对[权重、输入与指标清单](experiments/external-v1/locked.json)。主指标为宏 F1，辅助指标为准确率。复用清洗后公开测试的全部 21 份权重，外测期间不更新参数。
4. **预测与归档。** 每组对 80 张图输出八类概率，合计 1,680 条预测。保留[逐图结果](experiments/external-v1/outputs/external)、[逐人统计](experiments/external-v1/outputs/external/by-writer.csv)、[逐类 F1](experiments/external-v1/outputs/figures/逐类F1.csv)、[混淆矩阵与错例](experiments/external-v1/outputs/figures)和[外测 ZIP](experiments/external-v1/outputs/G04-external-v1.zip)。

### 真实笔迹外测面板

运行 `python -B tools/external_panel.py`，也可以从训练面板点击「真实笔迹外测」或双击 [打开真实笔迹外测.cmd](打开真实笔迹外测.cmd)。新克隆时默认加载只读归档。如果已有 `workspaces/external-v1`，面板优先显示本地记录。要专门核对发布版，运行 `python -B src/verify_external.py`。

**推荐演示路线**　先在「泛化对比」中看 E6 与 C1 的同种子差值，再进入「笔迹与预测」，选择 `C1_2026` 和书写者 D，筛选「仅错例」。查看 D-16 后取消错例筛选，切换到 `E6_2026` 查看同一张图。最后在「混淆矩阵」中观察真实类别与预测类别的对应关系。

## 结果总表

准确率回答“所有图中答对了多少”。宏 F1 先对每个类别计算精确率和召回率的调和平均，再把八个 F1 等权平均。公开测试中 `∈` 有 230 张，`∄` 只有 31 张，因此宏 F1 有助于看清少数类的表现。

表中每项指标先按种子分别计算，再取三次运行的平均值，单位为 **%**。首轮与重训均使用相同的 848 张公开测试图，外测使用 80 张自采笔迹。跨来源比较复用重训权重。表中保留两位小数，下文差值由未舍入值计算。

| 配置 | 首轮准确率 | 首轮宏 F1 | 重训准确率 | 重训宏 F1 | 外测准确率 | 外测宏 F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 · MLP | 95.28 | 93.93 | 95.32 | 94.00 | 96.67 | 96.65 |
| E2 · CNN | 97.41 | 96.12 | 97.01 | 95.47 | 98.33 | 98.32 |
| E3 · 行投影 | 97.56 | 96.26 | 97.17 | 95.54 | 98.75 | 98.75 |
| E4 · 列投影 | 97.25 | 96.02 | 97.33 | 95.92 | 98.75 | 98.74 |
| E5 · 双投影 | 97.29 | 95.91 | 97.25 | 95.75 | 99.17 | 99.17 |
| E6 · 双投影 + 平移 | 97.60 | 96.38 | 97.60 | 96.28 | 100.00 | 100.00 |
| C1 · CNN + 平移 | 97.56 | 96.44 | 97.56 | 96.28 | 97.50 | 97.46 |

数据来源 · [首轮汇总](results/public/summary.csv) · [重训汇总](experiments/clean-v1/results/public/summary.csv) · [外测汇总](experiments/external-v1/outputs/external/summary.csv) · [均值与样本标准差](experiments/generalization/models.csv) · [按种子配对](experiments/generalization/pairs.csv)

<details>
<summary>展开查看三个种子之间的波动与清洗前后差值</summary>

下表的标准差以百分点为单位，使用三个种子的样本标准差。差值按同一配置的重训公开宏 F1 减去首轮公开宏 F1 计算。不同种子反映训练波动，不能把测试样本量扩大三倍。

| 配置 | 首轮宏 F1 标准差 | 重训宏 F1 标准差 | 外测宏 F1 标准差 | 重训相对首轮的变化 |
| --- | ---: | ---: | ---: | ---: |
| E1 | 0.498 | 0.520 | 0.731 | +0.078 |
| E2 | 0.050 | 0.772 | 1.452 | -0.645 |
| E3 | 0.087 | 0.832 | 1.252 | -0.722 |
| E4 | 0.334 | 0.232 | 1.263 | -0.098 |
| E5 | 0.092 | 0.548 | 1.445 | -0.157 |
| E6 | 0.181 | 0.466 | 0.000 | -0.100 |
| C1 | 0.168 | 0.324 | 1.292 | -0.158 |

</details>

![清洗后的七种配置在公开测试与真实笔迹上的准确率和宏 F1 对比](experiments/external-v1/outputs/figures/01-generalization.png)

### 如何解释结果

| 研究问题 | 观察与解释 |
| --- | --- |
| CNN 的效果如何？ | 首轮 E2 相比 E1，平均宏 F1 提高约 **2.19 个百分点**。重训后仍高于 E1。 |
| 平移增强有帮助吗？ | 重训后，C1 比 E2 高 **0.807** 个百分点，E6 比 E5 高 **0.528** 个百分点。两组对照的平均宏 F1 都提高了。 |
| 双投影在相同增强条件下有帮助吗？ | 公开测试上 E6 的准确率最高（97.602%），C1 的宏 F1 最高（96.282%）。E6 宏 F1 比 C1 低约 0.005 个百分点，三个种子的差值方向不一致。外测上 E6 则高 2.538 个百分点。 |
| 清洗是否让模型整体变好？ | 只有 E1 的平均公开宏 F1 上升。两轮的 Python / NumPy 版本从 3.15.1 / 2.5.5 变为 3.14.6 / 2.4.6，样本量变化也会改变训练顺序。要单独估计清洗效果，需在同一环境重跑未清洗对照。 |
| 外测更高能否说明模型进步了？ | 七种配置的外测宏 F1 都更高。外测按提示书写，每类只有 10 张，字形和书写者覆盖有限。换数据集后的分差不能当作训练进步量。 |

[公开消融对照图](docs/atlas/overview/05-ablation.png) · [清洗前后配对图](experiments/clean-v1/results/figures/配对变化.png) · [外测配对图](experiments/external-v1/outputs/figures/02-paired.png)

## 错误案例

**同一张 D-16，两个模型的答案为什么不同？** 这张笔迹的标签是 ⊃。固定随机种子 2026，查看两个模型的逐图记录。

| 模型 | 给 ⊃ 的概率 | 给 ⊇ 的概率 | 最终判断 |
| --- | ---: | ---: | --- |
| [C1_2026](experiments/external-v1/outputs/external/C1_2026.csv) | 37.02% | 62.97% | ⊇，误判 |
| [E6_2026](experiments/external-v1/outputs/external/E6_2026.csv) | 55.20% | 44.80% | ⊃，正确 |

两组的最高分落在不同类别。E6 虽然答对，两类仅相差 10.40 个百分点。这个例子说明了预测如何翻转，但单凭输出分数无法确定是哪一笔导致翻转。Softmax 分数也未经校准。

**从一个样本回到整个测试集。** C1 在三个种子下分别答对 78、77、79 张，E6 均答对 80 张。[6 次差异](experiments/generalization/discordant.csv)仅涉及 B-10、C-10、D-10 和 D-16 四张图。每次排除一位书写者、保持权重不变再重算，E6 相对 C1 的宏 F1 优势介于 1.58 至 3.20 个百分点，说明结论对样本构成敏感。

| 清洗后的 21 组模型 | 不重复的图片数 | 预测次数 | 错误次数 | 至少被错判一次的图片 |
| --- | ---: | ---: | ---: | ---: |
| 公开测试 | 848 | 17,808 | 528 | 70 |
| 真实笔迹 | 80 | 1,680 | 26 | 9 |

[交互报告](experiments/generalization/G04-generalization.html)汇集了这 **79 张** 图和 [554 次误判](experiments/generalization/errors.csv)。下载 HTML 后在浏览器打开，可逐图查看 21 组结果。公开图 `v2-130572.png` 的标签是 ∄，21 组都预测成 ∉。这样的样本值得人工复查，实验保留了原测试标签及成绩。

如果继续研究，优先增加未参加本次采集的书写者，分别采集纸面和触控笔输入，预先固定主要对照与指标。新方案应使用新的留出集验证。[详细分析](experiments/generalization/README.md) · [逐人敏感性](experiments/generalization/sensitivity.csv) · [错例索引](experiments/generalization/cases.csv)

## 快速开始

**只看成果**　无需 Python。直接阅读[三阶段报告索引](experiments/README.md)，或下载[离线图集](docs/downloads/G04-训练与评估完整图集.zip)解压后打开 `index.html`。GitHub 网页展示 HTML 源文件，交互功能需在本地浏览器中使用。

**运行代码**　使用 Python 3.10 或更高版本，建议新建独立环境。仓库包含 MiniDL、预处理数据、权重和预测，安装依赖后可以用 CPU 离线复核。录像使用 Git LFS 管理，需要观看时请先安装 Git LFS。

```bash
git clone https://github.com/Losen-Bear/DeepLearning.git
cd DeepLearning
python -m pip install -r requirements.txt
```

NumPy 用于数值计算，Pillow 用于图像处理，Matplotlib 用于绘图。两个桌面面板还需要 Tkinter，可运行 `python -m tkinter` 检查。Windows 启动器默认查找 `D:\Anaconda\pythonw.exe`，安装位置不同时可在当前 Python 环境中使用以下命令，按需选择一个面板。

```bash
python -B tools/training_panel.py
python -B tools/external_panel.py
```

### 复核已发布结果

在仓库根目录、新开的终端中执行。若此前为重训设置过 `INKMATH_WORKDIR`，请先确认当前终端未沿用该变量，以免首轮审计读到其他工作区。

```bash
python -B src/check_math.py
python -B src/audit.py
python -B src/verify_clean.py
python -B src/verify_external.py
python -B src/atlas.py --check
```

| 命令对应的脚本 | 核对内容 | 预期结果 |
| --- | --- | --- |
| [check_math.py](src/check_math.py) | 投影梯度、停用分支与模型前后向 | 7 个模型通过 |
| [audit.py](src/audit.py) | 首轮输入、源码、权重、逐图预测与指标 | 8,479 张，21 组 |
| [verify_clean.py](src/verify_clean.py) | 从裁定原件重建清洗数据，复核权重及配对表 | 8,466 张，21 组，21 项配对 |
| [verify_external.py](src/verify_external.py) | 重建外测输入，复算预测，核对图表及 ZIP | 80 张，1,680 次预测，9 张图上共 26 次错误 |
| [atlas.py](src/atlas.py) | 对照两轮日志及图片摘要 | 42 组、840 轮、35,616 次预测、230 张 PNG 和 20 份 SVG |

如需单独检查自采数据，执行 `python -B src/collect.py`，打开本地 `outputs/笔迹核对.html`。修改代码后可运行下面的测试，完整检查顺序见 [GitHub Actions](.github/workflows/verify.yml)。

```bash
python -m pip install pytest
python -B -m pytest -q tests
cd MiniDL
python -B -m pytest -q tests/groups tests/integration
cd ..
```

### 重新训练

**先分清归档和工作区。** `results/` 是首轮归档，`experiments/` 是重训、外测和分析归档。自己复跑使用 `workspaces/`，该目录默认由 Git 忽略。未指定工作区就运行评估或绘图，可能改写首轮同名文件。

<details>
<summary>在 Windows PowerShell 中生成清洗副本、试跑 E2_42 并补齐全部配置</summary>

在仓库根目录打开新的 PowerShell。首次创建清洗副本时执行以下命令。目录已存在时先检查已有内容，确认复用后只需设置变量，跳过 `clean.py`。

```powershell
$env:INKMATH_WORKDIR = Join-Path $PWD 'workspaces/clean-v1'
if (Test-Path -LiteralPath $env:INKMATH_WORKDIR) { throw 'Workspace already exists' }
python -B src/clean.py
```

确认输出依次为训练 6,854 张、验证 764 张、测试 848 张。在同一终端中运行下面的命令，或改用[训练面板](#可视化训练面板)。同一工作区只运行一套训练任务。

```powershell
python -B src/train.py --codes E2 --seeds 42 --workers 1
python -B src/train.py --workers 4
python -B src/evaluate.py
python -B src/audit.py
```

已完成的组会跳过。若中途中断，先备份未完成组，再从该组第 1 轮重跑。不要在清洗副本内运行 `prepare.py`。重训结果在 `workspaces/clean-v1/results/`，可将 `public/results.json` 导入[实操指导书](docs/retraining.html)第 06 步查看配对变化。

</details>

[复跑首轮与其他操作系统命令](docs/reproduction.md) · [首次外测的锁定流程](docs/reproduction.md#锁定后再做真实外测) · [贡献与验证规范](CONTRIBUTING.md)

## 论文与答辩图集

- [答辩精选图 ZIP](docs/downloads/G04-论文与答辩精选图.zip)含 20 组 PNG 和 SVG，适合放进幻灯片或论文。
- [完整离线图集 ZIP](docs/downloads/G04-训练与评估完整图集.zip)含两轮训练与公开评估图、逐轮原值及离线浏览页。已克隆仓库可直接打开 [docs/atlas/index.html](docs/atlas/index.html)。
- [外测图表](experiments/external-v1/outputs/figures)与[泛化分析](experiments/generalization)单独归档。两轮图集由日志和预测重绘，[实验截图与录像](相关截图)保留实际操作画面。

建议按[数据划分](docs/atlas/overview/01-split.png)、[人工裁定](docs/atlas/overview/02-review.png)、[模型对照](docs/atlas/overview/03-design.png)、[学习曲线](docs/atlas/overview/model-E6.png)、[公开成绩](docs/atlas/overview/04-public.png)、[外测配对](experiments/external-v1/outputs/figures/02-paired.png)、[错误案例](experiments/generalization/02-errors.png)的顺序讲解。引用结果时同时说明数据版本、样本量、指标和种子范围。

## 项目结构

| 位置 | 内容与使用时机 |
| --- | --- |
| [MiniDL/](MiniDL) | 课程框架、自动微分、网络层、优化器、各组任务和测试 |
| [data/](data) | [公开数据](data/hasy8) · [清洗决定](data/annotations/H6-94F7C3667A) · [采集原件与盲审](data/handwriting) |
| [src/](src) | [预处理](src/prepare.py) · [模型和训练](src/train.py) · [评估](src/evaluate.py) · [公开审计](src/audit.py) · [外测](src/external_session.py) · [泛化分析](src/generalization.py) |
| [tools/](tools/README.md) | [标注与裁定](tools/annotation) · [采集](tools/collector/index.html) · [训练面板](tools/training_panel.py) · [外测面板](tools/external_panel.py) |
| [results/](results) | 首轮数据检查、训练源码快照、21 组权重、日志、预测、图表和收件记录 |
| [experiments/clean-v1/](experiments/clean-v1) | 清洗后输入、重训权重、公开预测与同种子配对结果 |
| [experiments/external-v1/](experiments/external-v1) | 外测协议、完成记录、80 张输入、21 组预测和导出包 |
| [experiments/generalization/](experiments/generalization) | 模型、类别、书写者、配对、敏感性和逐图错例分析 |
| [docs/](docs) · [tests/](tests) | 方法推导、复现指南、下载包、图集及项目级测试 |
| [archive/](archive) | 课程模板与历史材料，旧路径可能已变更。运行时使用本页或[复现指南](docs/reproduction.md)中的路径。 |

**如何追溯一组结果？** 以清洗后的 `E6_2026` 为例，从[配置](experiments/clean-v1/results/runs/E6_2026/config.json)确认训练量、种子、环境、输入摘要和最佳轮次，再查[逐轮日志](experiments/clean-v1/results/runs/E6_2026/history.json)与[最佳权重](experiments/clean-v1/results/runs/E6_2026/best.npz)。用相同组名打开[公开预测](experiments/clean-v1/results/public/E6_2026.csv)或[外测预测](experiments/external-v1/outputs/external/E6_2026.csv)，按 `id` 查单张图。跨数据集只配对模型和种子，图像 ID 各自独立。

## 来源与许可

- 公开数据来自 Martin Thoma 的 [HASYv2 数据发布页](https://doi.org/10.5281/zenodo.259444)与[数据集论文](https://arxiv.org/abs/1701.08380)。原始数据库及八类衍生数据库沿用 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)。
- [MiniDL 0.2.0](MiniDL/LICENSE) 保留原 MIT 许可。小组自编实验代码的开源许可待组内确认。课程材料、模型产物和真实笔迹未另行授予开源许可。
- 五位参与者同意公开本批 10 份采集与复核文件。请遵守[真实笔迹使用边界](data/handwriting/README.md#使用边界)，不要尝试识别个人或据此公开其他批次。
- 方案设计、代码、图表和文档整理中使用了 AI 辅助。分阶段工作与人工复核情况见[开发与复核记录](docs/ai-review.md)。方法背景与参考文献见[实验设计](docs/experiments.md)。
