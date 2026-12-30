# 一笔之差 · 手写数学符号识别

**DeepLearning · 深度学习课程第 4 组**　|　MiniDL 0.2.0　|　HASYv2 第 6 折　|　八类单符号分类

手写的 **⊂** 和 **⊆** 可能只差一条短横。把图像缩小到 24 × 24 后，这条线可能只剩一行浅色像素。卷积网络能否保留这样的细节？如果再告诉模型每一行、每一列有多少笔迹，它能否更准确地区分这些符号？

[三阶段实验索引](experiments/README.md) · [独立外测报告](experiments/external-v1/README.md) · [训练图集](docs/atlas/README.md) · [可视化面板](#实验特色可视化训练面板) · [快速开始](#快速开始) · [项目结构](#项目结构) · [实验原理](docs/experiments.md) · [复现指南](docs/reproduction.md)

**核心实验已完成。** 七种配置、三个种子，两轮共训练 42 次。第二轮的 21 份权重同时用于公开测试和真实笔迹外测。

| 阶段 | 主要发现 | 组员入口 |
| --- | --- | --- |
| 首轮公开基准 | 在 848 张测试图上，基础 CNN 的宏 F1 比 MLP 高约 2.19 个百分点。 | [首轮结果](#首轮公开实验结果) · [两轮图集](docs/atlas/README.md) |
| 人工清洗与重训 | 改标 7 张，剔除 13 张。清洗后 E6 公开准确率最高，C1 宏 F1 略高。 | [人工裁定](data/annotations/H6-94F7C3667A) · [清洗后报告](experiments/clean-v1/README.md) |
| 独立外测 | E6 三个种子均答对 80/80。C1 依次答对 78、77、79 张。 | [逐组报告](experiments/external-v1/README.md) · [下载外测包](experiments/external-v1/outputs/G04-external-v1.zip) |

![四个易混淆符号及其行列投影，右侧为行均值，上方为列均值](results/figures/行列投影示意.png)

*图中示例来自 Martin Thoma 发布的 [HASYv2](https://zenodo.org/records/259444)。右侧绿色条显示各行的笔迹强度，上方蓝色条显示各列的笔迹强度。*

## 泛化与错误案例

[分析报告](experiments/generalization/README.md) · [离线交互报告](experiments/generalization/G04-generalization.html) · [逐图配对](experiments/generalization/discordant.csv) · [全部误判](experiments/generalization/errors.csv)

下载交互报告并在浏览器打开，可切换全部 79 张出现过误判的样本，逐组查看预测和概率。E6 比 C1 在外测中多答对的 6 次预测仅涉及 4 张图。在公开测试上，E6 有 9 次单独答对，C1 有 8 次单独答对。

## 真实笔迹外测结果

![七种配置在公开测试和真实笔迹上的宏 F1、准确率及差值](experiments/external-v1/outputs/figures/01-generalization.png)

**双投影的效果随测试集而变。** 在同样的平移增强下，E6 相比 C1 的平均宏 F1 在公开测试集上低约 0.005 个百分点，在外测集上高约 2.538 个百分点。外测仅有 5 位书写者，每人 16 张图，均按提示书写。该结果无法直接推广到更多书写者或自由书写场景。

21 组模型反复使用同一批 80 张图。1,680 次预测中共有 26 次错误，集中在 9 张笔迹上。详见[逐图错例与混淆矩阵](experiments/external-v1/README.md#9-张出现过误判的笔迹)、[逐人统计](experiments/external-v1/outputs/external/by-writer.csv)和[消融对照](experiments/external-v1/outputs/figures/外测配对.csv)。

## 论文与答辩图集

[下载答辩精选图](docs/downloads/G04-论文与答辩精选图.zip)（20 组 PNG 与 SVG，4.5 MiB） · [下载完整离线图集](docs/downloads/G04-训练与评估完整图集.zip)（53.9 MiB，解压后打开 `index.html`）

[全部图表与数据出处](docs/atlas/README.md) · [两轮成绩](docs/atlas/overview/04-public.png) · [消融对照](docs/atlas/overview/05-ablation.png) · [E6 学习曲线](docs/atlas/overview/model-E6.png) · [逐轮原值](docs/atlas/epochs.csv)

图集覆盖首轮和清洗后共 **42 组训练、840 轮记录**，含 230 张 16∶9 高清 PNG 和 20 份汇总图 SVG。下载仓库后双击 [docs/atlas/index.html](docs/atlas/index.html)，按版本、模型、种子筛选曲线、逐轮数值、混淆矩阵、全部错例和逐图概率。图片由日志和评估记录重绘，保留原始数据路径。另见[真实笔迹外测图表](experiments/external-v1/outputs/figures)。

## 清洗后公开结果

**21/21 组已通过审计。** 每组训练 20 轮，按验证集宏 F1 选轮，再对同一批 848 张公开测试图评估。下表为三个种子的均值 ± 样本标准差。差值按未舍入均值计算，正数表示重训后提高。

| 编号 | 配置 | 准确率（%） | 宏 F1（%） | 宏 F1 较首轮变化（百分点） |
| --- | --- | ---: | ---: | ---: |
| E1 | MLP | 95.32 ± 0.38 | 94.00 ± 0.52 | +0.078 |
| E2 | CNN | 97.01 ± 0.48 | 95.47 ± 0.77 | -0.645 |
| E3 | CNN + 行投影 | 97.17 ± 0.47 | 95.54 ± 0.83 | -0.722 |
| E4 | CNN + 列投影 | 97.33 ± 0.14 | 95.92 ± 0.23 | -0.098 |
| E5 | CNN + 双投影 | 97.25 ± 0.30 | 95.75 ± 0.55 | -0.157 |
| E6 | CNN + 双投影 + 平移 | 97.60 ± 0.34 | 96.28 ± 0.47 | -0.100 |
| C1 | CNN + 平移 | 97.56 ± 0.45 | 96.28 ± 0.32 | -0.158 |

**E6 平均准确率最高，C1 平均宏 F1 最高。** 两者宏 F1 仅相差约 0.005 个百分点。平移增强在两组对照中都有提高，双投影在平移增强条件下没有显示出稳定的额外收益。清洗后仅 E1 的平均宏 F1 上升。两轮的 Python 和 NumPy 版本不同，不能把全部变化归因于清洗。

[组内实验报告](experiments/clean-v1/README.md) · [7 种配置汇总](experiments/clean-v1/results/public/summary.csv) · [21 组配对明细](experiments/clean-v1/results/paired.csv) · [审计记录](experiments/clean-v1/results/audit.json) · [下载后打开离线实操指导书](docs/retraining.html)

![三种随机种子下各配置的测试宏 F1 变化，横轴零点左侧代表下降](experiments/clean-v1/results/figures/配对变化.png)

## 实验特色：可视化训练面板

**为什么训练了 20 轮，却保留第 12 轮的权重？** 在 [训练面板](tools/training_panel.py) 中选择 `E2_42`（基础 CNN，随机种子 42），点击 **回放首轮**，就能用真实日志重看模型学习的过程。回放无需重新训练，也不会写入重训目录。

![首轮 E2_42 的损失与验证宏 F1 曲线。第 12 轮验证宏 F1 达到 98.66%，第 20 轮回落至 97.73%。](docs/figures/E2_42-replay.svg)

上图根据 [20 轮训练日志](results/runs/E2_42/history.json) 绘制。第 12 轮到第 20 轮，训练损失从 0.0694 降到 0.0387，验证宏 F1 却从 98.66% 降到 97.73%。面板用虚线标出截至当前的最佳轮次。[训练程序](src/train.py)按验证宏 F1 最高选取权重，并列时优先选择验证损失更低的一轮。公开测试集和真实笔迹均不参与选轮。

| 面板操作 | 可以观察或核对什么 |
| --- | --- |
| **回放首轮** | 切换 7 种配置和 3 个种子，回看任意一组历史曲线。鼠标悬停可查看每轮数值。 |
| **开始单组训练** | 每轮结束后更新训练与验证损失、训练与验证准确率、验证宏 F1，并显示当前最佳轮次。 |
| **补齐 21 组** | 逐组训练，跳过已验证的结果。选择 **本组结束后暂停** 可在当前组完成后停下，下次继续剩余组。 |
| **公开评估与审计** | 21 组全部验证通过后启用。在固定的 848 张公开测试图上生成预测，重新加载权重并核对逐图结果。 |
| **真实笔迹外测** | 使用独立工作区核对 80 张笔迹，确认后对 21 组归档权重做一次外测，可查看逐图概率、错例和按人统计。 |

### 真实笔迹外测面板

双击 [打开真实笔迹外测.cmd](打开真实笔迹外测.cmd)，或在训练面板顶部点击 **真实笔迹外测**。也可运行 `python -B tools/external_panel.py`。新克隆的仓库自动打开只读归档，已有本地外测目录时优先读取本地记录。

- **泛化对比** 查看两种测试集的成绩和 E6 与 C1 的同种子差值。
- **笔迹与预测** 按人、模型、种子筛选。点击笔迹查看预测类别与八类概率，选择「仅错例」检查误判。
- **混淆矩阵** 查看每人正确数和逐类 F1。点击「结果目录」查看[完整数据与压缩包](docs/reproduction.md#外测面板的结果文件)。

复核已上传的结果请运行 `python -B src/verify_external.py`。如需了解首次运行过程，请读[外测复现步骤](docs/reproduction.md#锁定后再做真实外测)。

### 在 Windows 上打开面板

1. 按[快速开始](#快速开始)克隆仓库并安装依赖。使用带有 Tkinter 的 Python，进入仓库根目录，双击 [打开训练面板.cmd](打开训练面板.cmd)。启动器默认使用 `D:\Anaconda\pythonw.exe`，安装位置不同时请修改其中的 `GUI_PY`，或在已安装依赖的环境中运行 `python -B tools/training_panel.py`。
2. **只看回放**时，直接选择 `E2_42` 并点击 **回放首轮**。新克隆的仓库没有本地清洗副本，面板会提示检查数据，此时仍可回放。
3. **准备重训**时，先退出回放。首次使用请按[清洗后重训](docs/reproduction.md#清洗后重训)生成 `workspaces/clean-v1`，再重新打开面板。已有副本且核验通过时，直接点击 **开始单组训练**。新权重和报告写入 `workspaces/clean-v1/results/`，首轮归档保留在 `results/`。

> 面板与命令行使用同一套 MiniDL 训练、评估和审计脚本。请勿同时向同一工作区启动两次训练。意外中断的组需要先备份未完成目录，再从第 1 轮重跑该组。已发布结果可直接查阅。

## 数据与质量控制

| 数据与实验 | 已验证的结果 | 关联记录 |
| --- | --- | --- |
| [HASYv2 第 6 折](data/hasy8) | 6,867 张训练、764 张验证、848 张测试。7 种配置 × 3 个种子，21 份权重已逐图复核 | 保留首轮基准以便配对比较 |
| [公开训练图抽检](tools/annotation) | 800 张初标，772 张与原标签一致，13 张选了其他符号，15 张无法辨认 | 28 张已全部复标并裁定 |
| [训练集清洗](data/annotations/H6-94F7C3667A) | 800 张中保留原标 780 张、改标 7 张、剔除 13 张。清洗后训练集 **6,854 张** | 已完成重训，见[逐组对比](experiments/clean-v1/results/paired.csv) |
| [真实手写符号](data/handwriting) | 5 份采集原件与 5 份复核件配对一致。80 张通过，每类 10 张，隔离 0 张 | [外测锁定记录](experiments/external-v1/locked.json) |

盲审一致数和模型正确数分别由[收件统计](results/handwriting/summary.json)与[模型预测](experiments/external-v1/outputs/external)计算。 真实笔迹只用于独立外测，不参与训练、选轮或调参。

## 快速开始

使用 Python 3.10+ 和 CPU。仓库已包含 MiniDL、两轮预处理输入与 42 份权重。安装依赖后可离线复核，无需另行下载数据或训练。

```bash
git clone https://github.com/Losen-Bear/DeepLearning.git
cd DeepLearning
python -m pip install -r requirements.txt
python -B src/check_math.py
python -B src/audit.py
python -B src/verify_clean.py
python -B src/verify_external.py
python -B src/collect.py
```

第一项检查七种模型的梯度。首轮审计应显示 `8479 images, 21 runs`，第二轮应显示 `8466 images, 21 runs`，并通过配对核验。外测复核应显示 `1680 predictions, 26 errors on 9 images`。收件检查应显示收到 80、可用 80，可打开本地 `outputs/笔迹核对.html` 逐张查看。所有命令默认从仓库根目录执行。

## 项目结构

| 目录 | 用途 |
| --- | --- |
| [src](src) | [预处理](src/prepare.py) → [模型与训练](src/train.py) → [评估](src/evaluate.py) → [审计](src/audit.py) · [绘图](src/figures.py) |
| [MiniDL](MiniDL) | 唯一运行框架，包含 [G04 矩阵与形状操作](MiniDL/docs/tasks/G04.md)、自动微分及测试 |
| [data/hasy8](data/hasy8) · [data/handwriting](data/handwriting) | 公开训练与测试数据、独立外测原件及配对复核记录 |
| [tools](tools/README.md) | [外测面板](tools/external_panel.py) · [可视化训练面板](tools/training_panel.py) · [手写采集页](tools/collector/index.html) · [初标与汇总](tools/annotation) · [独立复标](tools/annotation/review) · [裁定工作台](tools/annotation/汇总与清洗/G04-第二轮复标与人工裁定.html) |
| [results](results) | [首轮权重和日志](results/runs) · [逐图预测](results/public) · [图表](results/figures) · [收件统计](results/handwriting/summary.json) |
| [experiments/clean-v1](experiments/clean-v1) | [清洗数据](experiments/clean-v1/data/hasy8) · [权重与日志](experiments/clean-v1/results/runs) · [公开预测](experiments/clean-v1/results/public) · [图表](experiments/clean-v1/results/figures) |
| [experiments/external-v1](experiments/external-v1) | [21 组外测预测](experiments/external-v1/outputs/external) · [图表](experiments/external-v1/outputs/figures) · [只读核验](src/verify_external.py) |
| [docs](docs) · [tests](tests) | 实验原理、复现说明、[AI 使用记录](docs/ai-review.md)和项目测试 |
| [archive](archive) | 课程模板及原版组内材料。历史文件保留旧路径，当前运行命令见本页 |

## 实验流程

```mermaid
flowchart TD
    A["HASYv2 第 6 折 · 指定八类"] --> B["自动检查、裁剪、缩放和居中"]
    B --> C["训练 6,867"]
    B --> D["验证 764"]
    B --> E["公开测试 848"]
    C --> F["MiniDL 首轮训练 · 7 种配置 × 3 个种子"]
    D --> F
    F --> G["首轮公开评估与归档"]
    E --> G
    C --> H["按原类别各抽 100 张 · 5 人盲标"]
    H --> I["28 张分歧已裁定 · 保留 8 / 改标 7 / 剔除 13"]
    I --> J["清洗后训练集 6,854 张"]
    G --> R
    J --> K["清洗后重训完成 · 21 组"]
    D --> K
    K --> N["公开评估与审计通过"]
    N --> M["小组确认外测权重清单与指标"]
    E --> N
    O["真实笔迹 · 80 张通过"] --> P["同伴盲审、去重和隔离"]
    P --> Q["独立外测 · 21 组已完成"]
    M --> Q
    N --> R["比较各类 F1、混淆、错例与运行波动"]
    Q --> R
```


## 首轮公开实验结果

下表来自[原始统计表](results/public/summary.csv)。数值为三个种子的均值 ± 样本标准差，均按百分数表示。每次均测试同一批 848 张图。

| 编号 | 配置 | 平均准确率（%） | 平均宏 F1（%） |
| --- | --- | ---: | ---: |
| E1 | MLP | 95.28 ± 0.43 | 93.93 ± 0.50 |
| E2 | CNN | 97.41 ± 0.20 | 96.12 ± 0.05 |
| E3 | CNN + 行投影 | 97.56 ± 0.07 | 96.26 ± 0.09 |
| E4 | CNN + 列投影 | 97.25 ± 0.30 | 96.02 ± 0.33 |
| E5 | CNN + 双投影 | 97.29 ± 0.12 | 95.91 ± 0.09 |
| E6 | CNN + 双投影 + 平移 | **97.60 ± 0.30** | 96.38 ± 0.18 |
| C1 | CNN + 平移，追加对照 | 97.56 ± 0.25 | **96.44 ± 0.17** |

**从对照中能看出什么？** E2 相比 E1 的宏 F1 提高约 2.19 个百分点。加入平移后，E6 相比 E5 提高约 0.47 个百分点，C1 相比 E2 提高约 0.32 个百分点。比较相同增强条件下的 E6 与 C1，双投影组的宏 F1 低约 0.06 个百分点。现有结果支持继续研究平移增强，尚不足以证明双投影有稳定增益。

C1 是看到 E1–E6 的公开结果后追加的探索性实验。三次训练描述初始化等随机因素造成的波动，并未把独立测试样本量扩大三倍。


[训练曲线](results/figures/E6-训练曲线.png) · [混淆矩阵](results/figures/E6-42-混淆矩阵.png) · [误例分析与模型推导](docs/experiments.md)

## 论文与答辩

1. 引用[配对分析](experiments/clean-v1/README.md)时，说明[两条裁定理由的文字差异](data/annotations/H6-94F7C3667A)及两轮环境差异。
2. 将[公开消融](docs/atlas/overview/05-ablation.png)与[外测配对图](experiments/external-v1/outputs/figures/02-paired.png)并排展示，说明双投影在两个数据集上的结果不同。
3. 用 [C1 种子 137 的三张错例](experiments/external-v1/outputs/figures/C1_137/errors-01.png)解释 ⊂ 与 ⊆ 的混淆，并交代样本规模。后续改进使用新的留出样本验证，避免用本次外测反向调参。

## 来源与许可

- 数据来自 Martin Thoma 的 [HASYv2](https://doi.org/10.5281/zenodo.259444)，原始数据库及八类衍生数据库沿用 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)。
- 本组自编实验代码的开源许可待小组确认。
- [MiniDL 0.2.0](MiniDL/LICENSE) 保留原 MIT 许可。课程材料、真实笔迹与模型产物未另行授予开源许可。真实笔迹的公开范围见[数据说明](data/handwriting/README.md)。
- [实验方法与参考文献](docs/experiments.md) · [贡献与验证](CONTRIBUTING.md)
