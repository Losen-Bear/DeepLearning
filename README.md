# 一笔之差 · 手写数学符号识别

**DeepLearning · 深度学习课程第 4 组**　|　MiniDL 0.2.0　|　HASYv2 第 6 折　|　八类单符号分类

手写的 **⊂** 和 **⊆** 可能只差一条短横。把图像缩小到 24 × 24 后，这条线可能只剩一行浅色像素。卷积网络能否保留这样的细节？如果再告诉模型每一行、每一列有多少笔迹，它能否更准确地区分这些符号？

[快速开始](#快速开始) · [实验设计与逐类统计](docs/experiments.md) · [真实笔迹](data/handwriting) · [清洗记录](data/annotations/H6-94F7C3667A) · [复现实验](docs/reproduction.md) · [参与贡献](CONTRIBUTING.md)

![四个易混淆符号及其行列投影，右侧为行均值，上方为列均值](results/figures/行列投影示意.png)

*图中示例来自 Martin Thoma 发布的 [HASYv2](https://zenodo.org/records/259444)。右侧绿色条显示各行的笔迹强度，上方蓝色条显示各列的笔迹强度。*

## 当前进度

| 数据与实验 | 已验证的结果 | 下一步 |
| --- | --- | --- |
| [HASYv2 第 6 折](data/hasy8) | 6,867 张训练、764 张验证、848 张测试。7 种配置 × 3 个种子，21 份权重已逐图复核 | 保留首轮基准以便配对比较 |
| [公开训练图抽检](tools/annotation) | 800 张初标，772 张与原标签一致，13 张选了其他符号，15 张无法辨认 | 28 张已全部复标并裁定 |
| [训练集清洗](data/annotations/H6-94F7C3667A) | 800 张中保留原标 780 张、改标 7 张、剔除 13 张。清洗后训练集 **6,854 张** | 用相同的 7 种配置和 3 个种子重训 |
| [真实手写符号](data/handwriting) | 5 份采集原件与 5 份复核件配对一致。80 张通过，每类 10 张，隔离 0 张 | 锁定训练集、权重与指标后再做独立外测 |

**80/80 是提示与同伴盲审的一致数。模型尚未在这批笔迹上正式评估。** 真实笔迹只用于独立外测，不参与训练、选轮或调参。

## 快速开始

使用 Python 3.10+ 和 CPU。仓库已包含 MiniDL、预处理输入与首轮权重。安装依赖后可离线复核，无需另行下载数据或训练。

```bash
git clone https://github.com/Losen-Bear/DeepLearning.git
cd DeepLearning
python -m pip install -r requirements.txt
python -B src/check_math.py
python -B src/audit.py
python -B src/collect.py
```

第一项检查七种模型的梯度。审计成功会显示 `8479 images, 21 runs`。收件检查应显示收到 80、可用 80，可打开本地 `outputs/笔迹核对.html` 逐张查看。所有命令默认从仓库根目录执行。

## 项目结构

| 目录 | 用途 |
| --- | --- |
| [src](src) | [预处理](src/prepare.py) → [模型与训练](src/train.py) → [评估](src/evaluate.py) → [审计](src/audit.py) · [绘图](src/figures.py) |
| [MiniDL](MiniDL) | 唯一运行框架，包含 [G04 矩阵与形状操作](MiniDL/docs/tasks/G04.md)、自动微分及测试 |
| [data/hasy8](data/hasy8) · [data/handwriting](data/handwriting) | 公开训练与测试数据、独立外测原件及配对复核记录 |
| [tools](tools) | [手写采集页](tools/collector/index.html) · [初标与汇总](tools/annotation) · [独立复标](tools/annotation/review) |
| [results](results) | [首轮权重和日志](results/runs) · [逐图预测](results/public) · [图表](results/figures) · [收件统计](results/handwriting/summary.json) |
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
    J --> K["按原配置重训 · 待完成"]
    D --> K
    K --> M["锁定各配置对应的权重和指标"]
    M --> N["公开测试复核"]
    E --> N
    O["真实笔迹 · 80 张通过"] --> P["同伴盲审、去重和隔离"]
    P --> Q["独立外测"]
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

## 下一步

[四份裁定原件](data/annotations/H6-94F7C3667A)与[清洗程序](src/clean.py)已归档。上表仍为清洗前的首轮基准，模型重训与真实外测尚未完成。

1. 复核归档说明里两条剔除理由的文字差异，确认最终动作。在独立工作区[生成清洗副本并复跑](docs/reproduction.md#清洗后重训)。保留首轮权重、验证集和公开测试集。
2. 按配置和种子配对，比较清洗前后的宏 F1、准确率及四对易混符号的错误数。沿用验证宏 F1 选轮规则。
3. 锁定权重与指标后，再对 80 张独立手写符号做外测，报告各书写者分母、类别差异和样本局限。

## 来源与许可

- 数据来自 Martin Thoma 的 [HASYv2](https://doi.org/10.5281/zenodo.259444)，原始数据库及八类衍生数据库沿用 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)。
- 本组自编实验代码的开源许可待小组确认。
- [MiniDL 0.2.0](MiniDL/LICENSE) 保留原 MIT 许可。课程材料、真实笔迹与模型产物未另行授予开源许可。真实笔迹的公开范围见[数据说明](data/handwriting/README.md)。
- [实验方法与参考文献](docs/experiments.md) · [贡献与验证](CONTRIBUTING.md)
