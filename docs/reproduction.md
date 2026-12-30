# 复现与版本管理

以下命令从仓库根目录执行。先按[首页](../README.md)安装依赖。所有训练均使用 CPU，未用外测数据选轮。

## 训练图集

[图集目录](atlas/README.md)按主题、阶段、模型和种子列出全部图片。离线浏览时保持目录结构，直接打开 `docs/atlas/index.html`。图表复核用 `python -B src/atlas.py --check`，该命令会核对源记录及图片摘要。若需重绘，在装有微软雅黑或 Noto Sans CJK SC 的环境中运行 `python -B src/atlas.py`。绘制程序读取归档，不依赖本地训练工作区。各机器的字体和渲染库可能导致输出文件摘要变化。

## 验证已发布的首轮实验

```bash
python -B src/check_math.py
python -B src/audit.py
python -B src/review.py
python -B src/collect.py
```

审计不修改归档。它检查输入摘要、训练来源、最佳轮次、验证宏 F1 和逐图概率，并重算混淆矩阵及三次运行的均值与样本标准差。E1–E6 使用[历史快照](../results/sources/train-first.py)，C1 使用[现行训练脚本](../src/train.py)。两份脚本的字节摘要均按训练时的换行保留。收件与复标结果写入本地 `outputs/`。[五页复标任务](../tools/annotation/review)保留供追溯。

## 只核对清洗后归档

在仓库根目录运行 `python -B src/verify_clean.py`。脚本固定读取 [experiments/clean-v1](../experiments/clean-v1)，不依赖本机的 `workspaces`。它在临时目录用四份裁定原件重建数组和清单，核验 21 份权重、逐图预测、汇总与配对结果。应显示 `8466 images, 21 runs` 及 `21 paired comparisons verified`。无需重训，也不会运行外测。

只想看图表可读[组内实验报告](../experiments/clean-v1/README.md)。下载仓库后可双击 [retraining.html](retraining.html)，在第 06 步导入 `experiments/clean-v1/results/public/results.json`，查看配对差值。第 01–05 步仅供自行重训时使用。

## 清洗后重训

从仓库根目录执行。程序读取[四份原件](../data/annotations/H6-94F7C3667A)，校验原始输入摘要、ID、标签及三张表，再生成新的 NPZ、清单和统计。清洗程序只接受尚不存在的工作目录。已有副本需复用时，设置变量后跳过清洗命令。切勿在此目录再次运行 `prepare.py`，否则会用未清洗数据覆盖副本。

PowerShell

```powershell
$env:INKMATH_WORKDIR = Join-Path $PWD 'workspaces/clean-v1'
python -B src/clean.py
```

Linux 或 macOS

```bash
export INKMATH_WORKDIR="$PWD/workspaces/clean-v1"
python -B src/clean.py
```

确认输出的训练、验证、测试量依次为 6854、764、848。在同一终端先跑 E2，再完成全部配置。已验证的运行会自动跳过。

```bash
python -B src/train.py --codes E2 --seeds 42 --workers 1
python -B src/train.py --workers 4
python -B src/evaluate.py
python -B src/audit.py
```

比较 `workspaces/clean-v1/results/public/` 与根目录 `results/public/` 下相同配置、相同种子的预测和指标。下节是单独复现原始基准的另一条路径。切换版本前请先核对工作目录。

## 在独立目录复跑首轮基准

下列命令会创建一个新目录并复制首轮输入。建议每个实验版本使用不同目录。PowerShell 示例为

```powershell
$env:INKMATH_WORKDIR = Join-Path $PWD 'workspaces/replica'
if (Test-Path $env:INKMATH_WORKDIR) { throw '请使用新目录' }
New-Item -ItemType Directory -Path "$env:INKMATH_WORKDIR/results" | Out-Null
Copy-Item -Recurse data "$env:INKMATH_WORKDIR/data"
Copy-Item results/data.json "$env:INKMATH_WORKDIR/results/"
```

Linux 或 macOS 可用

```bash
export INKMATH_WORKDIR="$PWD/workspaces/replica"
mkdir -p workspaces
mkdir "$INKMATH_WORKDIR" && mkdir "$INKMATH_WORKDIR/results" && cp -R data "$INKMATH_WORKDIR/" && cp results/data.json "$INKMATH_WORKDIR/results/"
```

如果目标已存在，停止并换名。仅需重建公开数据时在新工作区运行 `python -B src/prepare.py`，它会验证本地归档并重写预处理文件。不同版本生成的压缩字节可能不同。复核首轮权重时应使用原始 NPZ。

保持种子、配置和轮次不变。先用一个配置试跑，再完成全套训练。

```bash
python -B src/train.py --codes E2 --seeds 42 --workers 1
python -B src/train.py --workers 4
python -B src/evaluate.py
python -B src/audit.py
python -B src/figures.py
```

训练会跳过已标记完成的目录，换数据时务必使用新目录。完整评估需要七个配置和三个种子。图表需要中文字体和数学符号字体，E6 精选误例沿用首轮样本 ID，复跑时应核对错误集合。未设环境变量时，公开评估和绘图会更新仓库内同名文件。

## 锁定后再做真实外测

### 查看与复核已发布结果

新克隆的仓库打开[面板](../README.md#真实笔迹外测面板)时默认读取 [external-v1](../experiments/external-v1/README.md)，如果已有本地工作区则优先显示本地记录。只读复核命令 `python -B src/verify_external.py` 始终检查发布版，重建 80 张输入并复算全部概率。它使用临时文件，不改变评估记录。

### 首次执行外测的操作记录

小组已完成正式外测。仅需浏览时不必重复执行。以下操作与命令行方式共用工作区，请勿混用。需要在新的本地工作区复现实验时用 `python -B tools/external_panel.py --local`。

1. 点击「核验与预览」，核对 21 份权重、80 张笔迹和每类 10 张的分布。
2. 确认方案后勾选「已核对笔迹、权重与指标」，点击「开始正式外测」并确认。每组结束后可切换样本，查看八类概率。
3. 等待自动导出完成。已有记录不会被面板覆盖。

面板将 `workspaces/external-v1` 用作独立目录，按下方流程自动核对归档并复制所需文件。预览阶段使用完整公开数据去重，包括清洗时剔除的训练图。原始文件和复核件的摘要须与采集归档一致。面板只在确认后进行推理。

### 命令行方式

组内先核对[权重摘要](../experiments/clean-v1/results/audit.json)、清洗决定、指标和比较方案。使用发布版时，先运行 `python -B src/verify_clean.py`，再将已核验的归档复制到新的本地目录。以下命令均从仓库根目录执行，目标已存在时停止，避免覆盖历史外测。真实笔迹统一从 `data/handwriting` 读取。

PowerShell

```powershell
$env:INKMATH_WORKDIR = Join-Path $PWD 'workspaces/external-v1'
if (Test-Path -LiteralPath $env:INKMATH_WORKDIR) { throw 'Use a new directory' }
New-Item -ItemType Directory -Path $env:INKMATH_WORKDIR -ErrorAction Stop | Out-Null
Copy-Item -Recurse experiments/clean-v1/data,experiments/clean-v1/results -Destination $env:INKMATH_WORKDIR -ErrorAction Stop
python -B src/audit.py
```

Linux 或 macOS

```bash
export INKMATH_WORKDIR="$PWD/workspaces/external-v1"
mkdir -p workspaces && mkdir "$INKMATH_WORKDIR" && cp -R experiments/clean-v1/data experiments/clean-v1/results "$INKMATH_WORKDIR/" && python -B src/audit.py
```

确认审计输出为 `8466 images, 21 runs`，在同一个终端继续。不要将工作区设置为发布目录。

```bash
python -B src/collect.py
```

人工检查当前工作区的 `outputs/笔迹核对.html` 和收件明细，通过后再执行

```bash
python -B src/evaluate.py --external
```

结果保存在当前工作区的 `outputs/external/`，含汇总表、逐图预测、按人统计和复核件摘要。每次评估会重写同名文件。比较 E6 与 C1 时使用同一批人和样本，分别报告三个种子与均值，保留每人正确数和分母。外测后不根据外测成绩更换权重或筛选书写者。

### 外测面板的结果文件

以下路径相对于 `workspaces/external-v1/`。面板创建的文件留在本地，不自动上传。不要用命令行对该目录重复评估。

| 位置 | 内容 |
| --- | --- |
| `preview.json`、`locked.json`、`complete.json` | 预览输入摘要、正式确认时的评估方案、完成时的结果摘要。后两项仅在对应阶段生成。 |
| `outputs/笔迹核对.html`、`outputs/收件核对.csv` | 80 张标准化图及其复核记录。 |
| `outputs/external/` | 21 份逐图预测、按人统计、汇总 CSV、完整指标和复核件摘要。 |
| `outputs/figures/` | 泛化对比和配对结果的 PNG 与 SVG，逐组混淆矩阵与全部错例 PNG，泛化对比、逐类 F1 和配对差值 CSV。 |
| `outputs/G04-external-v1.zip` | 结果、图表、锁定记录及公开对照数据。包含笔迹错例图，转发前请核对范围。 |

差值使用未舍入的外测值减公开值，乘以 100 得到百分点。配对表按相同随机种子计算 E5 − E2、C1 − E2、E6 − C1。标准差为三种子的样本标准差。外测只涉及 5 位书写者，不据此选择权重或调整参数。

若只在制图时失败，保留结果并点击 **导出图表与数据**。该操作不重新预测。若已有 `locked.json` 但没有 `complete.json`，请先确认其他窗口是否仍在运行，保留目录并查看运行记录。面板不会自动覆盖不完整或来自命令行的外测目录。
