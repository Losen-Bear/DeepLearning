# 复现与版本管理

以下命令从仓库根目录执行。先按[首页](../README.md)安装依赖。所有训练均使用 CPU，未用外测数据选轮。

## 验证已发布的首轮实验

```bash
python -B src/check_math.py
python -B src/audit.py
python -B src/review.py
python -B src/collect.py
```

审计不修改归档。它检查输入摘要、训练来源、最佳轮次、验证宏 F1 和逐图概率，并重算混淆矩阵及三次运行的均值与样本标准差。E1–E6 使用[历史快照](../results/sources/train-first.py)，C1 使用[现行训练脚本](../src/train.py)。两份脚本的字节摘要均按训练时的换行保留。收件与复标结果写入本地 `outputs/`。首次复标请直接使用[已生成的五页](../tools/annotation/review)。

## 在独立目录复跑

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

若有正式改标或剔除，在新工作区按[裁定说明](experiments.md#从裁定到模型版本)更新训练数组、清单、类别计数和裁定记录，并逐项比对验证及测试数组与原始版本相同。保持种子、配置和轮次不变。先用一个配置试跑，再完成全套训练。

```bash
python -B src/train.py --codes E2 --seeds 42 --workers 1
python -B src/train.py --workers 4
python -B src/evaluate.py
python -B src/audit.py
python -B src/figures.py
```

训练会跳过已标记完成的目录，换数据时务必使用新目录。完整评估需要七个配置和三个种子。图表需要中文字体和数学符号字体，E6 精选误例沿用首轮样本 ID，复跑时应核对错误集合。未设环境变量时，公开评估和绘图会更新仓库内同名文件。

## 锁定后再做真实外测

保存清洗决定、权重摘要、指标和比较方案。若零变更并决定沿用首轮权重，在新的终端进入仓库根目录，确保未设置 `INKMATH_WORKDIR`。若已重训，保留指向新工作区的变量。真实笔迹统一从仓库的 `data/handwriting` 读取。

```bash
python -B src/collect.py
```

人工检查当前工作区的 `outputs/笔迹核对.html` 和收件明细，通过后再执行

```bash
python -B src/evaluate.py --external
```

结果保存在当前工作区的 `outputs/external/`，含汇总表、逐图预测、按人统计和复核件摘要。每次评估会重写同名文件。比较 E6 与 C1 时使用同一批人和样本，分别报告三个种子与均值，保留每人正确数和分母。外测后不根据外测成绩更换权重或筛选书写者。
