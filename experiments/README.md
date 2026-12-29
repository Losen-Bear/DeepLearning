# 三阶段实验索引

[项目首页](../README.md) · [环境与复核](../docs/reproduction.md) · [两轮训练图集](../docs/atlas/README.md) · [真实笔迹外测报告](external-v1/README.md)

| 阶段 | 输入 | 输出 | 核验命令 |
| --- | --- | --- | --- |
| 01 首轮公开基准 | [6,867 张训练图](../data/hasy8) | [21 组权重](../results/runs) · [公开预测](../results/public) · [图表](../results/figures) | `python -B src/audit.py` |
| 02 人工清洗后重训 | [清洗裁定](../data/annotations/H6-94F7C3667A) · [6,854 张训练图](clean-v1/data/hasy8) | [组内报告](clean-v1/README.md) · [21 组权重](clean-v1/results/runs) · [配对表](clean-v1/results/paired.csv) | `python -B src/verify_clean.py` |
| 03 独立外测 | [5 人 80 张笔迹](../data/handwriting) · 第二轮固定权重 | [组内报告](external-v1/README.md) · [预测](external-v1/outputs/external) · [图表](external-v1/outputs/figures) · [打包下载](external-v1/outputs/G04-external-v1.zip) | `python -B src/verify_external.py` |

首轮与重训使用相同的 764 张验证图和 848 张公开测试图。总计训练 42 次，第三阶段复用重训权重。组号由配置与随机种子组成，例如 `E6_42` 表示双投影加平移增强，种子为 42。

## 按研究问题查找

- 真实笔迹上的满分能否推广？见[泛化能力与错误案例分析](generalization/README.md)和[离线错例浏览页](generalization/G04-generalization.html)。

- 人工清洗是否改善公开测试成绩？看[同配置、同种子配对变化](clean-v1/results/paired.csv)，注意两轮 Python 和 NumPy 版本差异。
- 双投影与平移增强分别有什么贡献？看[公开消融对照图](../docs/atlas/overview/05-ablation.png)与[外测配对表](external-v1/outputs/figures/外测配对.csv)。
- 哪些类别和笔迹容易混淆？看[逐类 F1](external-v1/outputs/figures/逐类F1.csv)和[9 张笔迹的错误分布](external-v1/README.md#9-张出现过误判的笔迹)。

发布归档保留在上述路径。重训和外测工作区使用仓库根目录下的 `workspaces/`，自动生成的本地输出不参与版本管理。
