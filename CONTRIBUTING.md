# 参与贡献

通过分支提交改动，说明研究问题、数据版本、随机种子、运行命令和预期变化。实验与文档统一使用仓库根目录作为起点。组内自编代码的许可待确认，提交第三方内容时请注明来源和授权范围。

## 提交前检查

```bash
python -m pip install -r requirements.txt pytest
python -B -m pytest -q tests
python -B src/check_math.py
python -B src/audit.py
python -B src/verify_clean.py
python -B src/verify_external.py
cd MiniDL
python -B -m pytest -q tests/groups tests/integration
```

- 更改模型或训练脚本前保留原训练源码与配置的对应关系。新实验放入独立工作区，不覆盖首轮记录。
- 调整数据处理时增加测试，说明对重复样本、数据泄漏、类别分布的影响。复标人员只接收各自 R 网页。
- 请勿提交新的个人记录、会话、评分、环境密钥或临时文件。本批公开的十份文件单独列入允许清单。
- 对照实验应固定其余因素，报告所有种子及波动。真实外测结果不得用于反向选择模型。
