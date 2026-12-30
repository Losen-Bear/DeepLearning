# 第 4 组真实手写符号

五位书写者分别完成两轮八类单符号任务。第二轮以不同顺序呈现。每人 16 格，合计 80 格。原始与复核文件记录同一批样本，不能合并计成 160 张。

| 书写者 | 采集原件 | 同伴盲审 | 通过 |
| --- | --- | --- | ---: |
| A | [G04-A-raw.json](raw/G04-A-raw.json) | [G04-A-by-B.json](reviewed/G04-A-by-B.json) | 16 |
| B | [G04-B-raw.json](raw/G04-B-raw.json) | [G04-B-by-C.json](reviewed/G04-B-by-C.json) | 16 |
| C | [G04-C-raw.json](raw/G04-C-raw.json) | [G04-C-by-D.json](reviewed/G04-C-by-D.json) | 16 |
| D | [G04-D-raw.json](raw/G04-D-raw.json) | [G04-D-by-E.json](reviewed/G04-D-by-E.json) | 16 |
| E | [G04-E-raw.json](raw/G04-E-raw.json) | [G04-E-by-A.json](reviewed/G04-E-by-A.json) | 16 |

## 数据格式与核验

- [离线采集工具](../../tools/collector/index.html) 导出的 `inkmath-04/v1` JSON 含书写者代号、会话编号、保存时间与 `samples`。每格包括顺序、目标符号、笔画点列和时间。复核件增加复核者、独立标签和复核时间。
- [收件程序](../../src/collect.py) 将原件与复核件逐对核对，检查 A → B → C → D → E → A 的复核关系、会话唯一性、16 格顺序与坐标。点坐标范围为 0 至 1000。轨迹绘制后等比例裁剪居中为 24 × 24 灰度图。
- 标签不符、无法辨认、与公开输入像素完全相同的样本会被隔离。组内像素完全相同的副本全部隔离。逐像素检查无法排除近似重复。每类各 10 张通过，[原件及复核件 SHA-256](../../results/handwriting/summary.json) 可用于核对发布版本。
- 从仓库根目录运行 `python -B src/collect.py`，在 `outputs/` 查看笔迹核对 HTML、收件 CSV、汇总 JSON 和 `verified.npz`。小组已完成[正式外测](../../experiments/external-v1/README.md)，具体见[复现说明](../../docs/reproduction.md)。

## 使用边界

项目负责人确认五位参与者同意公开本批 10 份原样导出的文件，其中含会话编号、时间戳及完整轨迹。该确认只涵盖本批公开，未另行指定数据再利用许可。不要据此识别个人。其他批次需单独取得授权。样本仅来自五人，不能据此推断更广泛人群的手写表现。
