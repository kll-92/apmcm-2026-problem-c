# 复核和交付要点

## 从具体差异开始复核

1. 记录发生争议的句子、表格坐标、两边版本和现有证据。先查输入、筛样、分组、计算口径、单位与舍入，再查模型实现。
2. 如果用户要求独立实现，先从原始输入或约定的共享输入重建，保存自己的代码、参数和结果版本，再打开对照产物。根据已保存的折外预测重算指标时，在记录中写清起点。
3. 把验证方式写明。仅能运行是运行检查，表值相符是结果核对，另写实现从约定输入重算是独立复算。逐条标为通过、失败或待核，记录通过标准和证据。
4. 归因后优先修改产生问题的一层。另存修订版，保留差异说明，找出需要重跑或更新的图、表、论文段落和下游接口。已冻结的范围按团队确认的边界处理。
5. 在[证据与复核记录](../assets/evidence-record.md)中给出可回查的行键、列、值和适用范围。证据不足时写明缺口、影响及下一次核验条件。

## 离线核对 CSV 证据

正文或摘要引用 CSV 里的明确数字时，可以用 [check_evidence.py](../scripts/check_evidence.py)。先人工从稿件核定声称的值与范围，再列成 JSON 清单，最后用脚本查实际结果表。计划让清单用于版本回归时，先保存已核定的清单，再重跑结果，避免用本轮新结果覆盖期望值。

工具需要 Python 3.9 或更新版本，使用标准库。从 Skill 目录运行内置的虚构示例。

```bash
python3 scripts/check_evidence.py assets/evidence-example/checks.json --root assets/evidence-example
```

在自己的项目中，将下面的路径替换为实际位置，默认 `--root` 为当前目录。

```bash
python3 /path/to/skill/scripts/check_evidence.py checks.json --root /path/to/project
```

清单是一个非空 JSON 数组。每项字段如下。

| 字段 | 填法 |
| --- | --- |
| `id` | 唯一证据编号，与稿件证据索引一致 |
| `table` | 相对项目根目录的 UTF-8 CSV 路径 |
| `where` | 一组按 CSV 原文精确匹配的列与字符串值。组合键应命中唯一一行 |
| `column` | 要读的目标列 |
| `expected` | JSON 数字做数值比较，JSON 字符串做精确文本比较。可用空字符串检查空单元格 |
| `abs_tol` | 可选且只用于数值。写明根据展示精度或验证协议选取的非负绝对容差，缺省为零 |

例如 `where` 为 `{"group": "treatment", "distance_m": "50"}`，`column` 为 `"response_probability"`。可用 `expected: 0.64` 和 `abs_tol: 0.005` 检查按两位小数呈现的值。需要严格检查舍入规则、百分比换算或计算公式时，在项目里单独复算，再用核查工具比较最终结果。

每项输出通过或失败。退出码 `0` 表示全部通过，`1` 表示表、定位或值存在问题，`2` 表示清单或项目根目录无效。工具只读数据并核对明确列出的值。证据是否充分、数字解释是否正确、模型能否复现和文件是否获准发布，仍由项目复核确认。

维护脚本时，从 Skill 目录运行 `python3 -m unittest discover -s scripts`。用隔离样例检查通过及失败路径，重点防止重复行键、重复 JSON 键或缺失输入造成误报通过。[math-skills 的回归验证做法](https://github.com/PositiveLoss/math-skills#regression-tests)

## 从证据写到成稿

- 先为关键主张编号，再用编号组织提纲和证据索引。按题面逐项检查所需的表、图或建议是否落到正文或附录。摘要和结论的数字也要能追到对应行列、生成脚本和适用条件。[Scientific Writing Skill](https://github.com/K-Dense-AI/scientific-agent-skills/blob/main/skills/scientific-writing/SKILL.md)
- 文稿评审时分开检查统计结论和呈现。抽查样本或分母、单位、场景、区间解释和正文措辞。排版后用最终 PDF 实页检查页码、图表引用和附录路径。检查导出图的坐标、单位和图例，并核对缺测、零支持与区间是否按原口径显示。[Scientific Visualization Skill](https://github.com/K-Dense-AI/scientific-agent-skills/blob/main/skills/scientific-visualization/SKILL.md)
- 复现材料分开组织原始输入、分析脚本和运行生成的输出。复现说明写明最小输入、环境、执行顺序、输出位置和比对范围。用户授权重算时，在隔离目录运行主要入口。若仅复核文稿，用现有结果表和可确认的记录核对。报告逐字节一致、容差内一致或未运行等实际结果。冻结交接时可附输入与产物版本或 SHA-256。[The Turing Way 的研究材料组织指南](https://book.the-turing-way.org/reproducible-research/compendia/#separating-methods-data-output)
- 封包时记录实际已检查的版本、匿名要求、支撑文件和 AI 使用情况。平台上传和回执是不同状态，按实际证据记录。

## 对外说明团队的做法

用读者能理解的问题和成果开篇，然后按「团队提问或决定 → AI 执行动作 → 证据 → 复核结果」串联。读过原记录再使用直接引语。做了删节、合并或转述时注明，供读者复制的示例也明确标注。只纳入授权公开且有用的文件。公开数据附来源和许可，将内部路径、账号及私人材料留在工作区。涉及上传时以用户授权为准。
