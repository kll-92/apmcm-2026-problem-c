# 2026 APMCM C 题 · 非洲企鹅声学通信

这个项目用 2026 年亚太地区大学生数学建模竞赛 C 题，演示两人队如何与 AI 协作完成一次可复查的建模。读者可以看每一问为什么选这个方法、哪些提问改变了结果，以及怎样用原始数据和脚本复算。仓库同时提供一份可单独安装的 Codex Skill，可用于其他建模题。

[竞赛题目发布页](https://m.saikr.com/contest/notice_detail/50845) · [原始研究](https://doi.org/10.12688/openreseurope.24618.1) · [研究数据](https://doi.org/10.5281/zenodo.21376649)

## 从哪里开始

| 想看什么 | 入口 |
| --- | --- |
| 团队提出了什么问题，Codex 做了什么，谁核对了结果 | [案例复盘](docs/case-study.md) |
| 一张方案卡从候选到验收怎么填 | [Q3 方案卡实例](docs/decision-example-q3.md) |
| 如何在本地查看结果和复跑四问 | [复现说明](docs/reproduce.md) |
| 如何在下一次比赛使用这套工作方式 | [mathmodel-evidence-workflow Skill](skills/mathmodel-evidence-workflow/SKILL.md) |
| 原始数据从哪里来 | [数据来源与授权](date/README.md) |

## 四问怎么衔接

Q1 对照三种声型在声学特征上的差异。Q2 使用独立的传播数据建保真度曲线，Q3 使用配对回放数据建组响应模型。Q4 按声型、距离和情境连接 Q2、Q3 的模型输出，计算声学与行为条件都满足的距离。传播记录与回放记录分别保留各自的样本口径。

| 问题 | 主要方法 | 结果入口 |
| --- | --- | --- |
| Q1 · 三类叫声能否用所给特征区分 | 非参数检验、效应量、按日期留组的嵌套验证 | [重复验证结果](work/Q1/tables/cv_repeated_summary.csv) · [二分类探针](work/Q1/tables/exploratory_binary_summary.csv) |
| Q2 · 信号随距离如何衰减 | 留一距离比较保序回归、GAM 和指数衰减 | [情景半径表](work/Q2/tables/main_radius_table.csv) · [模型族敏感性](work/Q2/tables/model_family_radius_sensitivity.csv) |
| Q3 · 回放后是否响应、怎样响应、多久响应 | 按实验编号留组比较三类概率模型，潜伏期按行为条件单列 | [配对响应](work/Q3/tables/paired_effects.csv) · [候选模型对照](work/Q3/tables/joint_model_comparison.csv) · [代表距离潜伏期](work/Q3/reporting/latency_representative_summary.csv) |
| Q4 · 哪些距离满足通信情景 | 在共同支持域内同时约束传播保真度与组响应概率 | [基准情景](work/Q4/tables/baseline_radii.csv) · [噪声情景](work/Q4/tables/noise_acoustic.csv) |

![三类叫声的合成保真度曲线与情景阈值](work/Q2/figures/q2_02_composite_thresholds.png)

等权保真度达到 0.5 的声学情景半径分别为 89.9 米（平坦型）、150.5 米（调制型）和 180.1 米（双声型）。这组数依赖阈值、合成方式和模型，实际听觉阈值需要独立验证。行为端观察到自然声回放有 90/139 次组响应，对照有 18/139 次，计数单位为回放场次。[声学结果](work/Q2/tables/main_radius_table.csv) · [配对响应](work/Q3/tables/paired_effects.csv)

## 目录

- `date/` 保存 11 个建模输入 CSV 及上游归属。
- `work/Q1/` 至 `work/Q4/` 保存分析入口、代表性结果、图和 Q4 所需的冻结输入。
- `docs/` 保存面向读者的案例与复现说明。
- `skills/mathmodel-evidence-workflow/` 保存可独立使用的 Skill 和模板。

公开版保留了复现所需的材料。原参赛论文、签名控制页、聊天全文和上传材料归档在队伍工作区。

## 安装 Skill

将整个 `skills/mathmodel-evidence-workflow/` 复制到自己的 Codex Skill 目录。例如从仓库根目录执行：

```bash
mkdir -p "${CODEX_HOME:-$HOME/.codex}/skills"
cp -R skills/mathmodel-evidence-workflow "${CODEX_HOME:-$HOME/.codex}/skills/"
```

在 Codex 对话中可以用 `$mathmodel-evidence-workflow` 调用。示例请求如下。

> 用这个 Skill 阅读题面和数据，先输出第 1 问的方案卡。等我确认方案后再写脚本，完成后给我结果表和复算入口。
