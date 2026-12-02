# 复现说明

仓库带有 11 个输入 CSV、四问的计算入口、已发布结果表和预览图。Q4 使用随仓库保存的 Q2 保真度及 Q3 响应模型输出。数据文件来自 [Zenodo CC BY 4.0 记录](../date/README.md)。

## 1. 环境

以下命令从仓库根目录运行。已验证环境为 macOS、Python 3.12.7 和 [requirements.txt](../requirements.txt) 中的版本。重算建议使用仓库副本，主流程会在副本的 `work/` 中更新结果。可用磁盘空间应能容纳新生成的中间表和图。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. 快速复核

以下命令直接使用已发布的冻结输入。第一条将 Q4 输出写到临时目录，开算前核验设计配置和输入哈希；第二条独立重跑 Q1 探针，并与公开表逐项比对。

```bash
q4_output="$(mktemp -d)"
python work/Q4/run_q4.py --output "$q4_output"
diff -u work/Q4/tables/baseline_radii.csv "$q4_output/tables/baseline_radii.csv"
python work/Q1/exploratory/check_q1_probe.py
```

## 3. 从原始数据重新计算

按下列顺序执行。Q1 的结果和图、Q2/Q3 的模型与呈现表均写回各自目录，先保存待核对的已发布版本。Q2 的运行期间同时检查原始输入和 Q1 产物，避免与 Q1 写入并行。

```bash
python work/Q1/run_q1.py
python work/Q1/revision/binary_checks.py
python work/Q1/render_q1.py

python work/Q2/run_q2.py
python work/Q2/revise_q2_reporting.py

python work/Q3/run_q3.py
python work/Q3/reporting/build_q3_reporting.py
```

Q3 的主入口生成模型、折表与原始预测。对读者呈现的条件潜伏期以 `work/Q3/reporting/` 为准，其中零支持格不提供估计值。

Q4 的快速复核以完全相同的冻结输入为准，可在重算前运行。若重算后仍用上面的 Q4 命令，脚本会检查上游文件是否与冻结输入逐字节一致。若有差异，先检查运行环境并比对表中的数值及支持状态，再使用原发布副本复核 Q4。图的字节级输出还可能受字体或绘图库影响。

## 4. 检查哪些结果

在独立的 Git 检出目录按上述顺序重算，公开的 30 张结果 CSV 与发布版逐字节一致。Q3 修正版的 120 个零支持行均保留状态，均值和区间为空。

| 阶段 | 可核对目标 | 对应结果 |
| --- | --- | --- |
| Q1 | 三重复森林准确率约 0.401。校正后的平坦型与双声型探针 AUC 约 0.655–0.658 | [重复分类](../work/Q1/tables/cv_repeated_summary.csv) · [探针结果](../work/Q1/tables/exploratory_binary_summary.csv) |
| Q2 | 模型族敏感性表为 54 行。等权、阈值 0.5 的三类声学半径约 89.9、150.5、180.1 米 | [模型族敏感性](../work/Q2/tables/model_family_radius_sensitivity.csv) · [半径主表](../work/Q2/tables/main_radius_table.csv) |
| Q3 | 八类多项逻辑回归折外对数损失约 1.1387。零支持行的条件潜伏期均值和区间留空 | [模型比较](../work/Q3/tables/joint_model_comparison.csv) · [修正版](../work/Q3/reporting/conditional_outcome_predictions.csv) |
| Q4 | 群体规模 8、双阈值均为 0.5 时，摄食后平坦型的有效半径约 89.9 米。超过边界的场景按表中的状态解释 | [基准半径](../work/Q4/tables/baseline_radii.csv) · [冻结输入](../work/Q4/design_lock.json) |

公开版保留各问的计算逻辑。移植时，Q2 报告重建改为核验当前运行产生的输入表，Q3 检查实际使用的 Data02，Q4 继续用原始哈希验证公开版中实际需要的输入。原工作区的会议记录、交付审计轨迹和部分中间文件由队伍保存。
