# 最终论文实验表格规划（零跨批次拼接原则）

> **强制铁律**：
> 1. **每张主表仅绑定唯一实验批次与唯一提交 SHA**，禁止把 Stage-1、Stage-2、隔离 `086d3e0` 检查或旧 `runs/paper_final/` 的均值、排名和 p 值拼在同一张显著性表里。
> 2. **只有**在作者明确决定需要“单批次 15 方法总表（全部统一在 `F_sw1_f45_p1` 或与原版并列）”时，才额外补跑对应单批次总表；现有数据已足以支撑**按科学问题分章组织的完整、无混杂表格体系**。

| 论文表号 | 所在章节 | 表格主题 | 唯一数据来源批次（提交 SHA） | 参评方法 / 变体 | 主统计单位与检验 | 关键说明 / 禁忌 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Table 1** | §2.3 | 相关研究方法与理论维度对比（文献定性表） | 核实文献库（无实验数据） | Brown, Washburn, Morin, Delavernhe, Wen, Gao (NGASP), Tran (DyNACO), Johnn (2023), 本文 | — | 纠正 `NGASP` 为 `Disc. scan`、`DyNACO` 为 `TSP/CVRP` |
| **Table 2** | §4.4 | 算子与增量窗口时间复杂度对照 | 理论推导 | 全时域重算 / 增量评价 / 单机 DP / 双机耦合 / 转角剪枝 | — | 显式标注 `K`、`T`、`L`、`N`、`d_M`、`\|E_A\|` |
| **Table 3** | §6.1 | 增量窗口评价数值精确性与微基准效率 | 复用 `runs/paper_final/` 孤立微基准（算法内核 `Thm. 2` 数学公式未变动） | `Incremental` vs `Full Recompute`（孤立窗口与完整 `Op0`） | 数值误差（`<3e-15`）+ 孤立加速比（`5.64×–11.77×` / `Op0`: `1.65×–2.97×`） | **必须与整规划器吞吐倍率 `1.16×–1.42×`（Table 5）分开陈述** |
| **Table 4** | §6.2 | 小规模无转角实例解质量核验（固定 32 步） | **Stage-2 Module D** (`d81c8c0`) + 参考证书 `milp_verified_bounds.json` | `Hybrid-DP-LNS`, `Original UU`, `Classical FAB-DP` vs HiGHS 参考解与对偶上界 | `n=15`；同时报 `opt_gap`、`dual_gap`、`≤1e-6%` 实例数 | 明确标注**固定步数、无转角、非时间受限**；严禁称启发式“精确证优” |
| **Table 5** | §6.3 | **核心机制消融 + 增量吞吐传导**（5 套件 × 9 变体） | **Stage-2 Module B** (`d81c8c0`) | `Full Hybrid-DP-LNS` vs `w/o Op0/1/2`, `with Op3`, `Single-DP Only`, `w/o Adjoint`, `w/o Incremental Eval`, `Classical FAB-DP` | 合成 `n=20/12`；Real-DEM **`n=5` 裁片为主**（`n=15` 放括号/附录）；Holm-`p` | 同表（或子表 5b）给出 `Δwarm=0.00 bp`、`steps/s`、`1.16×–1.42×` 吞吐倍率 |
| **Table 6** | §6.4 | **暖启动预算 × 精修 2×2 因子与机制解耦**（开发集） | **Stage-2 Module A** (`d81c8c0`) | `f15_p0_naive`（旧规则对照）、`f15/30/45/58 × p0/p1` | `n=16` / `n=12`；2×2 主效应、交互效应、Holm-`p` | 显式标注 `f15_p0_naive` 为同内核旧规则对照；如实写出 `Large80` `f30_p1` 仅 `sw=0.89` |
| **Table 7** | §6.4 | **主对比：冻结 `Hybrid-DP-LNS` vs 强基线**（13 套件） | **Stage-1 `final_eval`** (`402d86f`/`492bae1`) | `Hybrid-DP-LNS`, `Original UU`, `Legacy DyNA-Search`, `Unguided A-BSRR`, `Classical FAB-DP` | Synthetic `n=10/12/15/20`; Real-DEM **`n=5` 裁片为主**；Holm-`p` | `ZeroShot_100x100_8s` 使用同批次 `−74.82 bp`（`UU−FAB`）与 `−7.57 bp`（`Hyb−FAB`）；**禁止混入旧 `runs/paper_final` 外部基线** |
| **Table 8** | §6.4 | **原版 `086d3e0` 隔离配对核验**（7 套件） | **隔离补跑 `orig086_paired`** (`a2c95dd`) | `true_086d3e0`, `cur_f15_p0_naive`, `Hybrid (F_sw1_f45_p1)` | 同 Table 7；Holm-`p` | 直接证实相对真原版 `086d3e0` 的 `100×100` 增益（`+73.48 / +109.64 bp`，`25/25` 全胜）及旧规则对照一致性 |
| **Table 9** | §6.4 | 返回时间尾延迟与可行率汇总（13 套件汇总） | **Stage-1 `final_eval`** (`402d86f`/`492bae1`) | 同 Table 7（5 种方法） | Pooled median / p95 / max overrun (ms) + Feas% | 注明为 **13 套件汇总分布**，结合主机后台负载背景说明 |
| **Table 10** | §6.5 | **统一 `F_sw1_f45_p1` 外层控制器对照**（13 套件） | **Stage-2 Module E (`E_nn` + `E_hyb`)** (`d81c8c0`) | `Hybrid-DP-LNS (UU)`, `Random-LNS`, `Heuristic-ALNS`, `Adaptive-ALNS (Full)`, 及 3 个冻结神经迁移对照 | Friedman + paired Wilcoxon vs `UU` + Holm-`p`；Real-DEM `n=5` 裁片为主 | 明确标注 `E_hyb` 为**未重训冻结迁移对照**、`Adaptive-ALNS (Full)` 含 `Op3` 集合差异；`0/13` 不显著 ≠ 等效 |
| **Table 11** | §6.6 | **Real-DEM 地形感知 vs 平地规划综合影响**（6 组） | **Stage-2 Module C** (`d81c8c0`) | `Hybrid-DP-LNS` & `Classical FAB-DP`（地形感知 / 平地原始 / 重分配努力 / 不可用链接努力%） | **`n=5` 裁片为主**（`n=15` 补充） | 注明测量的是**高程相关可见性与传感器响应的综合影响** |
| **Appendix A–D** | 附录 | 外部基线补充核查（旧 `086d3e0` 口径）、`n=15` 补充检验、MILP 详式、13 套件完整明细与负载/提交谱系 | `runs/paper_final/`（仅限独立标注为旧 `086d3e0` 口径的补充表） + Stage-1/2 原始 JSON | `CMV`, `DACS`, `NGASP`, `FAB-Pointwise` 等 | 独立表头标注批次与提交 SHA | **绝不与 `F_sw1_f45_p1` 结果混排进同一 Friedman 排名或同一 Holm 家族** |

---

## 可选补跑决策提示（当前暂不执行）

若审稿前你认为论文**必须**在正文中呈现一张“**冻结 `Hybrid-DP-LNS (F_sw1_f45_p1)` 与 `CMV / DACS / NGASP / FAB-Pointwise` 等全部外部基线在同一批次、同一负载下直接配对的单一总表**”，可在确认本规划后再单独排期补跑该 1 个统一批次（约 1–2 小时）。当前不擅自启动新实验。
