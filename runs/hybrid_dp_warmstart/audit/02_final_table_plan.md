# 最终论文实验表格规划（v4.1 — 四问题结构，零跨批次拼接）

> **强制铁律**：每张表绑定**唯一实验批次、提交 SHA 与负载记录**；禁止跨批次拼接均值、排名或 p 值。**已停止新增实验与算法调参，暂不重训 GNN/PPO。**

## 正文表格（按第六章四个核心问题组织）

| 论文表号 | 所在章节 | 表格主题 | 唯一数据来源批次（提交 SHA） | 参评方法 / 变体 | 主统计单位 / 关键口径 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Table 1** | §2.3 | 相关研究方法与理论维度对比（**已锁定黑字**） | 核实文献库 | Brown, Washburn, Morin, Delavernhe, Wen, Gao, Tran, Johnn, 本文 | 已在本地 `paper_eswa/` 锁定 |
| **Table 2** | §4.4 | 算法复杂度对照（**显式区分两阶段复杂度**） | 理论推导 | ① 窗口候选评价 $O(LNd_M)$；② **接受后全局缓存同步最坏 $O(TNd_M)$**；③ 局部伴随刷新 $O(LNd_M)$；④ 单机 DP $O(T\|E_A\|d_A)$ | 绝不将候选评分复杂度与接受后同步混为一谈 |
| **Table 3** | §6.1 | **评价准确性与微基准效率** | 既有 `runs/paper_final/` 孤立微基准（`Thm. 2` 数学公式未变动） | 增量窗口评价 vs 全时域重算 | 误差 `<3e-15`；孤立加速 `5.64×–11.77×`（`Op0`: `1.65×–2.97×`） |
| **Table 4** | §6.1 | **整规划器吞吐量—等时收益传导** | **Stage-2 Module B** 子集 (`d81c8c0`) | `Full Hybrid-DP-LNS` vs `w/o Incremental Eval`（5 套件） | `Δwarm=0.00 bp`、**平均剩余预算相近**（实测最大均值差 `1.502 ms`，位于 `Smooth64_5s`）、吞吐 `1.16×–1.42×`、`5/5` 全胜 |
| **Table 5** | §6.2 | **精简同批次外部基线主对比**（7 套件 × 5 方法） | **独立补跑 `ext7`** (`9f656e1`) | `Hybrid-DP-LNS`, `Classical FAB-DP`, `CMV`, `DACS`, `NGASP`（适配实现及冻结配置，`DACS`/`NGASP` 为 `12` 只蚂蚁） | 合成 `n=10/12/15/20`；Real-DEM **`n=5` 裁片为主**；`107/107` 仅作实例均分描述性结果；`100×100` 对 `FAB-DP` 未检出显著差异 |
| **Table 6** | §6.2 | **13 套件强优化基线主对比与尾延迟** | **Stage-1 `final_eval`** (`402d86f`/`492bae1`) | `Hybrid-DP-LNS`, `Original UU`, `Legacy DyNA-Search`, `Unguided A-BSRR`, `Classical FAB-DP` | `11/13` 均值领先 `FAB-DP`（合成 `4/7` Holm 显著）；Pooled p95 `50.2 ms`；100% 可行 |
| **Table 7** | §6.2 | **小规模无转角解质量核验**（固定 32 步） | **Stage-2 Module D** (`d81c8c0`) + `milp_verified_bounds.json` | `Hybrid-DP-LNS`, `Original UU`, `Classical FAB-DP` vs HiGHS `15/15` 参考解与对偶上界 | 严格区分参考证优、`opt_gap`（`Table1B`: 均值 `1.44e-7%`, `14/15` ≤ `1e-6%`, `15/15` ≤ `2e-6%`）与 `dual_gap` |
| **Table 8** | §6.3 | **核心机制消融与适用边界**（5 套件 × 9 变体） | **Stage-2 Module B** (`d81c8c0`) | `Full` vs `w/o Op0/1/2`, `with Op3`, `Single-DP Only`, `w/o Adjoint`, `w/o Incremental Eval`, `FAB-DP` | 伴随与增量贡献强；`Op2` 仅 `1/5` Holm 显著；Real-DEM `n=5` 裁片为主 |
| **Table 9** | §6.4 | **Real-DEM 地形感知综合效应**（6 组） | **Stage-2 Module C** (`d81c8c0`) | `Hybrid-DP-LNS` & `FAB-DP`（地形感知 / 平地原始 / 重优化 / 不可用努力%） | **`n=5` 裁片为主**（`n=15` 放附录）；高程相关可见性与传感器响应综合影响 |

## 附录表格（移出正文以聚焦核心科学主线）

| 附录表号 | 内容 | 唯一数据来源批次（提交 SHA） | 说明 |
| :--- | :--- | :--- | :--- |
| **Table A1** | 原版 `086d3e0` 隔离配对核验（7 套件 × 3 方法） | `orig086_paired` (`a2c95dd`) | 验证 `cur_f15_p0_naive` 同内核旧规则一致性（`0/7` 显著）与对原版 `100×100` `25/25` 全胜 |
| **Table A2** | 完整 `1-sweep` 预算 × 精修 2×2 因子与敏感性矩阵 | **Stage-2 Module A** (`d81c8c0`) | `f15/30/45/58 × p0/p1` + 旧规则对照；如实记录 `Large80` `f30_p1` 仅 `sw=0.89` |
| **Table A3** | 统一 `F_sw1_f45_p1` 外层控制器完整矩阵（13 套件） | **Stage-2 Module E** (`d81c8c0`) | `Random`, `Heuristic`, `Adaptive (Full)` + 3 个冻结神经迁移对照（均 `0/13` Holm 显著赢 `UU`） |
| **Table A4** | `ext7` 与 Stage-1/2 `n=15` 实例级补充检验、25 点 Anytime 摘要与尾延迟分项 | 对应各单一批次原始 JSON | 明确标为补充/次要信息，绝不混拼 |
| **Table A5** | 软硬件环境、提交 SHA、种子规范、随机化顺序与共享主机负载审计总表 | `01_audit_experiment_report.md` | 完全可复现谱系 |
| **Appendix B** | 无转角离散努力紧化 MILP 完整变量、约束与 `Prop. 2` 证明 | 原文 §3.4 迁入 | 不打断正文第 3 章核心理论向第 4 章的过渡 |
