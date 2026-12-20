# ESWA Round-1 实质性大修逐项修改对照表（Revision Matrix R1）

- **基准版本**：`82a7a1e`（`elsarticle.cls` 31 页初稿）
- **修订分支**：`feat/neural-lns-controller`（`main` 保持 `a4cca60` 不变）
- **冻结声明**：本轮修订未修改 `dyna_search/`、`tests/` 或 `runs/paper_final/` 下任何算法、模型权重或实验数据；未重跑实验或重训网络；未正式投稿。
- **审查意见来源**：`E:\method\2.5d\submission_review\eswa_82a7a1e\review.md`
- **模板迁移**：已迁移至官方 Elsevier CAS 单栏模板 **`cas-sc.cls` v2.4**（TeX Live 2025 自带 `d:\texlive\2025\texmf-dist\tex\latex\els-cas-templates\cas-sc.cls` + `cas-model2-names.bst`）。注：直接访问 CTAN 镜像触发反机器人验证页，未做任何绕过，直接采用本地 TeX Live 2025 预装的官方最新 v2.4（`2024/05/04`）。

## 一、五项优先方法与严谨性问题

| 编号 | 审查意见 | 修订位置 | 具体修改内容 | 验证结果 |
|---|---|---|---|---|
| **P1** | 真实地形对照包含多种变化（高程置零同时影响 target-above-UAV、FoV、3D LoS、斜距与掠射角衰减；无效努力统计未区分原因） | [main.tex](main.tex) 摘要、[01_introduction.tex](sections/01_introduction.tex)、[03_formulation_adjoint.tex](sections/03_formulation_adjoint.tex)、[06_results.tex](sections/06_results.tex) §6.6、[07_discussion_conclusion.tex](sections/07_discussion_conclusion.tex)、[tbl_real_dem_cf.tex](tables/tbl_real_dem_cf.tex)、[fig4_real_dem_occlusion.pdf](figures/fig4_real_dem_occlusion.pdf)、[generate_eswa_latex_tables.py](../scripts/generate_eswa_latex_tables.py)、[generate_eswa_r1_figures.py](../scripts/generate_eswa_r1_figures.py) | 统一移除“单独测出遮挡损失 / wasted on blocked slopes”措辞，改为测量**高程相关可见性与传感器响应的综合影响**；采用审查建议句明确 Real-A 的 `20.1–21.7%` 为平坦规划分配给地形感知模型下不可用链接的努力比例；`fig4` 子标题与等高线图注同步改为 `unavail.` 与 `40%/70% fewer available FoV links`；指出纯 LoS 对照需固定高程/FoV/斜距权重并仅切换射线遮挡。 | 已核对 `real_dem.py:125–173, 334–343` 与 `instance.py:307–325` 及 `run_journal_stage3_final.py:520–522`。 |
| **P2** | 修正 Hybrid-PPO 专精控制器实际训练分布与测试边界 | [appendix.tex](sections/appendix.tex) Appendix A、[05_experimental_setup.tex](sections/05_experimental_setup.tex) §5.1、[07_discussion_conclusion.tex](sections/07_discussion_conclusion.tex) §7.2 | 完整写出 `build_specialist_train_sampler()` 两分支混合分布：15% 大网格分支（`48/64`, `K∈{4,5,6}`, `T∈{45,60}`, 60% 条件开启 `60°` 转向限制，平地、`γ=1.0`）与 85% 基础分支（明确 DEM `45%`、转角 `45%`、折扣 `20%` 均为该分支内**条件概率**，对应总体 `38.25% / 38.25% / 17.0%`）；明确 **`64×64` 参与了训练（期望 7.5%）**，`Smooth64_5s` 测试新实例/任务参数泛化，仅 `100×100` 为真正规模外推。 | 已核对 `scripts/run_lns_hybrid_train.py:87–115` 与 `scripts/run_lns_benchmarks.py:60–96`。 |
| **P3** | 限定小规模 MILP 证书、补全证明与退化情形 | [03_formulation_adjoint.tex](sections/03_formulation_adjoint.tex)（Cor. 1, Thm. 2, Prop. 2）、[06_results.tex](sections/06_results.tex) §6.1、[tbl_milp.tex](tables/tbl_milp.tex)、[tbl_complexity.tex](tables/tbl_complexity.tex) | ① **Prop. 2（原 Prop. 3）**补全显式链接约束（`β^{(t,0)}=b_t`、微步链传递、`b_t^+=β^{(t,M_t)}` 及未受影响单元恒等 `β^{new}=β^{prev}`），并严格限定适用于**离散努力、无额外转角限制的两个 5×5 实例组（MILP-5×5-S / M）**；② §6.1 “完全相同”改为“**在表中显示精度（5 位小数）下一致**”，并列明精确值 `0.1943417823 vs 0.1943418376` 与 `0.2050715779 vs 0.2050716437`（15/15 HiGHS Status 7 Optimal, `1e-6`）及 UU 平均差距 `0.00% / 0.09%`；③ **Cor. 1** 增补全部 `φ_r = 0` 的退化情形（任意可行分配最优，代码返回 `e=0`）；④ **Thm. 2** 改用含端点长度 **`L = t_b − t_a + 1`**，复杂度 **`O(L N d_M)`**。 | 已核对 `exact_milp.py:150–311`、`verify_milp_bounds.py:25–38` 与 `milp_verified_bounds.json`。 |
| **P4** | 区分限时接受检查与求解后完整审计 | [04_dyna_lns_algorithm.tex](sections/04_dyna_lns_algorithm.tex)（§4.1, §4.3, Alg. 3, Fig. 1）、[05_experimental_setup.tex](sections/05_experimental_setup.tex) §5.2、[06_results.tex](sections/06_results.tex) §6.5、[07_discussion_conclusion.tex](sections/07_discussion_conclusion.tex) | 对齐 `absrr.py:174–179` 与 `run_journal_stage3_final.py:185–189`：明确**循环内仅在启用 `θ_max` 时检查轨迹可行性**，随后读取时间戳 `t_chk ≤ t_0 + B`；**完整轨迹与努力预算审计**在求解返回后由外部评测器执行，并分开报告截止前 `COS_budget` 与端到端返回延迟/超限分布。 | 已核对源码与 Alg. 3 / Fig. 1 一致。 |
| **P5** | 明确统计分析顺序、约束因果与等价措辞、零超参数限定 | [01_introduction.tex](sections/01_introduction.tex)、[04_dyna_lns_algorithm.tex](sections/04_dyna_lns_algorithm.tex)、[05_experimental_setup.tex](sections/05_experimental_setup.tex) §5.3、[06_results.tex](sections/06_results.tex) §6.5 & §6.7、[07_discussion_conclusion.tex](sections/07_discussion_conclusion.tex)、[tbl_main_summary.tex](tables/tbl_main_summary.tex)、[tbl_external_sig.tex](tables/tbl_external_sig.tex) | ① 明确区分开发集、既有评测集和 2 个新增 Fresh 合成集；② 准确记录提交时间线：`2e0b44d` 仅含 `FAB-DP` / `Random-LNS` / `UU` 三个检验族，四个外部基线配对检验（表 8）系 **`3559dd4` 的后续核查（follow-up verification）**，不再称其事前预注册；③ 明确“未显著拒绝 ≠ 证明等效”，`UU` 与 `Random-LNS` 一致性由采样规则构造解释；④ §6.7 将热点集中、奖励信噪比与时间开销改为**待验证的机制假设（plausible mechanism hypotheses）**；⑤ 突出与 `FAB-DP` 的实际差距（10/12 均值领先、合成 3/6 显著、Real 裁片 0/6 显著、`100×100` 低 `81.1 bp = 0.811` 个百分点）；⑥ “零超参数”改为**无学习或自适应选择权重**（保留固定 15% 暖启动、`L_w=12`、3 温度档、`S_max=2`、`G=4`）。 | 已逐节核查无残留“zero-hyperparameter”或“pre-specified external”。 |

## 二、文献补充、创新性、可读性与框架图

| 项目 | 修订位置 | 修改内容与结果 |
|---|---|---|
| 补入 `Morin2023OSPV` (EJOR 305(1):53–63, 2023) 与 `Delavernhe2021MultiSensor` (EJOR 292(2):469–482, 2021) | [references.bib](references.bib)（23 条）、[01_introduction.tex](sections/01_introduction.tex)、[02_related_work.tex](sections/02_related_work.tex) §2.1、[tbl_novelty.tex](tables/tbl_novelty.tex) & [generate_eswa_latex_tables.py](../scripts/generate_eswa_latex_tables.py) | 完整对比异构多机耦合、转向限制、2.5D DEM 可见性与探测权重、增量窗口评价、按步努力预算与精确非线性局部评分；同步更新制表脚本防止重生成覆盖。 |
| 摘要压缩至 200–230 词，去密集符号与工程代号 | [main.tex](main.tex) | 替换 330 词旧摘要为精简版（实测 **223 词**），保留核心发现、10/12 领先、3/6 合成显著、100×100 劣势、5 裁片未达显著、峡谷不可用链接比例及无显著优于均匀选择结论。 |
| Highlights 合规精简（≤85 字符） | [main.tex](main.tex)、[highlights.tex](highlights.tex) | 5 条 Highlights 实测渲染长度 **73–80 字符**，移除 `1A/1B` 与 `UU` 内部代号。 |
| 减少旧代号与误导加速比口径 | 全文、`tbl_milp.tex`、`tbl_inc_microbench.tex` | `Table 1A/1B` → `MILP-5×5-S/M`；明确 `5.64×–11.77×` 仅为**孤立窗口评分微基准**，整次 `Op0` 为 `1.65×–2.97×`，未测得整规划器同等加速。 |
| 新增整体算法框架示意图 + 放大图表字体 | [fig0_framework_schematic.pdf](figures/fig0_framework_schematic.pdf)（新 Fig. 1）、[fig1](figures/fig1_anytime_curves.pdf)–[fig4](figures/fig4_real_dem_occlusion.pdf)、[generate_eswa_r1_figures.py](../scripts/generate_eswa_r1_figures.py) | 新增矢量框架图（修复 Box 1 标签 `Prop. 2` → **`Prop. 3`**）；重绘 Fig. 2/3/4/5（放大字体、放宽 Fig. 4a x 轴消除 `Real-A/B` 置信区间裁剪、同步 accurate terrain 标签）；`tbl_core_ablation` 升至 `\footnotesize` 并精简最右列至表注。 |

## 三、ESWA 规范、编译与复现核对

| 项目 | 修改与核查结果 |
|---|---|
| 浮动体位置修复 | 将所有 `cas-sc` 浮动体改为 `[pos=htbp]` 并添加 `\FloatBarrier`（`placeins`），彻底消除原版漂移：Fig. 1 位于第 9 页、Fig. 2 第 17 页、Fig. 3–4 第 18 页、Fig. 5 第 21 页、全部主表位于正文章节，**零主文浮动体泄漏至附录**。 |
| 附录交叉引用与字体警告 | 所有 `\ref{app:...}` 改为 `Appendix~\ref{app:...}`；`\UU` 改用 `\textup{UU}`，Fig. 1 图注移除 `\textsc` 消除 `cmss/m/sc` 警告。 |
| 行宽溢出与引用检查 | 修复全部 6 处正文/附录 `Overfull \hbox`（长路径改用 `\path{...}`）；`pdflatex + bibtex + pdflatex × 2` 退出码 0，**0 Errors、0 BibTeX Warnings、0 undefined references/citations、0 正文/附录 Overfull \hbox**。注：仅 `\maketitle` 内部存在 1 处 `cas-sc` 类自带 `Overfull \hbox (117.08pt)` 日志提示，视觉渲染页面第 1 页边距完全正常、无截断。 |
| 附录 D 复现口径 | 显式区分 **(1) 从冻结档案确定性重建表格/图表** 与 **(2) 重跑限时求解（受硬件/负载/调度影响，不承诺逐比特一致）**，记录提交链（`2e0b44d`、`3559dd4`、`82a7a1e` 及本轮 R1）、线程变量、并行数、数据路径与聚合顺序。 |
| 投稿前人工确认项 & GenAI 声明 | **按 Elsevier 政策将 `Declaration of generative AI and AI-assisted technologies in the writing process` 紧置于 `References` 正上方**（第 32 页），并明确保留作者、单位、邮箱、CRediT 贡献、经费、利益冲突、数据/代码访问（匿名审稿核查提示）以及 AI 工具具体版本号与作者人工审核确认占位符，**未替作者预先声明无利益冲突或已完成人工审核**。 |
