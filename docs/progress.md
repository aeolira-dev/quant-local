# 通用引擎实施进度

本文件记录开源通用引擎的模块完成度与验收边界。开发规则见 [AGENTS.md](../AGENTS.md)，需求口径见 [产品需求](requirements.md)，结构契约见 [系统架构](architecture.md)，A 股基础口径见 [A 股速查](a-share-basics.md)，单因子研究口径见 [单因子研究手册](single-factor-research-guide.md)。

---

## 0. 当前状态总览

- **当前阶段**：`Stage 0 + Stage 1 + Stage 2 通用引擎全部完成`
  - `data/`：28 个标准化 A 股数据集（扶摇、Tushare、腾讯、新浪、东方财富数据中心、可选 BaoStock），含渠道健康统计（无本地冷却熔断拦截）、宽基指数日线/实时快照多源兜底、事件流除权复权、严格 PIT 财报本期及无偏跨期原始字段（`prev_report_period`、`prev_deducted_profit_ttm`、`prev_revenue_yoy`、`prev_roe_ttm`、`prev_earnings_cash_content_ttm`，历史兼容保留 `pead_profit_accel`/`pead_rev_accel` 并明确数据层/因子层解耦边界）与本地 Parquet 历史库。
  - `factors/`：24 个公开因子（含 `turnover_mean_20d`、`momentum_12_1`、PIT 财报与股东筹码因子）、依赖拓扑预热与 `3×MAD` + 申万行业 + 市值 OLS 截面中性化。
  - `strategies/`：可解释两段式策略运行器与 3 套纯代码公开示例策略（`demo_momentum_liquid`、`concept_trend_momentum`、`concept_first_to_second`），零默认大模型调用。
  - `ledger/`：不可变运行归档 `runs/`、SQLite 原子防重认领、原名单 T+N 观察表与整数分前向模拟账本 `accounts/`（A 股 T+1、主板 100 股/科创板 200 股、涨跌停/停牌拒单、全额费率与滑点）。
  - `backtest/`：无幸存者偏差 PIT 历史面板、1:1 换码连续性、财报追溯重述冷静期、与实盘零偏差对齐的 PIT 财报跨期原始列（含 `prev_roe_ttm`、`prev_earnings_cash_content_ttm`）、跌停/停牌跨日顺延卖出、注册制新股无涨跌幅规则、5 宽基含中证全收益基准超额统计、全量绩效归因与实战风控小指标（索提诺、卡玛/超额卡玛、绝对/超额最长水下修复天数、日超额盈亏比、月度超额胜率）、Top-N 缓冲区调仓、零外部 crate Rust C-ABI v3 核 + Polars 加速、体检与只读云端归档同步流水线。
  - `research/`：严格时序 `Train/Valid/Test(OOS)` + `embargo_days` 隔离切分、PIT ST 过滤、Newey-West HAC 校正、单因子七步研究流水线（透传全量风控归因指标、增强分年拆解与逐月超额明细）、原生多因子合成与三级消融/调仓频率横评流水线（`multifactor_lab.py`，仅样本内盲选冻结主方案、全消融对照方案全周期/OOS 累计收益与终值倍数、逐年收益与极端压力区间明细、无行业上限水分对照、持仓只数邻域、随机选股对照与 `initial_cash_yuan` 初始资金口径透传）、SQLite 无损风险与绝对收益列迁移、旧档 JSON 只读回填与确定性连接关闭（防 Windows 句柄占用）、后台异步研究任务（`fsjob_` / `mfjob_`）与前向/回测同场赛马。
  - `news/` & `entry/channels/`：巨潮公告、扶摇快讯与 Tushare 要闻采集归档，以及 Telegram、企业微信、Apprise 薄推送桥与零泄漏检查。
  - `report/`：离线单文件脱敏 HTML 研报；单因子与多因子离线复盘报告统一采用“首屏 4 张人话收益风控主卡（含本金折算、基准与 2x 滑点）+ 紧凑统计速览条 + 默认展开实战决策页 + 默认折叠研究审计抽屉（支持一键全展/收起与锚点自动展开，零数据丢失，无回测优雅回退）”，多因子报告配备各方案核心收益对比简表（兼容旧档复利估算标注）与支持 `[实际收益 / 超额收益 / 详细模式]` 纯前端一键切换的逐年/压力区间对比矩阵；双总索引页（`data/research/reports/index.html` ↔ `data/research/multifactor_reports/index.html`）紧跟定性评级展示可排序 `OOS 1x 年化收益` 与全周期收益副行，并与夏普、最大回撤、超额回撤、超额卡玛及换手率列一并支持离线检索排序；另有可配置精选策略的多策略总览看板与独立公开静态站脱敏导出器。
  - `entry/` & `.agents/plugins/quant-local/`：统一 CLI、纯标准库 STDIO MCP 服务（29 个工具，带自动热重载外壳）、定时任务生成与可独立安装的 Antigravity 插件模板。
  - `core/config.py`：支持单一 `QUANT_PRIVATE_DIR`、按 `QUANT_PRIVATE_CODE_DIR` / `QUANT_DATA_DIR` / `QUANT_STATE_DIR` 分离覆盖，以及无本机私人目录时的 `QUANT_EPHEMERAL_WORKSPACE=1` 云端/CI 临时工作区模式。

---

## 1. 阶段完成仪表盘

| 阶段 | 目标 | 状态 | 完成度 |
| --- | --- | --- | :---: |
| **Stage 0** | 仓库 Git 基线、AI 规范、需求定稿、架构契约与参考库盘点 | **已完成** | 4 / 4 |
| **Stage 1** | 第一版最小可用闭环（两段式选股 → 离线 HTML 研报 → 原名单复盘与前向模拟 → CLI/MCP/定时任务） | **已完成** | 7 / 7 |
| **Stage 2** | 平级扩展（28 数据集、股东 PIT 因子、公开静态站导出、`backtest/` + Rust 核、`research/` 单因子七步与原生多因子合成研究及离线复盘报告/总索引、`news/` 与多渠道推送、29 工具 MCP 插件） | **已完成** | 全部完成 |

---

## 2. 已落地模块与核心能力清单

- [x] **T0.1–T0.4**：仓库基线、[AGENTS.md](../AGENTS.md)、[产品需求](requirements.md)、[系统架构](architecture.md)、[参考仓库手册](references.md)、[A 股速查](a-share-basics.md) 与防过度调参四原则。
- [x] **T1.0–T1.6**：`core/` 配置与数据模型、`data/` 多源适配与健康度路由、`factors/` 独立因子库与拓扑预热、`strategies/` 两段式运行器与 3 套公开策略、`ledger/` 不可变档案与前向模拟账本、`report/` 离线 HTML 研报、`entry/` CLI 与零依赖 STDIO MCP。
- [x] **T2.1 独立公开静态站导出器**：`report/site_export.py` 支持脱敏归一化净值曲线导出、原子 staging 与 `find_leaks` 零泄漏闸门。
- [x] **T2.2 历史回测引擎与 Rust v3 加速核**：`backtest/` 涵盖无幸存者偏差 PIT 面板、1:1 换码连续性（`backtest/symbol_continuity.py`）、财报重述冷静期、无偏跨期 PIT 财务原始列（`prev_roe_ttm` / `prev_earnings_cash_content_ttm` 等，与实盘 `financial_ttm` 零偏差对齐）、跌停/停牌跨日顺延卖出、注册制新股无涨跌幅规则、5 宽基含全收益基准对比、全量风控归因指标（索提诺、卡玛/超额卡玛、绝对/超额水下修复天数、日超额盈亏比、月度超额胜率）、Rust C-ABI v3 / Python 同契约 0 分对账、以及云端归档与分钟线增量同步。
- [x] **T2.3 单因子/多因子研究与同场赛马**：`research/` 涵盖 `factor_lab.py` 标准初池与单因子七步检验（私人因子仅声明 `required_datasets=("financial_ttm",)` 即自动挂载 `financial_events` 全套本期与 `prev_*` 原始列；透传全量绩效归因、增强逐年与逐月超额明细）、`multifactor_lab.py` 原生多因子合成（`Rank [0,100]` / `Z-Score`、`cap_quantile` 封顶、`filter_drop` 前端硬踢、`penalty` 单边扣分、三级消融×调仓频率横评、严格仅样本内盲选冻结主方案、全消融对照方案全周期/OOS 累计收益与终值倍数、逐年收益与极端压力区间明细、无行业上限水分对照、持仓只数邻域、压力窗口统计与 `initial_cash_yuan` 资金口径透传）、`diagnostics.py` 衰减/随机基线对照、`store.py` 实验与 `multifactor_studies` 试错账本（含 SQLite 10 列风险与绝对收益无损迁移、旧档 JSON 只读回填与确定性连接关闭）、`jobs.py` 单因子/多因子异步子进程（`fsjob_`/`mfjob_`），以及 `report/factor_report.py` 与 `report/multifactor_report.py` 离线单文件复盘报告（首屏 4 张人话收益风控主卡 + 统计速览条 + 默认展开决策主屏 + 默认折叠审计抽屉 + 多方案实际/超额/详细三模式切换矩阵 + 月度超额热力矩阵）及含可排序 `OOS 1x 年化收益`、夏普、回撤、超额回撤与超额卡玛列的双向互跳总索引页（支持零重算重刷、缺失补导与 `--overwrite` 批量原位重导，严格剥离绝对金额字段）。
- [x] **T2.4 新闻情绪与多渠道推送**：`news/` 与 `entry/channels/` 纯标准库落地并接入 CLI/MCP。
- [x] **公私物理分离与云端开发适配**：公开仓零私人策略/因子与本机路径残留，内置 `tests/test_public_repo_hygiene.py` 自动化防泄漏门禁，支持云端沙盒与 CI 零配置跑通全仓单元测试。

---

## 3. 验证边界说明

- **离线可复现验证**：仓库内全部单元测试（含合成行情、PIT 防前视、Rust/Python 撮合对账、报告脱敏、MCP 协议与公开仓防泄漏检查）均可在无网络、无 API Key、无本机私人目录的环境中独立通过。
- **需本机真实环境自行验证的项**：实网数据接口连通性（依赖用户自备 `FUYAO_API_KEY` / `TUSHARE_TOKEN` 或免 Key 源）、多年真实全市场历史库回测、跨多日真实前向模拟账本跟踪、以及 Telegram/企业微信/Apprise 外部群组实发。
