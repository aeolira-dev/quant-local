# 通用引擎实施进度

本文件记录开源通用引擎的模块完成度与验收边界。开发规则见 [AGENTS.md](../AGENTS.md)，需求口径见 [产品需求](requirements.md)，结构契约见 [系统架构](architecture.md)，A 股基础口径见 [A 股速查](a-share-basics.md)，单因子研究口径见 [单因子研究手册](single-factor-research-guide.md)。

---

## 0. 当前状态总览

- **当前阶段**：`Stage 0 + Stage 1 + Stage 2 通用引擎全部完成`
  - `data/`：28 个标准化 A 股数据集（扶摇、Tushare、腾讯、新浪、东方财富数据中心、可选 BaoStock），含渠道健康统计（无本地冷却熔断拦截）、宽基指数日线/实时快照多源兜底、事件流除权复权、严格 PIT 财报本期及无偏跨期原始字段（`prev_report_period`、`prev_deducted_profit_ttm`、`prev_revenue_yoy`、`prev_roe_ttm`、`prev_earnings_cash_content_ttm`，历史兼容保留 `pead_profit_accel`/`pead_rev_accel` 并明确数据层/因子层解耦边界）、`fetch_market_context()` 60 秒工作区隔离进程内短缓存与交易前复核快速降级保护（`allow_slow_fallback=False` 跳过新浪多页慢源与陈旧兜底）、本地 Parquet 历史库与 `doctor` 通用只读派生库（`history/_derived/<name>/year=*.parquet`）最新覆盖日期扫描（`derived_datasets`）。
  - `factors/`：24 个公开因子（含 `turnover_mean_20d`、`momentum_12_1`、PIT 财报与股东筹码因子）、依赖拓扑预热与 `3×MAD` + 申万行业 + 市值 OLS 截面中性化。
  - `strategies/`：可解释两段式策略运行器与 3 套纯代码公开示例策略（`demo_momentum_liquid`、`concept_trend_momentum`、`concept_first_to_second`），`run_check_exit()` 默认仅预拉 `realtime_quote` 与 `daily_bars`（PIT 财报/股东表改为仅在显式声明可选 `META.exit_datasets` 时按需预拉并保留回测 `readonly_views=True` 兼容路径），支持可选开放式 `META.category` 字符串（引擎仅内置 `multifactor` 与缺省兜底 `other`，本地 `config.toml` `[strategy_categories]` 可选映射展示名与说明）、策略家族可选元数据（`family_id`、`family_name`、`family_desc`、`variant_label`、`is_extension`、`variant_order`）及可选人工投研备注字段（`pros`、`cons`、`regime_fit`、`research_note`），零默认大模型调用。
  - `ledger/`：不可变运行归档 `runs/`、SQLite 原子防重认领（交易策略失败绝不释放；仅基础设施任务允许 `allow_retry_failed=True` 原子接管 `failed` 重试，`running`/`completed` 仍严格防重）、原名单 T+N 观察表与整数分前向模拟账本 `accounts/`（A 股 T+1、主板 100 股/科创板 200 股、涨跌停/停牌拒单、可选单笔买入当日成交额参与率上限 `max_daily_amount_participation_pct` 缩量与 `EXCEEDS_PARTICIPATION_CAP` 拒单、全额费率与滑点）。
  - `backtest/`：无幸存者偏差 PIT 历史面板、1:1 换码连续性、财报追溯重述冷静期、与实盘零偏差对齐的 PIT 财报跨期原始列（含 `prev_roe_ttm`、`prev_earnings_cash_content_ttm`）、跌停/停牌跨日顺延卖出、可选单笔买入当日成交额参与率容量约束（`max_daily_amount_participation_pct`，含缩量/拒单指标 `participation_shrunk_orders_count` / `participation_rejected_orders_count`）、注册制新股无涨跌幅规则、5 宽基含中证全收益基准超额统计、全量绩效归因与实战风控小指标（索提诺、卡玛/超额卡玛、最大回撤修复交易日数 `max_drawdown_recovery_days`、绝对/超额最长水下修复天数、日超额盈亏比、月度超额胜率）、Top-N 缓冲区调仓、零外部 crate Rust C-ABI v4 核 + Polars 加速、紧凑按日切片与 64 日分块惰性 PIT 财报预计算容器 `PrecomputedFactorStore`、多滑点共享每日初选/复核信号回测 `run_strategy_backtest_multi_fees`、按 `(name, size, mtime_ns)` 增量校验的内存+落盘轻量回测摘要索引缓存（`data/backtests/_cache/summary_index.json`）、体检与只读云端归档同步流水线（派生缓存与归档导出全链路字节级跳过未变分区、`_atomic_copy_if_changed` 轻量导出 `adjusted_daily/`、`archive_manifest.json` 幂等跳过、Google Drive 403 配额/瞬时网络错误不区分大小写退避重试、周频 PIT `financial_events` 自动追平且无 VIP 权限时显式降级跳过不阻断主归档、优先本地 `5m` 落盘后再执行 Drive 主归档同步与剩余分钟周期，以及本地 `history/minute_bars/` 零拷贝复用与「本地落盘→补传云端」直传快路径），支持保存回测时透传策略名、分类与家族元数据（兼容旧 `bt_*.json` 零重算推导回撤修复天数）并自动导出离线脱敏复盘报告。
  - `research/`：严格时序 `Train/Valid/Test(OOS)` + `embargo_days` 隔离切分、PIT ST 过滤、Newey-West HAC 校正、单因子七步研究流水线（透传全量风控归因指标、增强分年拆解与逐月超额明细）、原生多因子合成与三级消融/调仓频率横评流水线（`multifactor_lab.py`，仅样本内盲选冻结主方案、全消融对照方案全周期/OOS 累计收益与终值倍数、逐年收益与极端压力区间明细、无行业上限水分对照、持仓只数邻域、随机选股对照与 `initial_cash_yuan` 初始资金口径透传）、SQLite 无损风险与绝对收益列迁移、旧档 JSON 只读回填与确定性连接关闭（防 Windows 句柄占用）、后台异步研究任务（`fsjob_` / `mfjob_`）与前向/回测同场赛马。
  - `news/` & `entry/channels/`：巨潮公告、扶摇快讯与 Tushare 要闻采集归档，以及 Telegram、企业微信、Apprise 薄推送桥与零泄漏检查。
  - `report/`：全站离线单文件 HTML 统一收口为「1 个根入口 `<private>/index.html` + 2 个平级主入口（历史回测中心 `data/backtests/index.html` | 模拟盘中心 `reports/dashboard.html`）」与全站共享相对路径顶栏导航（`report/site_nav.py`、`report/portal.py`），历史回测体系形成「总入口 → 大分类独立总览页 `data/backtests/categories/<category_code>.html` → 策略家族专页 `data/backtests/families/<family_id>.html` → 单份因果诊断详报 `data/backtests/reports/<backtest_id>.html`」完整四级闭环，并在单份详报、策略家族专页与大分类总览页（简要版）首屏 Hero 紧下方统一置入全局一致的 6 条目「标准化策略规格名片」（适用池子范围、资金容量与执行口径、择时与止损风控、适用场景与核心优势、核心缺点与禁用边界、变体定位与推荐状态；优先人工覆写，缺项按 `params`/`META` 与规则体检自动兜底并显式提示未填容量/禁用边界）。历史回测中心（`report/backtest_report.py`）通过 `register_backtest_hub_provider`、`register_strategy_meta_provider`、`register_benchmark_bars_provider`、`register_backtest_aux_provider` 与 `register_backtest_nav_provider` 回调注入带进程内轻量缓存的只读数据，采用「Excel 合并大格策略家族（家族标题可点击且附直达家族专页按钮）+ 多版本小行 + 默认折叠拓展区 + 8 聚焦指标列」主表与大分类独立总览页入口栏，策略家族专页展示家族总述、全变体优缺点横向对比总表（核心 + 衍生对照 + 淘汰全部可见）及可选共同区间净值/回撤叠加 SVG；所有单策略历史回测详报按策略参数 `benchmark_index` 自动匹配主基准（如 `000300.SH` 优先配 `H00300.CSI`）并优先展示变体自身 `META.description`（`family_desc` 留给家族专页），保留固定 1→6 因果诊断骨架、一页诊断卡、Top 3 回撤/主升浪与 7 个经典关口体检、市场三态/申万行业/个股集中度归因及旧档零重算回撤修复推导；模拟盘中心保持三层钻取（`reports/dashboard.html` → `reports/accounts/<strategy_id>__v<version>.html` → `reports/<run_id>.html`），模拟盘总览与单策略累计报告均升级为基于 `report/charts.py` 的可交互 SVG 净值图（复用 `get_benchmark_bars_provider()` 叠加 `000852.SH` / `000300.SH` 宽基基准与同期累计超额、缺数显式提示绝不填零、跨建账日各自起点起绘不拉假横线、支持悬浮十字线/图例单击显隐/活跃多日默认聚焦与视图联动及盘中未结算新成交显式提醒），另保留独立的对外公开静态站脱敏导出器（`report/site_export.py`，同步修复 `render_nav_svg` 跨建账日对齐与单日新账户单点绘制）。
  - `entry/` & `.agents/plugins/quant-local/`：统一 CLI（含 `run draft/confirm` 与 `account mark` 的 `--no-refresh-portal`、`backtest cloud-sync` 晚间 `catchup` 接手盘后失败或遗漏日线补齐及 `--no-refresh-financial-events`、`backtest report`、`report portal`、`schedule generate --platform windows|linux` 与开发/生产隔离同步命令 `plugin status / sync`）、纯标准库 STDIO MCP 服务（31 个工具，`quant_run_draft` / `quant_run_confirm` / `quant_mark_account` 支持 `refresh_portal` 开关并默认向后兼容为 `true`，`quant_run_confirm` 支持可选 `compact=true` 裁剪 MCP 返回载荷至 ~4–6 KB 且保持离线 HTML 研报与 `runs/` 归档完整不变，`quant_list_strategies` 支持 `confirm_window` 过滤与 `compact=true` 精简列举，`quant_research_factor_study` / `quant_research_multifactor_study` 缺省 `end_date` 自动对齐本地历史库最新交易日，`quant_backtest_report(backfill_missing=true)` 与 `quant_refresh_portal` 零重算同步重绘单份报告、策略家族专页、大分类总览页、回测中心与根入口，带自动热重载外壳与全站门户增量刷新联动）、实时复核窗口 `earliest_time` 定时早触发护栏与 `check_trading_day_if_scheduled()` 同工作区 10 分钟/同自然日短缓存、缓冲池自动模拟老持仓 `sw_industry` 优先复用本地 `history/aux/sw_industry.parquet` 与 `cache/sw_industry/` 最近一日缓存、环境变量/可移植 `$HOME` 路径解析的 Windows PowerShell 与 Linux `crontab` 双平台定时脚本生成与单一模板源 Antigravity 插件包（`SKILL.md` 内置生产运行目录只读与上游优先单向同步硬约束）。
  - `core/config.py`：支持单一 `QUANT_PRIVATE_DIR`、按 `QUANT_PRIVATE_CODE_DIR` / `QUANT_DATA_DIR` / `QUANT_STATE_DIR` 分离覆盖、`[data.endpoints]` / `[channels.endpoints]` 及环境变量服务基址覆盖、`[cloud_archive]` / `QUANT_GDRIVE_*` 云端归档目录覆盖、`[[backtest.symbol_migrations]]` 自定义 1:1 换码连续性扩展、`[report.backtest]` 副基准（`secondary_benchmark`，支持 `"none"` 关闭）与自定义压力窗口、`[strategy_categories]` 可选分类展示映射与 `slot_kind` 剖析插槽绑定（亦支持策略 `META.slot_kind`）、`[strategy_families]` 可选策略家族/拓展变体及标准化规格名片与人工投研备注，以及无本机私人目录时的 `QUANT_EPHEMERAL_WORKSPACE=1` 云端/CI 临时工作区模式。

---

## 1. 阶段完成仪表盘

| 阶段 | 目标 | 状态 | 完成度 |
| --- | --- | --- | :---: |
| **Stage 0** | 仓库 Git 基线、AI 规范、需求定稿、架构契约与参考库盘点 | **已完成** | 4 / 4 |
| **Stage 1** | 第一版最小可用闭环（两段式选股 → 离线 HTML 研报 → 原名单复盘与前向模拟 → CLI/MCP/定时任务） | **已完成** | 7 / 7 |
| **Stage 2** | 平级扩展（28 数据集、股东 PIT 因子、公开静态站导出、`backtest/` + Rust 核、`research/` 单因子七步与原生多因子合成研究、全站双主入口统一报告与策略回测/单策略模拟归档体系、`news/` 与多渠道推送、31 工具 MCP 插件） | **已完成** | 全部完成 |

---

## 2. 已落地模块与核心能力清单

- [x] **T0.1–T0.4**：仓库基线、[AGENTS.md](../AGENTS.md)、[产品需求](requirements.md)、[系统架构](architecture.md)、[参考仓库手册](references.md)、[A 股速查](a-share-basics.md) 与防过度调参四原则。
- [x] **T1.0–T1.6**：`core/` 配置与数据模型、`data/` 多源适配与健康度路由、`factors/` 独立因子库与拓扑预热、`strategies/` 两段式运行器与 3 套公开策略、`ledger/` 不可变档案与前向模拟账本、`report/` 离线 HTML 研报、`entry/` CLI 与零依赖 STDIO MCP。
- [x] **T2.1 独立公开静态站导出器**：`report/site_export.py` 支持脱敏归一化净值曲线导出、原子 staging 与 `find_leaks` 零泄漏闸门。
- [x] **T2.2 历史回测引擎与 Rust v4 加速核**：`backtest/` 涵盖无幸存者偏差 PIT 面板、1:1 换码连续性（`backtest/symbol_continuity.py`，支持 `[[backtest.symbol_migrations]]` 扩展）、财报重述冷静期、无偏跨期 PIT 财务原始列（`prev_roe_ttm` / `prev_earnings_cash_content_ttm` 等，与实盘 `financial_ttm` 零偏差对齐）、跌停/停牌跨日顺延卖出、单笔买入当日成交额参与率上限（`max_daily_amount_participation_pct` 按整手缩量与不足最低股数 `EXCEEDS_PARTICIPATION_CAP` 拒单）、紧凑分块预计算存储（`PrecomputedFactorStore`）与多滑点共享信号状态机（`run_strategy_backtest_multi_fees`）、注册制新股无涨跌幅规则、5 宽基含全收益基准对比、全量风控归因指标（索提诺、卡玛/超额卡玛、绝对/超额水下修复天数、日超额盈亏比、月度超额胜率）、Rust C-ABI v4 / Python 同契约 0 分对账、以及动态年份发现与可配置目录的云端归档及分钟线增量同步。
- [x] **T2.3 单因子/多因子研究与同场赛马**：`research/` 涵盖 `factor_lab.py` 标准初池与单因子七步检验（缺省 `end_date` 自动对齐本地最新交易日；私人因子仅声明 `required_datasets=("financial_ttm",)` 即自动挂载 `financial_events` 全套本期与 `prev_*` 原始列；透传全量绩效归因、增强逐年与逐月超额明细）、`multifactor_lab.py` 原生多因子合成（`Rank [0,100]` / `Z-Score`、`cap_quantile` 封顶、`filter_drop` 前端硬踢、`penalty` 单边扣分、三级消融×调仓频率横评、严格仅样本内盲选冻结主方案、全消融对照方案全周期/OOS 累计收益与终值倍数、逐年收益与极端压力区间明细、无行业上限水分对照、持仓只数邻域、压力窗口统计与 `initial_cash_yuan` 资金口径透传）、`diagnostics.py` 衰减/随机基线对照、`store.py` 实验与 `multifactor_studies` 试错账本（含 SQLite 10 列风险与绝对收益无损迁移、旧档 JSON 只读回填与确定性连接关闭）、`jobs.py` 单因子/多因子异步子进程（`fsjob_`/`mfjob_`），以及 `report/factor_report.py` 与 `report/multifactor_report.py` 离线单文件复盘报告及双向互跳总索引页（支持零重算重刷、缺失补导与 `--overwrite` 批量原位重导，严格剥离绝对金额字段）。
- [x] **T2.4 新闻情绪与多渠道推送**：`news/` 与 `entry/channels/` 纯标准库落地并接入 CLI/MCP，支持自定义服务基址覆盖。
- [x] **T2.5 全站双主入口统一报告与策略回测/单策略模拟归档体系**：新增 `report/site_nav.py`、`report/backtest_report.py`、`report/account_report.py` 与 `report/portal.py`，统一收口 `<private>/index.html` 根入口、历史回测中心（`data/backtests/index.html` + `data/backtests/reports/<backtest_id>.html`，支持开放式 `META.category`、可选 `[strategy_categories]` 展示映射与 `slot_kind` 插槽绑定、可选副基准开关与自定义压力窗口，以及 `multifactor` 下挂单因子/多因子附属子页）与模拟盘中心三层钻取（`reports/dashboard.html` → `reports/accounts/<strategy_id>__v<version>.html` → `reports/<run_id>.html`），全站相对路径零断链且严格守住 `report/` 单向依赖与 `report/site_export.py` 公开静态站隔离边界；接入 CLI（`backtest report`、`report portal`）、MCP（`quant_backtest_report`、`quant_refresh_portal`）及日常运行/回测/研究后自动增量刷新。
- [x] **公私物理分离、去硬编码与云端开发适配**：公开仓零私人策略/因子名称（含哈希化自扫描 `tests/test_public_repo_hygiene.py` 自动化防泄漏门禁，零明文拼接敏感词）与零本机路径残留，无写死截止日期或年份范围，支持云端沙盒与 CI 零配置跑通全仓单元测试。

---

## 3. 验证边界说明

- **离线可复现验证**：仓库内全部单元测试（含合成行情、PIT 防前视、Rust/Python 撮合对账、报告脱敏、MCP 协议与公开仓防泄漏检查）均可在无网络、无 API Key、无本机私人目录的环境中独立通过。
- **需本机真实环境自行验证的项**：实网数据接口连通性（依赖用户自备 `FUYAO_API_KEY` / `TUSHARE_TOKEN` 或免 Key 源）、多年真实全市场历史库回测、跨多日真实前向模拟账本跟踪、以及 Telegram/企业微信/Apprise 外部群组实发。
