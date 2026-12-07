# B 站「量化舵」量化视频调研笔记与 Qlib 对照缺陷交接

本文档整理 B 站 UP 主 **量化舵** 两个重点量化视频的核心内容、空间全量量化视频清单，以及本仓代码对照 `Qlib` 核查后的问题清单与修复验收状态（含精确文件路径与行号）。

---

## 一、UP 主「量化舵」主页与全部量化内容清单

- **B 站空间**：https://space.bilibili.com/3747572273385055 （UID `3747572273385055`）
- **主页简介**：用数据看市场 用量化验观点 股票 · 期权 · 期货 劳模量化博主一枚～
- **账号体量**（抓取时间：`2026-12-03`）：粉丝 `841`、获赞 `1552`、播放 `6万`；视频共 `11` 个，图文 `0` 个，音频 `0` 个，合集和系列为空。全部 `11` 个视频均围绕量化、因子与交易系统展开：

| 序号 | 发布时间 | 时长 | 播放量 | 视频标题与链接 | 核查范围 |
| :---: | --- | :---: | :---: | --- | --- |
| 1 | 18小时前 | 01:35 | 513 | [一眼看懂的股债抄底模型？两线一碰A股就见底！](https://www.bilibili.com/video/BV1Dm16zaEZ3/) | 仅列表元数据 |
| 2 | 2天前 | 02:52 | 4738 | [盘点GitHub星数最高的十大量化开源项目，你用过哪个？](https://www.bilibili.com/video/BV1og1qzFEr2/) | **已看全片关键帧** |
| 3 | 11月28日 | 11:37 | 405 | [自建交易系统第一步？全代码演示教你量化数据预处理](https://www.bilibili.com/video/BV1Th1Nz4Ei1/) | **已看全片关键帧** |
| 4 | 11月21日 | 05:52 | 634 | [每年跑赢指数16%的深度学习选股模型？我把这篇论文从零复现了一遍](https://www.bilibili.com/video/BV1azy8zPEkY/) | 仅列表元数据 |
| 5 | 11月20日 | 08:32 | 390 | [年化16%进攻兼顾防守的多因子策略？从零教你搭建](https://www.bilibili.com/video/BV1yVsB65E6i/) | 仅列表元数据 |
| 6 | 11月16日 | 04:44 | 531 | [一种均线能划分牛熊市？一个视频带你了解均线历史](https://www.bilibili.com/video/BV13asF6UEub/) | 仅列表元数据 |
| 7 | 11月15日 | 07:20 | 1.5万 | [量化在赚谁的钱？我把191个选股公式全测了一遍](https://www.bilibili.com/video/BV1EssL6BEs7/) | 仅列表元数据 |
| 8 | 11月14日 | 15:31 | 1866 | [年化收益28.5%的因子策略？教你如何从零搭建](https://www.bilibili.com/video/BV1vXWk6gEQJ/) | 仅列表元数据 |
| 9 | 10月28日 | 04:08 | 1.9万 | [逆势大涨就是强势股？它可能只是更“扎眼”｜凸显因子STR](https://www.bilibili.com/video/BV18Sx56xEbp/) | 仅列表元数据 |
| 10 | 10月27日 | 05:29 | 1.6万 | [追涨在A股为什么不灵？一个冒牌的动量](https://www.bilibili.com/video/BV1Xfx36QEWw/) | 仅列表元数据 |
| 11 | 10月24日 | 02:16 | 5160 | [《华尔街日报》办了14年的荒唐比赛是什么？ 猴子VS华尔街专家](https://www.bilibili.com/video/BV1ReHM6qEWf/) | 仅列表元数据 |

> 注：视频内未提供单独语音字幕文本导出，所有视频正文字段均基于页面元数据、逐帧代码/图表/内嵌字幕核实；除序号 2、3 外，其余 9 个视频的简介、评论与播放页内帧尚未点进查看。

---

## 二、视频 1（`BV1og1qzFEr2`）：GitHub 星数最高的十大量化开源项目

- **视频链接**：https://www.bilibili.com/video/BV1og1qzFEr2?t=157.2
- **发布时间与时长**：`2026-12-01 21:42:59`｜`02:52`
- **视频简介**：按 GitHub 总星数，盘点股票与量化方向最火的十个开源项目：从一行代码下载历史行情的 yfinance、私募券商都在用的 VeighNa、微软开源的 AI 量化平台 Qlib，到让多个 AI 智能体分工写研报的 TradingAgents。只盘点工具，不荐股。
- **榜单口径**：按 GitHub 总星数 · 股票与量化相关 · 同方最多 3 个 · 截至 `2026-11-29`。

| 排名 | 项目 | 星数（2026-11-29） | GitHub 仓库 | 视频说明与本仓采纳取舍 |
| :---: | --- | :---: | --- | --- |
| **No.1** | `TradingAgents` | `★ 124,087` | `github.com/TauricResearch/TradingAgents` | 多智能体分工研报（Apache-2.0）。本仓已定位暂不重铺多 Agent 扫全市场，仅保留后续可选 `TextEvidence` 思路。 |
| **No.2** | `OpenBB` | `★ 75,851` | `github.com/OpenBB-org/OpenBB` | 统一数据工作台“接一次，到处用”（Apache-2.0）。本仓 `data/` 三段式架构已吸收重写，不再重引其海外前端。 |
| **No.3** | `daily_stock_analysis` | `★ 75,272` | `github.com/ZhuLinsen/daily_stock_analysis` | 大模型每日自选股研判看板（MIT）。本仓 `ledger/store.py` 原子防重认领已借鉴其设计并升级。 |
| **No.4** | `Qlib` | `★ 50,685` | `github.com/microsoft/qlib` | 微软开源 AI 量化平台（MIT）。**确定作为唯一重点对照吸收对象**（只学轻量工程防线与统计评估，不引重框架和黑盒神经网络）。 |
| **No.5** | `VeighNa`（`vn.py`） | `★ 46,547` | `github.com/vnpy/vnpy` | 国内量化交易与 CTA 回测/实盘框架（MIT）。违背本仓“永不做实盘交易端”硬约束，不吸取。 |
| **No.6** | `Vibe-Trading` | `★ 39,262` | `github.com/HKUDS/Vibe-Trading` | 个人 AI 研究智能体框架，FastAPI+React，`Route->Ground->Test->Deliver`（MIT）。本仓已吸收其限流退避/半开探测/东财护栏，`data/` 已落地。 |
| **No.7** | `FinceptTerminal` | `★ 34,328` | `github.com/Fincept-Corporation/FinceptTerminal` | C++20/Qt6 开源金融分析终端（**AGPL-3.0 / 双许可**）。强传染许可且路线冲突，不吸取。 |
| **No.8** | `NautilusTrader` | `★ 31,902` | `github.com/nautechsystems/nautilus_trader` | Rust 核心+Python 编排高频/算法引擎（**LGPL-3.0**）。本仓已自研零外部 crate Rust 核，不嵌 LGPL 代码或高频事件总线。 |
| **No.9** | `awesome-quant` | `★ 30,974` | `github.com/wilsonfreitas/awesome-quant` | 跨语言量化开源项目导航清单（对应本仓 `docs/references.md`）。 |
| **No.10** | `yfinance` | `★ 26,042` | `github.com/ranaroussi/yfinance` | Yahoo Finance 行情下载工具（Apache-2.0）。本仓 A 股 28 数据集已远超之，仅未来扩海外市场时可作数据源插件。 |

---

## 三、视频 2（`BV1Th1Nz4Ei1?t=197.1`）：量化数据预处理与 Parquet 5 表存储方案

- **视频链接**：https://www.bilibili.com/video/BV1Th1Nz4Ei1?t=197.1
- **发布时间与时长**：`2026-11-28 14:52:47`｜`11:37`（片尾标识「从零搭建量化策略 · 第 04 期」，演示脚本 `ep04_clean.py`）
- **视频简介**：自建交易系统第一步？全代码演示教你量化数据预处理！左边代码右边可视化分析，一步一步来。
- **核心流水线**：9 个演示环节依次为 `开场 | 读取 | 体检 | 复权 | 标 ST | 交易日历 | 幸存者偏差：退市股 | 未来函数：财报时点 | 存档`，收尾总结为 `raw/*.csv -> 八步预处理 -> 第 01 期的 data/`，核心原则是**「能确定的才动，不知道的就留空」**。

### 3.1 关键步骤与 `t=197.1`（03:17）内容记录

1. **读取（01:16）**：原始 CSV 文件往往第 1 行是说明文字、第 2 行才是表头，需专门清洗解析（`RAW / "daily"/*.csv` 与 `RAW / "financial"`）。
2. **体检（`t=197.1` / 03:17 所在环节）**：
   - `check(rows)` 校验 4 条规则：`dup_date`（日期重复）、`bad_price`（开高低收昨收非正）、`bad_ohlc`（最高/最低与开收矛盾）、`bad_unit`（`vwap = amount / volume` 偏离 `[low * 0.98, high * 1.02]`）。
   - `health_report(notes)` 生成 `health_report.csv` 列出异常股票及动作（`auto` 自动清空异常量额、`review` 人工复核、`stop` 停用），由人工逐条拍板，不静默修改原始价格。
   - **03:17 真实数据展示**：共 `271` 只股票进入报告，其中 `147` 只早年老问题标记为 `auto`，剩下 `124` 只近几年北交所共 `641` 行量额对不上标记为 `review`。
   - **双源对账（03:50）**：两个来源的价格和成交量必须完全一致（成交额仅容许几毛钱舍入差），对不上的先不更新、保留旧数据。
3. **复权（05:00）**：
   - `backward_factor(rows)` 按 `(rows["close"].shift(1) / rows["prev_close"]).fillna(1.0).cumprod()` 连乘算后复权因子。
   - 真实数据统计：`55.8%` 的股票复权因子超过 `2` 倍；不复权会出现 `12,196` 次单日跌幅超 `11%` 的假暴跌。
4. **标 ST（06:07）**：`attach(bars, status)` 按 `KEYS = (trade_date, code)` 对 `daily_status` 执行 `how="left", validate="one_to_one"` 左连接，保证行情表「4 行进，4 行出」，状态表找不到的留 `NaN`。
5. **交易日历（06:30–06:47）**：
   - `check_calendar(days, official)` 与交易所官方日历核对（演示数据拼出 `8,888` 天 vs 官方 `8,766` 天，多出的 `42` 天集中在 1991–1993 年周六日，需人工核实）。
   - `wide(bars, col, days)` 使用 `reindex(days)` 对齐宽表，**停牌空格保留 `NaN`、禁止 `ffill()` 前向填充**（真实数据中连续停牌 20 个交易日以上的股票达 `2,300` 多只）。
6. **幸存者偏差：退市股（07:56–08:30）**：
   - `security(rows)` 依据首尾交易日与最后名称是否带 `"退"` 构建 `securities` 表（`code, list_date, last_date, delisted`），并用 `universe(securities, day)` 约束有效可投池。
   - 2019-01-02 买入持有至 2026-11-18（`3,567` 只股票）实测：后来退市的 `232` 只收益中位数 `-91%`；只看活下来的平均收益 `77.3%` vs 全部股票 `67.2%`，幸存者偏差至少虚高 `10` 个百分点（且 2022 年后每年退市约 `40` 只上下）。
7. **未来函数：财报时点（09:40）**：
   - `point_in_time(reports)` 先按 `["publish_date", "report_date"]` 排序，用 `report_date == period.cummax()` 过滤同公告日及跨日滞后旧报告期，再由 `as_of(bars, reports)` 使用 `pd.merge_asof` 按交易日对齐。

### 3.2 第 9 步「存档」数据存储架构（10:05–11:06）

1. **快照版本化目录**：按数据最大交易日命名输出目录 `data/YYYYMMDD/`（视频示例 `data/20261118/`），`save(tables, version)` 写入独立新目录，不原地覆盖历史版本。
2. **5 张标准化 Parquet 表拆分**：
   - `daily_bar.parquet`（`369 MB`）：`KEYS + BAR`，存未复权原始量价；
   - `adj_factor.parquet`（`26 MB`）：`KEYS + ["backward_factor"]`，与行情拆表存放后复权因子；
   - `daily_status.parquet`（`25 MB`）：日度状态表（含 `is_st`）；
   - `securities.parquet`（`71 KB`）：证券起止与退市标记主表；
   - `fundamentals.parquet`（`3 MB`）：PIT 对齐后的财务基本面表。
3. **列存 Parquet vs 行存 CSV 实测对比（10:40）**：
   - 同一张 `daily_bar` 行情表（`1,800` 多万行 × `8` 列）：
     - 文件体积：**CSV `1.1 GB` vs Parquet `369 MB`**（约省 2/3）；
     - 按列读取（仅读 `3` 列）：**CSV `13.8 秒` vs Parquet `1.8 秒`**。

---

## 四、本仓对照 Qlib 实查问题清单与落地状态

对照 Qlib 核心四块（单因子 RankIC/分层、Top-K 缓冲调仓、PIT 财务/退市、基准超额统计）逐行核查本仓源码后，确认的核心缺陷与轻量化升级已按清单逐项落实并验证，剩余低优先级项保留待排期：

### 1. 【已修复并验证】OOS 因子回测用“最新快照名称”过滤历史 ST / 退市股（存在未来函数与幸存者偏差）

- **原问题**：[research/evaluator.py](../research/evaluator.py) `build_factor_top_k_signals` 在 `exclude_st=True` 时使用 `stock_metadata` 最新名称快照过滤全历史区间，将未来才变为 ST/退市的标的提前剔除；[backtest/data_feed.py](../backtest/data_feed.py) `_attach_price_limits` 在存在 PIT `stock_st` 时对未命中日期回退静态 `st_symbols` 快照，且 [backtest/backfill.py](../backtest/backfill.py) `backfill_stock_st` 首次全量默认起点为 `2014-01-01`。
- **已落地修复**：
  - 在 [research/evaluator.py](../research/evaluator.py#L857-L960) 新增 `filter_pit_st_rows` 并改造 `build_factor_top_k_signals`、`run_oos_factor_backtest` 及 [research/arena.py](../research/arena.py#L623) 统一按交易日消费 `aux/stock_st`（经 `join_pit_stock_st` 剔除当期 `is_st` / `is_delisting_period` / `is_risk_warning`）；缺失 PIT 表时跳过 ST 剔除并写入显式中文告警 `PIT_ST_SKIPPED_WARNING`，绝不拿最新股票名称快照倒滤历史年份。
  - 在 [backtest/data_feed.py](../backtest/data_feed.py#L796-L924) 修正 `_attach_price_limits`：当 PIT `stock_st` 表存在时未命中日期固定解析为非 ST（绝不回退静态 `st_symbols`），仅在无 PIT `stock_st` 表时允许降级静态快照并输出中文覆盖告警；在 [backtest/backfill.py](../backtest/backfill.py#L1364-L1398) 将 `backfill_stock_st` 首次全量默认起点调整为 `1990-01-01`。
  - 已通过 [tests/test_research_qlib_upgrades.py](../tests/test_research_qlib_upgrades.py)、[tests/test_backtest_pit_invariance.py](../tests/test_backtest_pit_invariance.py) 与本地真实历史库只读冒烟验证（`730` 条信号、0 告警、0 ST 泄漏）。

### 2. 【已修复并验证】`forward_horizon > 1` 时重叠 `daily_ics` 的 `t_stat` 自相关校正与前向收益口径

- **原问题**：[research/evaluator.py](../research/evaluator.py) `compute_split_metrics` 在 `forward_horizon > 1` 时沿用 i.i.d. 标准误计算 `t_stat`，重叠窗口正自相关会系统性低估标准误、虚高 `t_stat`；`compute_split_forward_returns` 仅支持从 `T` 日收盘价起算，且未统计因停牌/退市丢弃的前向标签覆盖率。
- **已落地修复**：
  - 在 [research/evaluator.py](../research/evaluator.py#L219-L263) 新增 `newey_west_mean_se`（Bartlett 核），在 [compute_split_metrics](../research/evaluator.py#L464) 对 `forward_horizon > 1` 自动采用 `lag = forward_horizon - 1` 的 Newey-West HAC 标准误计算 `rank_ic_t_stat` 与双侧 p 值并透传至 [apply_oos_gates](../research/evaluator.py#L1119) 多重检验闸门，同时在 `SplitMetrics` 保留 `rank_ic_t_stat_iid` 与 `newey_west_lag` 供对照审计。
  - 在 [compute_split_forward_returns](../research/evaluator.py#L264) 支持 `entry_mode` 三口径（默认可交易 `"next_open"`，兼容 `"next_close"` 与 `"close"`），并统计 `missing_fwd_return_rows`、`dropped_fwd_return_rows` 与 `forward_return_coverage_ratio`。
  - 已通过单测与真实历史库验证（`ret_20d`、`H=5`、`next_open`：Test 窗口 `t_iid=-2.196` 经 `lag=4` HAC 校正为 `t_nw=-1.295`）。

### 3. 【已修复并验证】基准逐日超额收益序列的信息比率（`IR`）、超额最大回撤与首日基数修正

- **原问题**：[backtest/metrics.py](../backtest/metrics.py) `compute_benchmark_comparisons` 仅计算期末标量收益差，缺失逐日超额收益的跟踪误差、信息比率、超额最大回撤与相对日胜率；当缺昨收且无更早行情时回退 `base_close = first_close` 会把首日零收益混入日收益率序列；未显式提示价格指数与含分红策略账本的口径差异。
- **已落地修复**：
  - 在 [backtest/metrics.py](../backtest/metrics.py#L473-L616) 扩展 `BenchmarkComparison` 与 `compute_benchmark_comparisons`（接线至 [backtest/engine.py](../backtest/engine.py) 全部 3 处回测入口及 [entry/cli.py](../entry/cli.py) 摘要展示），按逐日对齐超额序列输出 `aligned_days`、`tracking_error_pct`、`information_ratio`、`excess_max_drawdown_pct`（含起止日与净值下限保护）、`excess_win_rate_pct`、`is_price_index` 及 `return_basis_note`；向后兼容旧版 `from_dict` 与未传 `nav_series` 调用方。
  - 修复 `base_close = first_close` 锚点偏差：首日无基准收益时不计入波动率/夏普/超额对齐分母（`effective_return_days = n_days - 1`）。
  - 已通过 [tests/test_backtest_metrics_excess.py](../tests/test_backtest_metrics_excess.py) 与真实历史库三大宽基（`000300.SH` / `000852.SH` / `000688.SH`）冒烟验证。

### 4. 【其余观察项与轻量化增量状态】

- **【已修复并验证】涨跌停估算取整不一致**：[backtest/data_feed.py](../backtest/data_feed.py#L887-L900) `_attach_price_limits` 已改为 `Int64` 整数缩放 `ROUND_HALF_UP` 算术，与同文件 [estimate_price_limits](../backtest/data_feed.py#L131)（`Decimal + ROUND_HALF_UP`）在全部 2 位小数价格与 `5%/10%/20%/30%` 涨跌停比例下实测零 1 分误差。
- **【已实现并验证】Qlib 轻量化增量参考**：
  - 端到端物理截断与篡改未来 PIT 不变性单测：[tests/test_backtest_pit_invariance.py](../tests/test_backtest_pit_invariance.py)（覆盖面板加载、`PITMemoryFetcher`、因子计算、`run_strategy_backtest` 与 `run_buffered_panel_backtest`）；
  - 单因子多持有期 IC 衰减剖面：[research/diagnostics.py](../research/diagnostics.py#L98) `compute_ic_decay`；
  - 可解释等权多因子合成评估：[research/diagnostics.py](../research/diagnostics.py#L443) `evaluate_composite_factors`（仅支持 `rank_equal` / `zscore_equal`，方向严格仅由 Train 窗口确定，集成截面去极值、申万行业/市值中性化与顺序正交化）；
  - 固定风控随机选股基线对照：[research/diagnostics.py](../research/diagnostics.py#L867) `run_random_selection_baseline`（输出经验分布分位、分位排名与单侧经验 p 值）。
- **【已实现并验证】注册制新股前 5 日与北交所首日无涨跌幅限制**：[backtest/data_feed.py](../backtest/data_feed.py) 已按板块与全面注册制生效日（科创板 `2019-07-22`、创业板 `2020-08-24`、沪深主板 `2023-04-10` 上市前 5 个交易日；北交所 `2021-11-15` 上市首日）自动放开无涨跌幅限制（`limit_up=1e6` / `limit_down=0.01`），并对早于窗口或日历起点的成熟股票加护栏防误判，已通过 [tests/test_backtest_ipo_limits.py](../tests/test_backtest_ipo_limits.py) 与真实历史库 `2025-06-03..2026-11-27` 验证（检出 `74` 只新股共 `308` 条无涨跌幅交易日，单股最多 `5` 日，成熟样本股 0 误标）。
- **【已实现并验证】跌停/停牌卖单锁定资金拒单原因拆分**：[backtest/rust_core/src/lib.rs](../backtest/rust_core/src/lib.rs)、[backtest/rust_bridge.py](../backtest/rust_bridge.py)、[backtest/polars_kernel.py](../backtest/polars_kernel.py) 与 [backtest/engine.py](../backtest/engine.py) 已统一拆分 `INSUFFICIENT_CASH_LOCKED_BY_SELL` 与普通 `INSUFFICIENT_CASH`，覆盖 Rust/Python/引擎三路径并通过 [tests/test_backtest_reject_cash_locked.py](../tests/test_backtest_reject_cash_locked.py) 一致性验证。
- **【已实现并验证】中证全收益宽基基准对比**：[backtest/backfill.py](../backtest/backfill.py) 与 [backtest/metrics.py](../backtest/metrics.py) 已接入 `H00300.CSI`（沪深300全收益）、`H00852.CSI`（中证1000全收益）与 `H00905.CSI`（中证500全收益）回填，默认对比扩至 5 基准（`000300.SH`/`000852.SH`/`000688.SH`/`H00300.CSI`/`H00852.CSI`）并显式区分价格/全收益口径，已通过 [tests/test_backtest_tr_benchmarks.py](../tests/test_backtest_tr_benchmarks.py) 与真实历史库 5 基准冒烟验证。
- **【架构备注（暂不重构）】缓冲调仓核双份维护与待清仓现金重分配**：[backtest/polars_kernel.py](../backtest/polars_kernel.py) 与 [backtest/rust_core/src/lib.rs](../backtest/rust_core/src/lib.rs) 仍保留镜像逻辑以兼顾无 Rust 环境回退；传入 Python 回调（`extra_exit_predicate` / `sym_industry_lookup`）时回退 Python 核；待清仓跌停阻塞时暂不重分配剩余目标槽位现金。
