# 系统架构与契约设计

架构遵循 **Arch Linux 风格极简解耦原则**：扁平分层、职责单一、单向依赖、互不嵌套、删除一切非必要依赖。

## 1. 顶层物理分离

系统由完全分离的两个目录组成（后续公开分享站作为第三个独立仓库，第一版不建）：

```text
公开源码仓库（本仓库）                        私人运行目录（由 QUANT_PRIVATE_DIR 指向，缺省 ~/Documents/QuantPrivate）
├── core/        最小公共数据结构与通用工具    ├── index.html       全站根导览入口（历史回测中心 | 模拟盘中心）
├── data/        多源数据适配器与能力目录      ├── config.toml      渠道优先级、分类映射、路径与运行设置
├── factors/     公共因子库与因子计算引擎      ├── .env             API 密钥（仅本机，绝不入仓）
├── strategies/  公开策略库与两段式运行器      ├── factors/         私人因子 .py 文件
├── ledger/      不可变档案、原名单与模拟盘    ├── strategies/      私人策略 .py 文件
├── report/      对话摘要与离线 HTML 渲染器    ├── data/            本地缓存、history/、backtests/(index.html & reports/)、research/
├── entry/       CLI、零依赖 MCP、定时防重     ├── runs/            不可变运行档案（初选/复核/复盘）
├── tests/       单元测试与端到端回归          ├── accounts/        各策略独立前向模拟账本
└── docs/        需求、架构、参考与进度        └── reports/         dashboard.html、accounts/ 单策略累计报告与单日研报
```

已落地的 Stage 2 平级扩展（保持单向依赖，不破坏既有模块边界）：
- `backtest/`：严格 PIT 历史回测引擎（离线面板与辅助数据增量回填、全局后复权、跨除权日分红送转整数分结算、精确策略复用模式与 Polars + Rust C-ABI `cdylib` 加速核，与 `ledger/account.py` 0 分对账；`backtest/metrics.py` 完整输出索提诺、卡玛/超额卡玛、绝对/超额最长水下修复交易日数、日超额盈亏比与月度超额胜率等纯标准库无偏风控小指标；结果落 `<private>/data/backtests/` 并支持导出脱敏离线复盘 HTML 报告至 `<private>/data/backtests/reports/`，不触碰 `runs/`/`accounts/`）
- `news/`：独立新闻/公告与舆情情绪模块（纯标准库接入巨潮 CNINFO 公告、扶摇快讯/个股新闻/专题、Tushare `major_news`；防 101 页回卷与日期级 PIT 过滤、二级去重、反义反转词规则情绪护栏、SQLite 归档 `<private>/data/news/` 及 `TextEvidence` 输出）
- `entry/channels/`：极薄多渠道推送与对话桥（零依赖 `channels_doctor`、跨平台 SQLite 推送幂等防重 `<private>/data/channels/`、强制 `find_leaks` 零泄漏闸门、Telegram UTF-16 分片与长轮询白名单对话桥、企业微信群机器人/应用、Apprise 函数内惰性推送）
- `research/`：隔离式自动因子挖掘、单因子七步研究、原生多因子合成研究与同场赛马模块（严格时序 `Train/Valid/Test(OOS)` + `embargo_days` 隔离切分、缺数不填零与 Student-t/Bonferroni/Holm 多重检验闸门；`research/factor_lab.py` 透传全部回测归因/风控小指标并输出增强分年拆解与全周期逐月超额明细；`research/multifactor_lab.py` 支持 `Rank [0,100]` / `Z-Score` 合成、`cap_quantile` 头部截断、`filter_drop` 前端硬踢与 `penalty` 单边扣分、三级消融×调仓频率网格与严格仅样本内盲选冻结主方案、全消融对照方案逐年收益与极端压力区间明细、无行业上限水分对照、持仓只数邻域、同初池随机选股基线与可选 `initial_cash_yuan` 初始资金口径透传（缺省读取 `settings.account_defaults().initial_cash_cents`，未配置回退 `DEFAULT_ACCOUNT_INITIAL_CASH_CENTS`，导出脱敏报告强制剥离绝对金额字段）；复用 `backtest/` OOS 扣费回测、全量实验与多因子研究落 `<private>/data/research/` 及 `experiments.sqlite`（含 `oos_1x_sharpe`/`calmar`/`mdd_pct`/`excess_mdd_pct`/`excess_calmar`/`underwater_days` 无损兼容迁移列与旧档只读 JSON 回填），代码级硬禁止写入 `factors/`/`strategies/`/`runs/`/`accounts/`，并支持异步子进程 `fsjob_`/`mfjob_` 与前向/回测双口径脱敏同场赛马）

## 2. 模块职责与单向依赖约束

| 模块 | 唯一职责与写入所有权 | 允许依赖 | 严禁越界 |
| --- | --- | --- | --- |
| `core` | 私人工作区配置只读解析（`core/config.py`），以及证券标识、带时区时间、字段证据、缺口对象、计划单/决策单/账本记录等最小数据模型 | 仅标准库 | 不包含网络请求、策略逻辑或存储读写 |
| `data` | 多渠道行情/日历/指标/公告拉取、字段与单位标准化、渠道健康度与能力矩阵、数据缓存与脱敏请求日志写入 | `core` | 不知道因子、策略或账本；不筛选股票池 |
| `factors` | 发现并加载公开+私人因子、依赖拓扑排序与最小预热计算、截面/窗口计算与缺失原因返回 | `core`, `data`（仅读接口） | 不决定仓位或买卖；不写账本 |
| `strategies` | 发现并加载公开+私人策略代码、执行 `post_close` / `pre_trade` / `check_exit`、可选显式调用 AI 证据提取 | `core`, `data`, `factors` | 不记账、不渲染网页、不持有用户通知逻辑 |
| `ledger` | `runs/` 不可变运行归档、`accounts/` 前向模拟账户推进与持久化、原名单 T+N 观察记录、定时防重声明（claim） | `core`, `data`（仅查结算价/状态） | 不重新执行策略选股；不覆盖既有运行与账本 |
| `report` | 只读 `runs/`、`accounts/` 与隔离回测/研究档案（经 `register_*_provider` 回调注入），生成全站根导览、历史回测中心与策略回测报告、三层模拟盘中心（总览/单策略累计报告/单日研报）、单因子/多因子复盘报告与独立公开静态站 | `core`, `ledger`（只读接口） | 不导入 `research`/`backtest`/`data`/`factors`/`strategies`/`entry`/`polars`/`sqlite3`；不重新拉行情或另算收益；不泄露本机路径或密钥 |
| `entry` | 极薄命令与对话框协议转换（CLI、零依赖 STDIO MCP、系统定时任务生成） | 上述公开服务入口 | 零核心业务规则；不嵌套外部宿主代码 |

**严格解耦红线**：
- 跨模块只能调用对方公开模块入口和 `core` 数据契约，禁止跨模块读写内部 SQLite 表或临时缓存文件。
- 业务运行时状态一律落在私人运行目录，源码目录保持只读可打包。
- **数据层/回测核 vs 因子层职责边界**：数据层（`data/fields.py`、`data/tushare.py`）与回测核（`backtest/data_feed.py`、`backtest/polars_kernel.py`）**禁止再硬编码新的因子级截尾公式或策略口径**，只负责提供无偏、不截尾的原始本期与 `prev_*` 跨期基础字段；既有 `pead_profit_accel` / `pead_rev_accel` 仅作为历史向后兼容衍生字段保留，新公开或私人 PEAD/景气进攻因子一律放到 `factors/public/` 或 `<private>/factors/` 中，基于原始 `deducted_profit_ttm / prev_deducted_profit_ttm / revenue_yoy / prev_revenue_yoy / roe_ttm / prev_roe_ttm / earnings_cash_content_ttm / prev_earnings_cash_content_ttm` 自主编写。

### 2.1 数据层契约（`core` 与 `data`）

- **标准返回对象 `DataResult`**：包含 `dataset`、`source`、`endpoint`、`requested_at`、`received_at`、`as_of`、`units`、`records`、`gaps`、`attempts`、`notes`、`stale`，以及由 `records`/`gaps`/`stale` 推导的三态 `status`（`ok` / `partial` / `error`），支持 `to_dict()` / `from_dict()` JSON 往返。
- **缺口代码 `GAP_CODES`**：`MISSING_CREDENTIAL`、`ACCESS_DENIED`、`RATE_LIMITED`、`TIMEOUT`、`SOURCE_UNAVAILABLE`、`SOURCE_RESPONSE`、`INVALID_REQUEST`、`FIELD_NOT_PROVIDED`、`NO_DATA`、`CAPABILITY_UNAVAILABLE`、`STALE_FALLBACK`、`CALENDAR_COVERAGE`、`POSSIBLY_TRUNCATED`、`HISTORY_COVERAGE`。
- **二十八个标准数据集与默认渠道顺序**（可通过 `config.toml` `[data.sources]` 覆盖）：
  - **基础行情与元数据**：
    - `trade_calendar`：`fuyao` → `tushare` → `tencent` → `baostock`
    - `market_snapshot`：`fuyao` → `sina`（全失败时回退私人目录 `last_good/market_snapshot.json` 并标记 `stale=True` 与 `STALE_FALLBACK`）
    - `realtime_quote`：`fuyao` → `tencent`
    - `daily_bars`（`by_date` / `by_symbol` / `by_symbols`）：`local_history` → `fuyao` → `tushare` → `tencent` → `baostock`（按 `PROVIDES` 自动筛选查询方式：`local_history`、`fuyao` 与 `baostock` 支持 `by_symbols`，仅 `local_history` 与 `tushare` 支持 `by_date`；价格一律不复权；`local_history` 与 `fuyao` 的 `adj_factor` 由除权事件流按比例连乘推算，口径为区间内相对后复权因子，只有比值有意义；`baostock` 为可选 TCP 免费兜底源，仅支持沪深不复权日线与交易日历且不提供 `adj_factor`，未安装可选依赖时直接返回 `CAPABILITY_UNAVAILABLE` 无健康惩罚）
    - `daily_metrics`（`by_date`）：`tushare`（按交易日缓存于 `<private>/data/cache/daily_metrics/`）
    - `stock_list`：`fuyao` → `tushare` → `sina`（主源缺 `industry`/`list_date` 时自动由后续可用源补齐）
    - `sw_industry`（`by_date` / `by_symbol`）：`tushare`（申万一级行业 `SW2021` 31 类 `index_classify` + `index_member_all`，按交易日缓存于 `<private>/data/cache/sw_industry/`）
  - **概念板块与成分映射**：
    - `concept_list`（`all` / `dc_by_date`）：`fuyao` → `tushare`（默认同花顺 `taxonomy="ths"`、`board_type="concept"`，支持 `concept`/`industry`/`region`/`feature`；指定 `taxonomy="dc"` 与 `trade_date` 时走 Tushare `dc_index`）
    - `concept_members`（`by_concept` / `by_symbols` / `dc_by_concept` / `dc_by_symbols`）：`fuyao` → `tushare`（同花顺单板块成分与个股反查，扶摇个股反查按每批 100 只分段；`.DC` 代码或 `taxonomy="dc"` 须指定 `trade_date` 走 Tushare `dc_member`）
  - **板块与市场指数行情**：
    - `board_index_snapshot`（`by_symbols`）：`fuyao` → `tencent`（扶摇 `/api/a-share-index/prices/snapshot` 按每批 200 个代码分段；腾讯 `qt.gtimg.cn` 支持 `.SH`/`.SZ` 交易所宽基指数实时点位备用兜底，遇 `.TI`/`.DC`/`.CSI` 等板块或非交易所代码显式报 `CAPABILITY_UNAVAILABLE`）
    - `board_index_bars`（`by_symbol` / `by_symbols` / `by_date` / `dc_by_symbol` / `dc_by_symbols` / `dc_by_date`）：`fuyao` → `tushare` → `local_history`（扶摇支持近 5 年滚动窗口单只及 10 只批量日线且盘中 `< 15:00` 自动排除未收盘当日 K 线，超 5 年触发 `HISTORY_COVERAGE` 无健康惩罚回退 Tushare；Tushare 对 `.SH`/`.SZ`/`.CSI` 宽基指数分流 `index_daily`（成交量 ×100、成交额 ×1000），对 `.TI`/`.DC` 与单日截面走 `ths_daily`/`dc_daily`；在线源异常时无缝回退本地 `history/aux/board_index_bars/year=*.parquet` 或 `cloud_archive/aux/board_index_bars/`）
  - **涨跌停、炸板与涨停统计**：
    - `limit_pool`（`by_date`，`pool_type="all"|"limit_up"|"limit_down"|"limit_break"`）：`fuyao` → `tushare`（扶摇特色池按 `date_ms` 与 `size=200` 自动分页，覆盖盘中与盘后；Tushare `limit_list_d` 自动分页、不含 ST 股并提供市值/行业，请求 `required_fields` 含 `float_mv`/`total_mv` 时自动路由至 Tushare）
    - `limit_stats`（`by_date`）：`fuyao`（`/api/a-share/special-data/limit-up-statistics`，封板率与各板位晋级率由小数统一 `×100` 标准化为 `%`）
    - `price_limits`（`by_date` / `by_symbol`）：`tushare`（`stk_limit` 分页拉取并过滤 B 股等非 A 股代码）
  - **集合竞价与盘后东财资金流**：
    - `auction_snapshot`（`by_symbols`，`stage="final"|"live"`）：`fuyao` → `tushare` → `tencent`（扶摇支持 `not_ready`/空价格短间隔轮询重试，默认间隔 3 秒、上限 15 秒，手数 `×100` 标准化为 `shares`；主源缺有效价或部分沪市/科创板标的缺成交额/占昨量时自动由 Tushare `stk_auction` 与腾讯 `qt.gtimg.cn` 09:25 窗口字段级补缺，并结合 T-1 日线成交量补算占昨量比例；每次拉取实时追加落盘 `<private>/data/auction_snapshots/YYYY-MM-DD.jsonl`）
    - `stock_moneyflow`（`by_date` / `by_symbol`）：`tushare`（`moneyflow_dc` 按 `limit/offset` 分页拉全市场并过滤非 A 股代码，金额原值万元统一 `×10000` 标准化为 `CNY`）
    - `board_moneyflow`（`by_date` / `by_symbol`）：`tushare`（`moneyflow_ind_dc` 分页拉取，金额原值即为 `CNY`）
  - **严格 PIT 财报 TTM 质量与估值底表**：
    - `financial_ttm`（`by_date` / `by_symbol`）：`tushare`（基于 `fina_indicator_vip`、`income_vip`、`cashflow_vip`、`balancesheet_vip` 合并报表，严格按 `max(ann_date, f_ann_date) < trade_date` 过滤确保公开后次交易日起可用，合并同报告期 `update_flag` 0/1 并按年报直取、季报 `本期 + 上年年报 - 上年同期` 拼装 TTM，任一组件缺失返回 `None` 绝不填零；同步按严格 PIT 因果不变量（`cur_unlock` 与 `ref_unlock` 均有效、`report_period > prev_report_period` 且 `ref_unlock <= cur_unlock`）输出无偏不截尾的上一有效报告期原始字段 `prev_report_period`、`prev_deducted_profit_ttm`（`CNY`）、`prev_revenue_yoy`（`%`）、`prev_roe_ttm`（`%`）与 `prev_earnings_cash_content_ttm`（`ratio`），并与离线 `financial_events` / `join_pit_financial_events` 口径零偏差对齐；既有 `pead_profit_accel` 与 `pead_rev_accel` 仅作历史向后兼容衍生字段保留，新 PEAD/景气因子一律在因子层编写；`router.py` 对全市场 `by_date` 结果按交易日落本地 JSON 缓存于 `<private>/data/cache/financial_ttm/`）
  - **严格 PIT 股东筹码与风险底表（Tushare 单源，按交易日缓存于 `<private>/data/cache/<dataset>/`）**：
    - `shareholder_count`（`by_date` / `by_symbol`）：`tushare`（`stk_holdernumber`，日期分片自动二分避免大 offset 漏行；严格 `ann_date < trade_date`，`holder_num` 为 `count` 且空值绝不填零，计算上期户数与环比变动 `holder_num_change_pct`）
    - `top10_holders`（`by_date` / `by_symbol`，默认 `scope="float"` 走 `top10_floatholders`，支持 `scope="all"` 走 `top10_holders`）：`tushare`（严格 `ann_date < trade_date`，按 `(symbol, end_date)` 选最新公告版，聚合前十大流通/总股本持股占比与较上期变动，持股量单位 `shares` ×1）
    - `holder_trade`（`by_date` / `by_symbol`，默认回看 `window_days=90`）：`tushare`（`stk_holdertrade`，严格仅按 `ann_date < trade_date` 过滤，严禁用 `begin_date`/`close_date`，输出近窗净增减持股数与占流通股比 `%`）
    - `equity_pledge`（`by_date` / `by_symbol`）：`tushare`（仅用 `pledge_stat`，规避 `pledge_detail` 原地回写未来解押状态陷阱；因中登周报无 `ann_date`，强制 `end_date + 4 自然日 < trade_date` 次周二起生效并记 `effective_date`，股数万股统一 ×10,000 转 `shares`；`by_symbol` 先锚定最新有效周报日避免返陈旧历史）
    - `share_float`（`by_date` / `by_symbol`，默认前瞻 `window_days=90`）：`tushare`（`share_float`，日期分片自动二分并按 `(symbol, float_date, share_type)` 取最新已公告 `ann_date` 去重防重发公告 2× 重复计数；严格 `ann_date < trade_date` 且 `float_share` 原值即为 `shares` ×1）
  - **龙虎榜、两融、沪深港通资金流与大宗交易（多源冗余，无 Key 可走东方财富数据中心公开接口）**：
    - `dragon_tiger`（`by_date` / `by_symbol`，支持 `include_seats`）：`tushare` → `eastmoney`（Tushare `top_list`+`top_inst` 原值元与东财 `datacenter-web.eastmoney.com` `RPT_DAILYBILLBOARD_DETAILS`+买卖前五席位表；保留双边上榜席位 1..N 排名并在计算 `seat_count`/`inst_*` 时按 `(seat_name, buy_amount, sell_amount, net_amount)` 去重防双算，`is_institution` 严格匹配 `机构专用`）
    - `margin_trading`（`by_date` / `by_symbol`）：`tushare` → `eastmoney`（Tushare `margin_detail` 与东财 `RPTA_WEB_RZRQ_GGMX`，过滤 ETF 等非 A 股代码，金额 `CNY`、融券股数 `shares`；请求 `required_fields` 含 `financing_mv_ratio_pct` 时自动路由东财）
    - `northbound_flow`（`range` / `by_date`）：`tushare` → `eastmoney`（Tushare `moneyflow_hsgt` 与东财 `RPT_MUTUAL_DEAL_HISTORY` `001`/`003`，百万元 ×1,000,000 转 `CNY`；严格执行 `2024-08-19` 披露改革分界，`>= 2024-08-19` 所有 `*_net_buy`/`*_buy_amount`/`*_sell_amount` 强制为 `None` 且东财成交额严格取 `DEAL_AMT`；单边渠道缺失时总计字段保持 `None` 绝不填零；请求 `*_buy_amount`/`*_sell_amount` 自动路由东财）
    - `southbound_flow`（`range` / `by_date`）：`eastmoney`（东财 `RPT_MUTUAL_DEAL_HISTORY` `002`/`004`，原生百万港元 ×1,000,000 转 `HKD` 并通过 `unit_overrides` 标注不做汇率折算；**刻意排除 Tushare** 因 `moneyflow_hsgt` 南向字段为累计净买入存量而非当日净流量）
    - `block_trades`（`by_date` / `by_symbol`）：`tushare` → `eastmoney`（Tushare `block_trade` `vol` 万股×10,000、`amount` 万元×10,000 与东财 `RPT_DATA_BLOCKTRADE` 过滤债券/基金；请求 `name`/`close`/`premium_pct` 自动路由东财）
- **单位、健康度统计与缺失口径**：个股价格字段统一 `CNY/share`，指数/板块点位通过数据集级 `unit_overrides` 标注为 `points`（价格/点位 `<= 0` 或空值转 `None`，严禁填零）；成交量、股本与竞价未匹配量统一 `shares`；成交额、封单额、市值与资金流净额统一 `CNY`（`southbound_flow` 金额字段覆写为 `HKD`）；涨跌幅、换手率、封板率、连板晋级率、资金净占比与折溢价率统一 `%`；估值、量比与复权因子为 `ratio`；计数为 `count`。`data/health.py` 仅持久化记录各渠道连续失败次数、最近成功/失败时间与错误摘要供 `quant_data_doctor` 排查，不做本地冷却熔断或半开探测拦截，并兼容忽略 `source_health.json` 中残留的旧 `cooldown_until` 字段；能力边界类异常（`CAPABILITY_UNAVAILABLE`、`HISTORY_COVERAGE`、`FIELD_NOT_PROVIDED`）触发回退且不计入失败次数；空结果首要错误码优先暴露 `NO_DATA` / `HISTORY_COVERAGE` 而非 `FIELD_NOT_PROVIDED`。
- **无 Key 能力边界**：无付费凭据时可运行全市场快照（`sina`）、个股实时报价（`tencent`）、单股历史日线（`tencent` 及可选 `baostock` 沪深日线）、交易日历（`tencent` 及可选 `baostock`）、基础代码表（`sina`）以及通过东方财富数据中心公开接口（`datacenter-web.eastmoney.com`，区别于直连易断连的 `push2.eastmoney.com`）运行 `dragon_tiger`、`margin_trading`、`northbound_flow`、`southbound_flow` 与 `block_trades`；全市场单日截面日线（`daily_bars` `by_date`）、全市场估值换手指标（`daily_metrics`）、申万行业及板块/涨跌停/资金流/财报/股东数据集依赖 `FUYAO_API_KEY` / `TUSHARE_TOKEN` 或已建成的 `local_history`，无 Key 且未建本地库时返回 `status=error` 并显式标出 `MISSING_CREDENTIAL` / `NO_DATA` / `CAPABILITY_UNAVAILABLE`；腾讯与 BaoStock 均不支持北交所日线历史。

## 3. 技术选型与性能演进边界

### 第一版（当日选股与前向模拟）
- **语言与依赖**：核心模块（`core`、`data` 网络适配器、因子/策略/账本/报告/入口）基于纯 **Python 3.11+ 标准库**（`urllib.request`、`sqlite3`、`tomllib`、`json`、`dataclasses`、`unittest`），不强依赖 Node.js、Docker、PostgreSQL 或重型 Web 框架；仅允许 `data/history.py` 在函数内部按需导入 `polars` 读写本地 Parquet 历史库，以及 `data/baostock.py` 在函数内部惰性导入可选依赖 `baostock`（`pyproject.toml` `[project.optional-dependencies] baostock = ["baostock>=0.8.8"]`），保证核心与标准库模块在无第三方包环境下仍可正常导入。环境依赖通过 `pyproject.toml` 与 `uv sync` 管理，运行与测试统一使用 `uv run`。
- **可选轻量第三方包**：后续如确需简化插件发现或推送，优先评估 `pluggy`（MIT）、`Apprise`（BSD-2-Clause）。
- **性能判断**：第一版单次运行面对约 5,500 只股票的当日截面与少量持仓，本地 Parquet 查询与纯 Python 计算均在几十毫秒级，无需第一版引入 Rust 编译链。

### 第二阶段（大规模历史回测与因子挖掘）
- 当进入多年全市场历史回测（千万级股票日循环）或大规模顺序正交化时，在 `backtest/` 与 `factors/` 计算后端接入 **Polars + Rust**。
- 为保证无缝演进，第一版即保持两点契约纪律：
  1. 因子计算与策略决策以纯数据表/结构输入输出，不把持久化状态揉进计算函数；
  2. `ledger` 中的撮合与账户状态推进写成纯确定性状态转换函数（金额统一采用整数分或显式精度规则），未来可直接替换为同契约的 Rust 实现。

## 4. 因子库与策略库契约

### 4.1 独立因子文件
每个因子独立存放（公开在 `factors/public/`，私人在 `<private>/factors/`），声明元信息与纯计算函数：
- `META`：`id`、`name`、`version`、`visibility`、`required_datasets`、`required_fields`、`warmup_days`（最小预热交易日数）、`depends_on`（前置因子列表）、`unit`、`description`。
- **`FactorValue` 契约**（`core/models.py`）：`value`（有限浮点数或 `None`）、`unit`、`as_of`、`missing_reason`、`source`、`details`；当 `value is None` 时强制要求非空 `missing_reason`，从类型层面禁止无原因缺数或静默填零，支持 `to_dict()` / `from_dict()`。
- **注册与依赖预热**（`factors/registry.py`）：扫描公开目录与私人目录并校验 `visibility` 与所在目录一致；同 `id` 注册时要求版本号严格递增（允许高版本私人因子覆盖公开因子）；通过 DFS 拓扑排序计算执行顺序、拦截未知依赖与循环依赖，并沿依赖链自动累加最小预热窗口与所需数据字段清单。
- **只读防未来函数执行**（`factors/engine.py`）：`FactorContext` 仅暴露 `as_of_date` 及不晚于 `as_of_date` 的日线、日线指标、快照、个股主力资金流（`stock_moneyflow`）、涨跌停价（`price_limits`）、涨跌停池（`limit_pool`）、严格 PIT 财报 TTM（`financial_ttm`，校验 `ann_date < as_of_date`）、5 个严格 PIT 股东数据集（`shareholder_count`、`top10_holders`、`holder_trade`、`equity_pledge`、`share_float`，分别校验 `ann_date < as_of_date` 与 `effective_date <= as_of_date`）副本与已声明的前置因子结果（访问未声明依赖抛出 `FactorExecutionError`）；引擎对漏返回的标的显式补全缺数说明。
- **公开基础因子**（`factors/public/`，共 22 个）：
  - **量价与趋势（9 个）**：`ret_20d`、`ret_5d`、`amount_mean_20d`、`ma20_bias`、`ma10_bias`、`ma60_bias`（60日复权均线乖离率，`%`）、`volatility_20d`（20日复权日收益标准差，`%`）、`pullback_high_10d`（距近10日复权高点回撤，`%`）、`volume_ratio_5d`（5日量比，`ratio`）；
  - **资金流与估值规模（3 个）**：`moneyflow_net_inflow_rate`（东财主力资金净流入占比，`%`）、`book_to_market`（账面市值比 `1/PB`，`ratio`）、`log_market_cap`（总市值自然对数，`ratio`）；
  - **严格 PIT 财报价值与质量（5 个）**：`deducted_ep_ttm`（扣非盈利收益率，`%`）、`roe_ttm`（净资产收益率 TTM，`%`）、`earnings_cash_content_ttm`（盈利现金含量，`ratio`）、`revenue_growth_ttm`（营收同比增速，`%`）、`debt_to_assets`（资产负债率，`%`）；
  - **严格 PIT 股东筹码与风险（5 个）**：`holder_num_change_pct`（股东户数环比变化率，`%`）、`top10_float_ratio`（前十大流通股东持股集中度，`%`）、`holder_net_trade_ratio_90d`（近90日重要股东净增减持占流通股比，`%`）、`equity_pledge_ratio`（中登周报股权质押率，`%`）、`upcoming_float_unlock_ratio_90d`（未来90日限售解禁占总股本比，`%`）。

### 4.2 可解释策略代码
每个策略独立存放（公开在 `strategies/public/`，私人在 `<private>/strategies/`），逻辑用直白 Python 编写，元信息与参数集中声明在顶部：

```python
META = {
    "id": "demo_momentum_liquid",
    "name": "20日动量与流动性筛选（公开示例）",
    "version": "1.0.0",
    "visibility": "public",              # public | private
    "category": "趋势动量",              # 可选：开放式分类字符串；引擎仅内置 multifactor 与缺省 other，本地 config.toml [strategy_categories] 可选配置展示名
    "schedule": {
        "draft": "post_close",           # post_close | none
        "confirm": "pre_open_auction",   # pre_open_auction | post_auction_0926 | pre_close_1450 | none
    },
    "factors": ("ret_20d", "amount_mean_20d", "ma20_bias"),
    "datasets": ("stock_list", "daily_bars", "realtime_quote"),
    "dataset_fields": {                  # 可选：按数据集声明必需标准字段，供路由自动选源
        "realtime_quote": ("last", "prev_close", "limit_up", "limit_down"),
    },
    "uses_ai_evidence": False,
    "params": {
        "max_positions": 5,
        "single_weight_pct": 20.0,
    },
    "description": "...",
}
```

统一实现三个纯语义钩子（按策略类型可只实现所需阶段）：
1. `screen_post_close(ctx, params) -> PlanResult`：盘后初选，输出候选列表、淘汰汇总及每只股票的逐条件 `CheckEvidence`（条件名、实际值、门槛、状态 `passed/failed/missing`、中文说明、来源与时间）；盘后阶段禁止读取次日实时报价。
2. `confirm_before_trade(ctx, draft_plan, params) -> PlanResult`：交易前复核，读取冻结的初版名单副本与最新实时行情，输出最终手动行动指令（`CandidateItem`：动作、入场触发条件、最高可接受价、参考仓位、止损/止盈退出规则、放弃或证据不足原因）。
3. `check_exit(ctx, positions, params) -> list[ExitAdvice]`：针对模拟账户持仓或人工提供的 `PositionInput`，输出明确的继续持有 / 退出建议与依据（含 A 股当日买入 T+1 限卖保护）。

- **注册、AI 边界与公开策略库**（`strategies/registry.py`、`strategies/runner.py`）：发现并校验公开与私人策略源码并记录文件 SHA-256（动态加载时写入 `sys.modules` 兼容 Python 3.13 `@dataclass`），同 `id` 要求版本号严格递增；`StrategyContext` 按 `META.datasets` 声明在盘后/复核/退出阶段分别加载只读板块目录、板块指数多日截面、涨跌停池/统计、资金流、集合竞价快照与严格 PIT 财报 TTM（`financial_ttm`），并提供受控带缓存的 `fetch_concept_members`、`fetch_index_bars`（单指数 PIT 历史日线，支撑大盘慢均线择时）与限 confirm/exit 阶段的 `fetch_board_index_snapshot`（禁止盘后初选读取实时板块快照）；`StrategyContext.extract_ai_evidence` 仅允许 `uses_ai_evidence=True` 的策略显式调用，纯代码策略调用立即报错（零大模型调用）。
- **已落地公开策略**（`strategies/public/`，共 3 套，均纯代码零 AI 调用）：
  1. `demo_momentum_liquid`（`post_close` + `pre_open_auction`）：20 日动量与流动性筛选示例；
  2. `concept_trend_momentum`（`post_close` + `pre_close_1450`）：主线概念强势趋势策略——盘后按横截面相对超额强弱与涨停聚类筛选同花顺主线概念，并在主线成分股内精选强动量与东财主力资金共振股，次日 `14:48` 尾盘复核不追高、防冲高回落与主线退潮，持仓执行硬止损、移动止盈与 10 日均线破位退出；
  3. `concept_first_to_second`（`post_close` + `post_auction_0926`）：主线概念一进二策略（打法 A）——盘后核验涨停封板情绪并在主线概念内筛选优质 10% 主板首板，次日 `09:26` 依据扶摇集合竞价终态与涨停价确认适度高开（`+1.5% ~ +5.5%`）、量能承接且未一字涨停买入，持仓执行硬止损、次日不晋级/断板果断退出与封板续持保赔率。

## 5. 双账本与防重设计

- **不可变运行档案（`runs/`，`ledger/store.py`）**：每次 `draft` 或 `confirm` 成功后以排他创建模式写入唯一 `run_id` 目录下的 `plan.json` 并登记至 `runs/ledger.sqlite`（`run_index`），禁止原地覆盖；重复执行生成新 `run_id`（`retrospective` 与 `source_run_id` 可溯源）。
- **定时防重声明（`claim`，`ledger/store.py`）**：借鉴 `daily_stock_analysis` 的防重模式，在 `scheduled_claims` 表以 `(strategy_id, strategy_version, trading_day, stage)` 为主键通过 `INSERT OR IGNORE` 原子认领，记录 `running / completed / failed` 状态与 `retrospective` 标记；永久保留认领记录且交易策略（`draft`/`confirm`）失败后绝不释放，避免定时重试重复建单或发送；仅本地历史库更新与云端同步等基础设施定时任务（`history_update`/`cloud_sync`）允许通过 `allow_retry_failed=True` 将 `failed` 记录原子接管为 `running` 恢复补跑（`running`/`completed` 仍严格防重）。
- **原名单跟踪表（`ledger/review.py`）**：在 `observations` 表以 `(run_id, symbol, horizon, revision)` 追加修订版追踪 T+1 / T+3 / T+5 复权观察收益与 T+1 最高买入价触发状态，固定标注“原名单价格观察，非扣费模拟账户收益”，绝不改写原名单或触碰模拟账本。
- **独立前向模拟账本（`accounts/`，`ledger/account.py`）**：每个策略版本绑定独立目录（`<strategy_id>__v<version>/`：`state.json`、`events.jsonl`、`nav_history.jsonl`），采用纯确定性整数分（`Decimal` + `ROUND_HALF_UP`）状态转换函数（`rollover_day`、`apply_order`、`compute_snapshot`），严格执行 A 股 T+1 可卖约束、100 股整手买入、涨停不买/跌停不卖/停牌拒单、资金不足拒单、佣金（默认万一最低 5 元）、卖出印花税（默认万五）与双边滑点（默认 0.1%），支持仅从 `events.jsonl` 从头重放重建完整状态。

## 6. 对话入口与离线 HTML 报告

- **CLI**：唯一权威命令集合（如 `data doctor`、`data fetch`、`data history-update`、`strategy list`、`run draft`、`run confirm --auto-sim`、`run check-exit`、`account list/show/init/mark/apply-confirm`、`review`、`report export`、`report dashboard`、`report portal`、`report export-site`、`schedule generate`、`backtest strategy/panel/backfill/list/report`、`news collect/brief`、`channel doctor/send/telegram-poll`、`research mine/experiments/arena-forward/factor-study/factor-report/multifactor-study/multifactor-report`）。
- **零依赖 STDIO MCP**：借鉴 AlphaSift `mcp.py`，使用纯 Python 标准库实现 JSON-RPC 2.0 STDIO MCP 服务端，将核心操作（共 31 个工具，覆盖行情体检、全 28 数据集通用只读查询 `quant_fetch_data`、策略两段式运行、账本管理、历史回测与离线回测复盘报告 `quant_backtest_report`、全站统一门户刷新 `quant_refresh_portal`、公开静态站导出、新闻简报、通道通知、自动因子挖掘、单因子七步研究 `quant_research_factor_study`、单因子复盘报告 `quant_research_factor_report`、原生多因子合成研究 `quant_research_multifactor_study`、多因子离线报告与总索引 `quant_research_multifactor_report` 及前向赛马）暴露为清晰工具，供任何 Agent Harness 或 DSH 直接挂载，无 Node 桥接开销。
- **全站双主入口统一离线 HTML 报告与独立公开静态站**：私人工作区所有离线 HTML 均零外链、纯相对路径互跳并共享顶部导航栏（`report/site_nav.py`：`QUANT LOCAL` + `[ 历史回测中心 ] | [ 模拟盘中心 ]`），由根入口 `<private>/index.html`（`report/portal.py`）统一收口，严格通过 `register_*_provider` 回调注入只读数据以守住 `report/` 单向依赖：
  - **主入口一 · 历史回测中心**（`<private>/data/backtests/index.html`，`report/backtest_report.py`）：统一聚合 `data/backtests/bt_*.json` 全部完整策略回测与 `data/research/multifactor_studies/mfstudy_*.json` 多因子合成方案，支持检索、排序与开放式策略分类平级分页（引擎仅内置 `multifactor` 与缺省 `other`，其余按策略 `META.category` 自动分组并可选读取本地 `config.toml` `[strategy_categories]` 中文名）；每类策略下可通过 `CategorySubpage` 挂接附属研究子页（默认在 `multifactor` 下挂接单因子体检总索引 `data/research/reports/index.html` 与多因子独立索引 `data/research/multifactor_reports/index.html`，不再将单因子体检提拔为顶层入口）；并为全部 `bt_*.json` 生成脱敏单文件离线复盘 HTML 报告（`data/backtests/reports/<backtest_id>.html`，与 `report/multifactor_report.py` 保持首屏 4 张人话收益风控主卡 + 净值/回撤 SVG + 逐年与月度热力矩阵 + 5 宽基基准 + 2× 滑点自动关联 + 折叠审计抽屉的信息密度，严格通过 `find_leaks` 零泄漏检查）。
  - **主入口二 · 模拟盘中心**（全策略统一，三层钻取）：第一层全策略横向对比总览 `<reports>/dashboard.html`（`report/dashboard.py`，支持活跃/全部/空仓一键切换，直达各策略累计模拟、最新操作单与最新历史回测）；第二层单策略累计模拟盘报告（`report/account_report.py`，默认 `<reports>/accounts/<strategy_id>__v<version>.html`，明示「本机自查版 · 含绝对资金与持仓明细 · 严禁直接对外发布」，涵盖独立归一化净值曲线、收益/回撤/费用摘要、持仓与 T+1 解锁状态、历史成交/拒单流水、原名单 T+1/T+3/T+5 观察复盘、历史单日研报归档与最新历史回测一键对照）；第三层单日选股操作单（`report/html_renderer.py`，导出于 `<reports>` 目录树内时自动挂接共享顶栏与 `rel_href` 动态返回链路）。支持在工作区 `config.toml` 中通过可选 `[paths]` 自定义 6 个逻辑子目录相对路径（严格防越界与防重叠，环境变量优先）以及可选 `[report]` 开启按日分目录归档（`daily_layout = "by_date"`）、中文易读文件名（`filename_style = "readable"`，单日同策略同阶段自动追加 `_第2版` 递增、多版本账户页自动附 `_v{version}`）与技术标识降噪（`hide_technical_ids = true`）；所有报告跨页解析由 `report/report_index.py` 维护的原子 `<reports>/.report_index.json` 优先定位，缺失时自动回退递归扫描 HTML `<meta name="quant-run-id">` / `<meta name="quant-account-id">` 及存量传统文件名（默认全部保持原行为向后兼容）。
  - **独立公开静态站隔离边界**（`report/site_export.py`）：面向源码仓与私人工作区之外的独立静态站目录（缺省 `~/Documents/QuantPublicSite`），默认仅导出公开策略（支持白名单私仓策略仅导脱敏归一化净值曲线与汇总、严格隐藏源码/参数与资金绝对额），不受本机私人模拟页、工作区 `[paths]`/`[report]` 布局与工作区导航污染，经原子 staging 与全文件 `find_leaks` 零泄漏闸门后同步并支持仅本地提交（永不推送远程）。
