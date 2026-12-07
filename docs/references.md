# 参考仓库与数据源能力手册

本手册汇总已调研的第三方开源仓库、可复用能力、开源许可红线以及本机实测过的数据源渠道。

**复用顺序原则**：优先评估和借力 GitHub 第三方开源实现。实际接入或复制前须再次核对目标版本、接口契约与许可证条款。

---

## 一、开源许可红线速查（避免污染未来开源主库）

| 许可级别 | 涉及仓库 | 本项目处理规则 |
| --- | --- | --- |
| **宽松许可（可用/可按条款复用）** | **MIT**：Qlib、Vibe-Trading、daily_stock_analysis、Tick Stock Panel（仅根与后端）、pluggy、vn.py、LangGraph、RD-Agent、hftbacktest<br>**Apache-2.0**：AlphaSift、OpenBB、stevedore、TradingAgents（核心）<br>**BSD-2-Clause**：Apprise | 可直接作为可选依赖包、按条款复用思路或受控引用；引用代码须保留原版权与许可声明。 |
| **强限制 / 专有 / 强传染（严禁复制进源码）** | **RQAlpha**（非商用限制）、**TSP `tivelo-*` 子包**（PolyForm Noncommercial）、**TradingAgents-CN `app/frontend/core`**（专有许可）、**TrendRadar**（GPL-3.0）、**eltdx**（限制商业与自动交易） | **绝不复制其代码进本开源仓**；仅可学习公开规则设计，或由用户自行作为外部独立进程部署调用。 |
| **弱传染（谨慎）** | **NautilusTrader**（LGPLv3） | 仅学习其“Python 编排 + Rust 回测/实时共享内核”架构设计，不直接嵌入代码。 |

---

## 第一版采纳清单（参照重写，不复制源码）

以下第三方参考文件核对于 `2026-11-26`，均采用零第三方依赖纯标准库重写方案（不直接复制原文件或依赖 `pandas`/`requests`）；后续各模块实际接入时需再锁定对应提交基线。

### 直接借鉴设计并重写

1. **AlphaSift `alphasift/mcp.py` STDIO 收发层**（Apache-2.0）→ **T1.6**
   - 借鉴点：同时支持 `Content-Length` 头分帧与按行 JSON 两种协议；单帧与头部大小上限；将 `stdout` 复制专供协议写流、原 `stdout` 重定向至 `stderr` 防止打印污染协议；JSON 解析失败统一回 `-32700`。
2. **AlphaSift `alphasift/snapshot.py` 源健康度设计**（Apache-2.0）→ **T1.1**
   - 借鉴点：持久化 JSON 健康记录（版本号、连续失败次数、上次成功时间、耗时、错误信息截断至 300 字符）与按健康度排序；临时文件写入后原子替换；某源缺少策略所需字段视为能力缺口而非故障，不对该源降级；所有实时源均失败时才回退至上次成功快照并显式标注过期。
3. **TSP `backend/app/factors/registry.py` 依赖拓扑与注册校验**（根目录 MIT，避开 `tivelo-*`）→ **T1.2**
   - 借鉴点：`factor_calculation_order` 深度优先拓扑排序与循环依赖拦截、`factor_warmup_bars` 沿依赖链累加窗口且并列输入取最大值，以及同 `id` 版本未提升拒绝注册的规则。
4. **daily_stock_analysis `src/services/scheduled_analysis_claim.py` 防重认领模式**（MIT）→ **T1.4**
   - 借鉴点：SQLite 主键加 `INSERT OR IGNORE` 原子认领；按原定计划时点而非实际轮询时刻认领；失败后不释放认领避免重复发送或重复建单；SQLite 异常直接抛出。不采用其 7 天后清理旧记录的做法，由本系统自行补充执行状态字段与“事后补查”标记。

### 只读参考（形态、协议与细节）

1. **TSP `backend/app/data_providers/capabilities.py`** → **T1.1 `data doctor`**：借鉴能力矩阵输出结构（`candidates`、`pending` 及其不可用原因、`effective`、`usable` 与可读门禁标签）。
2. **Vibe-Trading `agent/backtest/loaders/_http.py`**（MIT）→ **T1.1**：借鉴先尝试标准 JSON 再剥离 JSONP 外壳的解码顺序，以及同主机最小请求间隔控制。
3. **数据源实测协议细节见下文第三节** → **T1.1**：基于实测端点、错误码映射与单位换算口径纯标准库独立实现。

---

## 二、第三方开源参考仓库按模块分类

### 1. 日常选股、形态扫描、MCP 与报告（第一版最高优先级）

| 仓库与核对基线 | 许可 | 最值得用的具体能力与源码入口 | 已知坑点与避坑边界 |
| --- | --- | --- | --- |
| **[AlphaSift](https://github.com/ZhuLinsen/alphasift)**<br>基线：`26a18fe` | Apache-2.0 | 1. **零依赖 STDIO MCP 服务端**（`alphasift/mcp.py`，MCP 2024-11-05，纯标准库，极佳直接样板）<br>2. **A 股多源快照与持久化健康降级**（`alphasift/snapshot.py`：新浪/东财/Tushare 预算超时与健康度自动排序）<br>3. **A 股形态扫描**（`alphasift/patterns.py` `scan_patterns`）<br>4. **T+N 纸面观察与 HTML 日报/静态看板思路**（`evaluate.py`、`daily_report_html.py`） | 同运行 ID 可覆盖、坏档可能跳过，不满足不可变档案要求；快照只做回退不做字段级合并；部分日 K 条件只对预筛前 N 只补拉；T+N 是价格观察而非扣费模拟账本。 |
| **[Tick Stock Panel (TSP)](https://github.com/shy3130/tick-stock-panel)**<br>基线：`beeb062` / `ef5d638` | 根/后端 MIT；`tivelo-*` 非商用 | 1. **因子依赖拓扑排序与最小预热计算**（`backend/app/factors/registry.py`：`factor_calculation_order`、`factor_warmup_bars`）<br>2. **数据源能力与路由矩阵**（`backend/app/data_providers/capabilities.py`、`/api/capabilities`）<br>3. **AI 助手策略草稿交互流**（`backend/app/custom/assistant/tools.py`） | 日线 enriched 默认前复权且可能混入未完成盘中蜡烛；财务历史合并只留最新公告日，不能回放修订；复盘仅留最近 20 条；避开 `tivelo-*` 子包代码。 |
| **[daily_stock_analysis](https://github.com/ZhuLinsen/daily_stock_analysis)**<br>基线：`v3.35.0` / `106f4c66` | MIT | 1. **定时任务防重认领**（`src/services/scheduled_analysis_claim.py`：SQLite 主键 + `INSERT OR IGNORE` 原子认领，按原定计划时点而非轮询时刻认领，失败后不释放认领）<br>2. **单股研报组织与通知契约**（`src/notification_contracts.py`、`src/scheduler.py`） | 只记录是否已认领、无 `running`/`completed`/`failed` 状态字段，且 7 天后删除旧认领，本项目不采用删除并自行增加状态与“事后补查”标记；自然语言策略样例是分析指令而非可执行数学规则；历史接口需补核实来源、复权与可用时间。 |
| **[Vibe-Trading](https://github.com/HKUDS/Vibe-Trading)**<br>基线：`2e7ce4b` / `2134f408` / `3198a8a8` | MIT | 1. **HTTP 限流退避、失败重试与成功复用**（`agent/backtest/loaders/_http.py`、`tencent_loader.py`、`data_gateway/cache.py`）<br>2. **带 `data_as_of` 与证据链的研究制品接口**（`agent/src/api/research_artifact_routes.py`）<br>3. **多角色研究团队路由**（`swarm_routes.py`、`mcp_server.py`）<br>4. **基线 `3198a8a8` 数据网关健康与 A 股扩展参考**：`agent/src/data_gateway/routing.py`（指数冷却退避、每范围至多一次半开恢复探测优先曾成功源并轮换、`retry_after` 只读估算）、`agent/backtest/loaders/eastmoney_client.py`（区分东财数据中心 `code=9201` 空结果与 `code=9501` 拒绝）、`agent/backtest/loaders/baostock_loader.py`（全局套接字串行锁、每消息超时与 EOF 防空转）、`agent/src/tools/{dragon_tiger_tool,margin_trading_tool,block_trades_tool,northbound_tool,southbound_tool}.py` + `tushare_fallbacks.py`（北向 `2024-08-19` 披露切分与南向刻意排除 Tushare 累计净买入存量 `ggt_ss`/`ggt_sz`）。均采用纯标准库按契约重写，未引入第三方依赖或原文件复制。 | 回测（次日开盘+滑点）与日线模拟盘（收盘零滑点）成交口径不一致，不能直接拿来当统一账本；市场筛选仅取东财第一页 100 条；`eastmoney_client` 的 `push2his` 在本机网络易断连，实际改用 `datacenter-web.eastmoney.com`。 |
| **WorkBuddy 一进二分享页**<br>（非开源仓库，仅样式参考） | 仅参考排版 | 深红渐变标题 + 金色一句话结论 + 七章阅读顺序（昨日原名单复盘 → 市场环境 → 候选清单 → 资金/公告核验 → 筛选分组 → 后续与退出条件 → 缺项与折叠原始证据）。 | 不照搬其首板规则与荐股结论；原页存在个别统计数字与明细不一致，必须由程序从同一份归档数据严格统计。 |

### 2. 插件机制、数据适配与通知（极简工具参考）

| 仓库 | 许可 | 借鉴/复用定位 | 边界 |
| --- | --- | --- | --- |
| **[OpenBB](https://github.com/OpenBB-finance/OpenBB)** | Apache-2.0 | 数据提供方三段式结构：`统一查询模型 → Provider Fetcher → 标准化输出`。 | 不保证 A 股停牌/复权/财报完整性，仅借架构模式。 |
| **[pluggy](https://github.com/pytest-dev/pluggy)** | MIT | 轻量 Python 插件钩子注册、校验与注销。 | 仅用于插件发现与钩子调用，不承担权限与版本冻结。 |
| **[stevedore](https://github.com/openstack/stevedore)** | Apache-2.0 | Python `entry_points` 驱动加载与重名处理。 | 可选扩展机制，第一版目录扫描已够用。 |
| **[Apprise](https://github.com/caronc/apprise)** | BSD-2-Clause | 后续接入多渠道通知（Telegram、邮件、Webhook 等）的现成推送底层。 | 只管发消息，防重、送达记录与重试由本系统掌控。 |

### 3. 量化回测内核、因子研究与 A 股规则（第二阶段重点参考）

| 仓库 | 许可 | 借鉴/复用定位 | 边界 |
| --- | --- | --- | --- |
| **[NautilusTrader](https://github.com/nautechsystems/nautilus_trader)** | LGPLv3 | Python 编排 + Rust 共享执行内核、回测与实时模拟共用同一套引擎和时钟隔离。 | 只学架构与接口抽象，不直接嵌代码。 |
| **[Qlib](https://github.com/microsoft/qlib)**<br>基线：`v0.9.8` / `5435523` | MIT | 因子研究流水线、PIT 历史时点可见性测试（`tests/test_pit.py`）与模型评估基准。 | 数据完整度仍取决于上游供应商。 |
| **[RQAlpha](https://github.com/ricequant/rqalpha)** | 非商用条款 | A 股 T+1 可卖数量、分红送转、拆股与退市持仓处理逻辑（`StockPosition`）。 | **许可受限，仅看业务规则，绝不抄代码**。 |
| **[vn.py](https://github.com/vnpy/vnpy)** | MIT | 网关抽象、事件引擎与订单状态机（`MainEngine` / `OmsEngine`）。 | 不做实盘交易端，仅作状态机对照。 |
| **[hftbacktest](https://github.com/nkaz001/hftbacktest)** | MIT | 队列位置与延迟撮合模型。 | 高频专用，日频/尾盘阶段不需要。 |

### 4. AI 投研、因子挖掘与独立新闻产品（后续扩展）

| 仓库 | 许可 | 借鉴/复用定位 | 边界 |
| --- | --- | --- | --- |
| **[TradingAgents](https://github.com/TauricResearch/TradingAgents)**（`9fa1196`） | Apache-2.0 | 多角色分析师、多空辩论与结构化决策图。 | 输出须转为本系统标准决策单并过硬风控，不直接写账本。 |
| **[LangGraph](https://github.com/langchain-ai/langgraph)** | MIT | Agent 状态图、检查点与恢复。 | 节点重跑不自动保证外部副作用幂等。 |
| **[RD-Agent](https://github.com/microsoft/RD-Agent)**（`484776c`） | MIT | “假设 → 代码 → 回测 → 反馈”自动因子挖掘循环，配合 Qlib。 | 须在隔离环境运行并做独立样本外验证。 |
| **[AlphaEvo](https://github.com/ZhuLinsen/alphaevo)**（`2e8b55e`） | 核对对应提交 | 候选因子研究参考。 | 部分异常/缺失会被静默置零，不可信其缺数口径。 |
| **[TradingAgents-CN](https://github.com/hsliuping/TradingAgents-CN)**（`51060a7`） | 混合许可 | 仅参考中文投研分工说明。 | `app/`、`frontend/`、`core/` 为专有许可，禁止复制到开源仓。 |
| **[TrendRadar](https://github.com/sansan0/TrendRadar)** / **[oo.news](https://oo.news/)** | GPL-3.0 / 闭源 | 独立新闻聚合、卡片体验与情绪简报参考。 | GPL-3.0 不可合入主仓；如需使用须独立部署。 |

---

## 三、A 股数据源实测结论与字段口径

### 1. 本机实测连通性（2026-11-26 14:25，Asia/Shanghai）

| 渠道 | 鉴权 | 本机实测结果 | 适用场景与已知限制 |
| --- | --- | --- | --- |
| **同花顺扶摇** (`fuyao.aicubes.cn`) | `FUYAO_API_KEY` | **正常**（快照 1.97–2.85s、日历 0.11s、标的列表 2.00s） | `prices/snapshot?limit=6000` 可单请求拉全 A 股 5,584 只（含北交所 358 只，不含指数/ETF），`volume` 为股、`turnover` 为元，不含中文名/市值/换手/五档/涨跌停价；`/api/meta/tickers/list` 含代码与中文名，`list_date` 实测全为空；`prices/historical` 与 `historical-batch`（单次最多 10 只、最长 10 年，支持 `1d`/`1w`/`1mo`）提供 `none`/`forward`/`backward` 三口径，其中 `forward`/`backward` 为加减差额复权（不能直接作比例因子），本系统改用 `/api/a-share/corporate-actions/adjustment-factors`（无事件时返回 `code=3002`）按比例公式推算；API Key 可直接拉取整库 Parquet（预签名链接 300 秒有效，实测 `daily-k` 174.42 MB / 10,417,406 行 / 5,581 只、`daily-k-10d` 1.00 MB、`adjustment-factors` 0.29 MB / 57,889 条事件，约每交易日 16:00 更新）。实测 30 只近 2 年有除权事件股票（1 年窗口）相对后复权比值与 Tushare `adj_factor` 最大相对误差 0.162542%（超过 0.2% 为 0 只），本地历史库与扶摇 REST 日线彼此误差 0.000000%；2026-11-25 全市场收盘价与 Tushare 5,573 只 100.0000% 匹配。估值接口（`valuations/snapshot`）仅含 PE/PB/PS/PCF，不含换手与市值；主力资金端外不可用。 |
| **Tushare** (`api.tushare.pro`) | `TUSHARE_TOKEN` | **正常**（`daily` / `daily_basic` / `adj_factor` / `stock_basic` 均可用） | 盘后完整数据主力：未复权日线（5,573–5,578 只）、复权因子、`daily_basic`、`stock_basic`（5,581 只）、`trade_cal`、财报三表与 `fina_indicator`、`moneyflow_dc`、`dc_index/dc_member`。注意单位：`vol` 为手（×100 成股）、`amount` 为千元（×1000 成元）、市值/股本为万元/万股（×10000）。当日 `daily` 与 `daily_basic` 在刚收盘时（15:02）尚未入库（返回空行），通常盘后约 16:00 前后入库完成（16:01 实测已返回 5,578 条）。`rt_k` 需额外权限、`rt_min` 限频极严（5 次/分、10 次/时）。 |
| **腾讯行情** (`qt.gtimg.cn` / `web.ifzq.gtimg.cn`) | 免费免 Key | **正常**（实时报价 0.09s、日线 0.16s） | 免费实时个股报价与 `fqkline` 不复权日线（末尾参数留空，结果键为 `day`）。**板块成交量差异**：科创板（`68` 开头）实时 `[6]` 与日线成交量原值即为股（×1），其余主板/创业板/北交所为手（×100）；实时报价 `[37]` 成交额单位为万元（×10,000），`[44]`/`[45]` 流通/总市值单位为亿元（×100,000,000）；盘口量 `[10]`/`[20]` 单位尚未经交叉核实，暂不输出。`fqkline` 请求结束日期晚于当日时不返回当日 K 线；北交所日线历史基本不可用（仅返回当日或为空）。 |
| **新浪行情** (`vip.stock.finance.sina.com.cn`) | 免费免 Key | **正常**（`hs_a` 全市场 70 页约 23–30s） | 免 Key 可拿全市场实时/盘后价、换手率（`turnoverratio`）、总市值（`mktcap`）、流通市值（`nmc`）、PE/PB 与不含日期的时刻 `ticktime`。`hs_a` 含北交所（实测 5,580 只，含北交所 357 只）；`volume` 单位为股（×1），`amount` 单位为元（×1），`mktcap`/`nmc` 单位为万元（×10,000）。 |
| **东方财富** (`datacenter-web.eastmoney.com` / `push2.eastmoney.com`) | 免费免 Key | `push2.eastmoney.com` **本机断连**；`datacenter-web.eastmoney.com` **正常**（200 OK） | `push2` 易被对端关闭不作主行情源；`datacenter-web` 实测稳定返回龙虎榜（含买卖前五席位）、融资融券、北向/南向资金与大宗交易，已接入免 Key 适配器（区分 `code=9201` 空数据与 `code=9501` 拒绝；公告正文仍结合巨潮资讯 CNINFO）。 |
| **BaoStock** (`data/baostock.py`) | 免费免 Key（可选extra） | 协议与护栏已在离线单测核验 | 通过 `pyproject.toml` 可选分组 `baostock = ["baostock>=0.8.8"]`（BSD 许可，会拉取 `pandas`/`numpy`）接入，顶层保持纯标准库惰性导入；仅提供沪深不复权日线（`adjustflag="3"`，无 `adj_factor`、无 `.BJ`）与交易日历兜底。 |
| **TickFlow / AKShare** | 免费/Key | 历史已调研，本次未重测 | 作为可插拔备用通道预留；注意 TickFlow 涨跌幅为比例（0.01=1%），扶摇/新浪/Tushare 为百分数（1=1%），入口统一标准化。 |

### 2. 数据口径防范铁律

- **成交量与成交额**：入口统一标准化为 **股** 和 **人民币元**，保留原字段口径说明。
- **扶摇字段歧义**：扶摇的 `turnover` 是**成交额（元）**，不是换手率。
- **价格与复权**：下单/成交模拟与手动参考价一律使用**不复权原始价格**；跨多日收益、均线与动量指标计算须明确复权口径（后复权或不复权并标明），严禁混用前复权做历史回放。
- **财报更正未来函数**：Tushare 默认财务接口可能把事后更正值回填到早期公告行；涉及财报类策略时须核查公告日 `max(ann_date, f_ann_date)` 次交易日生效，并对存在未决更正疑点的股票采用“显式排除或封禁观察”而非无视风险。
