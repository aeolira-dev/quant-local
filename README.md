# 个人量化投研与手动交易计划系统

极简、扁平、严格解耦的本地个人量化内核：围绕**可解释策略代码**，以**两段式日常节奏（盘后初选 → 策略专属交易窗口前复核）**生成面向人工手动交易的计划报告，并通过**不可变原名单复盘**与**独立前向模拟账户**持续验证策略表现。

系统永不接入实盘自动下单；通用源码与私人资产彻底分离；对外只提供极薄对话框入口（CLI / 零依赖 STDIO MCP / 未来消息通道），不把业务内核嵌套进外部宿主。

## 核心原则

- **扁平解耦**：数据、因子、策略、账本、报告、入口各自独立、单向依赖、可单独替换。
- **公私分离**：本仓库仅保存通用程序、公开示例与文档；私人密钥、私人因子/策略、行情数据、运行档案、模拟账本与报告位于源码外的独立私人目录。
- **可解释代码**：因子库与策略库分离；策略逻辑全部写成可读 Python 代码，配合顶部元信息声明执行窗口、依赖因子与可调参数。
- **真实可核验**：保留数据来源、行情时间、接收时间与缺口；原名单冻结不可篡改；观察价格变动与扣费模拟账本严格分开。
- **随叫随跑 + 自动定时**：支持在任意对话框随时触发，也可按各策略声明的窗口生成系统原生定时任务并防重。

## 规划结构

```text
公开源码仓库（本目录）                      源码外私人目录（通过配置指向）
├── core/        最小公共数据结构与契约       ├── config.toml    渠道顺序与路径配置
├── data/        多源行情与公告获取标准化     ├── .env           个人凭据（严禁入仓）
├── factors/     公共因子库与计算引擎         ├── factors/       私人因子代码
├── strategies/  公开策略库与两段式运行器     ├── strategies/    私人策略代码
├── ledger/      不可变档案、原名单与模拟盘   ├── runs/          初选/复核/复盘归档
├── report/      对话摘要与离线 HTML 研报     ├── accounts/      各策略独立模拟账本
├── entry/       CLI、零依赖 MCP 与定时脚本   └── reports/       离线 HTML 报告归档
└── docs/        需求、架构、参考库与进度
```

后续扩展（历史回测与 Rust 加速核、自动因子挖掘、独立公开静态展示站、消息通道）均以平级模块或独立仓库形态接入，不改动现有分层。

## 文档入口

| 文档 | 内容 |
| --- | --- |
| [AGENTS.md](AGENTS.md) | AI 工作入口、六条硬约束与交接规范 |
| [docs/progress.md](docs/progress.md) | 当前阶段、跨会话接力指针与任务验收表 |
| [docs/requirements.md](docs/requirements.md) | 产品定位、第一版范围、业务口径与未定项 |
| [docs/architecture.md](docs/architecture.md) | 扁平架构、单向依赖、策略/因子契约与技术选型 |
| [docs/references.md](docs/references.md) | 第三方开源参考仓库、复用边界、许可红线与数据源实测 |
| [docs/single-factor-research-guide.md](docs/single-factor-research-guide.md) | A 股单因子七步研究流水线与截面预处理口径 |
| [docs/a-share-basics.md](docs/a-share-basics.md) | A 股交易规则、玩家与资金结构、宽基指数及投研黑话速查 |

## 快速开始（本地开发与云端沙盒）

```bash
# 1. 安装依赖（含 Polars；如需可选 BaoStock 源加 --extra baostock）
uv sync

# 2. 运行全仓单元测试（不依赖本机私人目录）
uv run python -m unittest discover -s tests

# 3. 本地初始化源码外私人工作区（默认 ~/Documents/QuantPrivate，或用 QUANT_PRIVATE_DIR 指定）
uv run python -m entry init

# 4. 在无本机私人目录的云端/CI 环境下运行临时只读会话或测试
QUANT_EPHEMERAL_WORKSPACE=1 uv run python -m entry strategy list
```

本仓库还随附可独立安装的 Antigravity 插件模板，见 [.agents/plugins/quant-local/](.agents/plugins/quant-local/)。

## 当前状态

Stage 0、Stage 1 与 Stage 2 通用引擎模块均已落地并通过回归测试（28 个标准化数据集、24 个公开因子、3 套公开示例策略、无幸存者偏差 PIT 回测 + Rust/Polars 核、单因子七步与原生多因子合成研究、双主入口离线脱敏报告门户、跨平台 Windows/Linux 定时脚本生成、31 个 STDIO MCP 工具），详情见 [docs/progress.md](docs/progress.md)。
