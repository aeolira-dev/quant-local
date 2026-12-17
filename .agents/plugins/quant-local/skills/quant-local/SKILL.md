---
name: quant-local
description: Operate the local A-share quantitative research engine (28 standardized datasets, two-stage explainable strategies, PIT backtesting, simulated T+1 ledger, news/announcement screening, and factor mining) through the quant-local MCP tools. Use when checking A-share market data health, fetching standardized market/flow/dragon-tiger/margin datasets, running strategy drafts/confirms/exits, auditing paper accounts, or running backtests and factor research.
---

# Quant Local A-Share Quantitative Toolkit

Drive the decoupled local A-share quantitative system via the `quant-local` MCP server (`python -m entry mcp`). All private credentials, private strategies, caches, run archives, and simulated accounts reside outside the source repository under `QUANT_PRIVATE_DIR` (default `~/Documents/QuantPrivate`).

## Core Invariants (Must Enforce)

1. **No Live Broker Execution**: All plans, confirmations, and simulated accounts are strictly for manual human review and paper tracking. Never imply automated real-money execution.
2. **Strict PIT & No Zero-Filling**: Missing values stay `null`/`None` with explicit gap reasons (`MISSING_CREDENTIAL`, `NO_DATA`, `CAPABILITY_UNAVAILABLE`, `FIELD_NOT_PROVIDED`). Financial statements enforce announcement-date visibility (`max(ann_date, f_ann_date) < trade_date`); `northbound_flow` isolates pre-`2024-08-19` net buy from post-`2024-08-19` turnover; `southbound_flow` excludes cumulative-stock fields.
3. **Immutable Archives & Two Ledgers**: Frozen `draft`/`confirm` runs in `runs/` are never overwritten. Price-only `observations` (T+1/T+3/T+5) and fee-adjusted T+1 simulated `accounts/` (100-share main board / 200-share STAR board minimum, stamp tax, commission, slippage) are always reported separately.
4. **Read-Only Production Plugin Runtime (Upstream-First Sync)**: NEVER edit, hot-patch, or create Git commits inside the installed production plugin runtime directory (`~/.gemini/local-plugins/quant-local` or `QUANT_LOCAL_RUNTIME_DIR`). Treat the production runtime as strictly read-only. All generic engine fixes or features must be authored and pushed in the upstream development repository first, and then pulled one-way via `python -m entry plugin sync`. Private strategies, private factors, credentials, and `config.toml` belong exclusively in `QUANT_PRIVATE_DIR`.

## Available MCP Tools (31)

### 1. Data Health & Standardized Queries
- `quant_data_doctor(probe=...)`: Inspect source availability, health status, and optional live probes across all 28 standardized datasets (`fuyao`, `tushare`, `eastmoney`, `tencent`, `sina`, `baostock`, `local_history`).
- `quant_fetch_data(dataset, ...)`: Read-only query across all 28 datasets (`daily_bars`, `daily_metrics`, `market_snapshot`, `realtime_quote`, `auction_snapshot`, `limit_pool`, `limit_stats`, `price_limits`, `concept_list`, `concept_members`, `board_index_snapshot`, `board_index_bars`, `stock_moneyflow`, `board_moneyflow`, `financial_ttm`, `shareholder_count`, `top10_holders`, `holder_trade`, `equity_pledge`, `share_float`, `sw_industry`, `dragon_tiger`, `margin_trading`, `northbound_flow`, `southbound_flow`, `block_trades`, `trade_calendar`, `stock_list`), bounded by `limit` (1-200) and field projection.
- `quant_update_history(...)`: Incrementally update local Parquet daily bars after market close (`>= 15:05`).

### 2. Two-Stage Strategy Workflow & Ledger
- `quant_list_strategies(visibility=..., confirm_window=..., compact=...)`: Discover validated `public` or `private` strategies and their scheduled windows (optional `confirm_window` filter and `compact=true` concise listing).
- `quant_run_draft(strategy_id, ...)`: Post-close initial screen, optionally marking simulated accounts and exporting a sanitized offline HTML report.
- `quant_run_confirm(strategy_id, ...)`: Pre-trade / auction / tail confirmation against latest quotes/auction snapshots (`auto_sim=true` executes exit-first then integer-lot buy simulation; `compact=true` trims MCP payload while keeping full offline HTML reports and immutable `runs/` archives intact).
- `quant_check_exit(strategy_id, ...)`: Evaluate exit rules against open simulated positions (respecting T+1 lock).
- `quant_list_accounts()`, `quant_show_account(...)`, `quant_init_account(...)`, `quant_mark_account(...)`: Inspect, initialize, and mark-to-market isolated simulated accounts.
- `quant_list_runs(...)`, `quant_review_run(...)`, `quant_export_report(...)`, `quant_export_public_site(...)`, `quant_refresh_portal(...)`, `quant_generate_schedule(...)`: Inspect immutable runs, compute T+N observations, export sanitized HTML reports/public static sites, rebuild the unified dual-main-entry report portal (`index.html`, Backtest Center, Paper Center + per-strategy cumulative paper reports), and generate portable `$HOME`-based Windows PowerShell or Linux `crontab` task schedules (`platform="windows"|"linux"`).

### 3. Backtesting, Research Mining & News/Notifications
- `quant_run_backtest(...)`, `quant_list_backtests(...)`, `quant_backtest_report(...)`: Run and inspect unbiased PIT backtests (including delisted stocks, corporate actions, optional `max_daily_amount_participation_pct` real-liquidity buy cap across `strategy_reuse` and Rust C-ABI v4 `panel` kernels, multi-fee signal reuse, and benchmark comparisons; `save=true` auto-exports offline sanitized HTML backtest reports), export or batch-backfill historical `bt_*.json` reports, and refresh the unified Historical Backtest Center (`data/backtests/index.html`).
- `quant_research_mine(...)`, `quant_research_experiments(...)`, `quant_research_arena_forward(...)`: Run isolated Train/Valid/Test factor mining with multiple-testing gates, inspect/filter single-factor and multi-factor study records (`kind="all"|"single"|"multifactor"`, `scheme_id`, `stage`) and track/cancel async research jobs (`fsjob_...` / `mfjob_...`), and compare forward/backtest leaderboards.
- `quant_research_factor_study(factor_id, ...)`: Run the standardized 7-step single-factor research pipeline (3x MAD + SW L1 industry/size OLS neutralization, Train-only direction lock, multi-horizon IC decay, 5/10-group monotonicity, Top-N/Buffer 1x/2x slippage backtests vs H00852.CSI, in-sample correlation dedup, and 4-tier verdict); supports `async_job=true` for 12-year full-history studies and defaults to `export_report=true` (auto-exporting the single-factor HTML report and refreshing `data/research/reports/index.html`).
- `quant_research_factor_report(...)`: Read-only export of a sanitized, zero-external-link single-file HTML single-factor review report (with inline SVG charts and back-link to `index.html`) and chat summary from any saved `study_id`, `experiment_id`, or latest `factor_id`, supporting zero-recompute `compare_study_ids` comparison, automatic `data/research/reports/index.html` refresh, and zero-argument / `rebuild_index=true` / `backfill_missing=true` index rebuild & HTML backfill.
- `quant_research_multifactor_study(primary_spec, ...)`: Run native multi-factor synthesis research on the shared PIT standard universe (default cross-sectional `Rank [0,100]` or optional `zscore` after 3x MAD + SW L1 industry/size neutralization, optional `cap_quantile` top-tail capping, `filter_drop` front-end exclusion, one-sided `penalty`, multi-stage `ablation_specs` × `rebalance_freqs` grid with strict in-sample blind freezing of the primary scheme/frequency, uncapped `max_per_industry=0` control, `neighbor_top_ns` capacity checks, stress windows, and same-universe `run_random_baseline` verification); supports `async_job=true` (`mfjob_...`), archives JSON + SQLite `multifactor_studies`, and auto-exports offline HTML report and index.
- `quant_research_multifactor_report(...)`: Read-only export of a sanitized 6-section offline HTML multi-factor report and searchable master index (`data/research/multifactor_reports/index.html`, with collapsible in-sample `ablation × rebalance_freq` grid and bidirectional navigation to `../reports/index.html`) from any archived `study_id` or `scheme_id`, supporting `rebuild_index=true` and `backfill_missing=true`.
- `quant_collect_news(...)`, `quant_news_brief(...)`: Screen CNINFO announcements, Fuyao flashes, and Tushare news with deterministic sentiment/risk checks.
- `quant_channels_doctor()`, `quant_send_notification(...)`: Check channel readiness and send sanitized, deduplicated notifications.

## Updating the Local Plugin (CLI, One-Way Only)

- Audit drift / isolation state: `uv run python -m entry plugin status --fetch`
- Pull upstream updates into the read-only production runtime (`uv sync --frozen` + Rust rebuild if needed + atomic `plugin.json`/`SKILL.md`/`mcp_config.json` refresh): `uv run python -m entry plugin sync` (or `--ref v0.2.6` to pin a release tag).
- Never resolve local runtime drift by committing inside the production directory; either discard unintended local changes with `--reset-to-upstream` (after confirming with the user) or land changes in the upstream repo first.
