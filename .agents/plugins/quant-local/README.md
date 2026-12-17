# Quant Local Plugin (A-Share)

Open-source Antigravity plugin bundle for **Quant Local** — a decoupled local A-share quantitative research kernel with 28 standardized datasets, explainable Python strategies, two-stage (`post_close` -> `pre_trade`) execution planning, unbiased PIT backtests, and integer-cent T+1 paper simulation.

## What Is Included

- `plugin.json`: Antigravity plugin manifest (`quant-local`).
- `skills/quant-local/SKILL.md`: Agent skill covering all 31 MCP tools and 28 A-share datasets.
- `mcp_config.example.json`: Portable MCP server template launching `python -m entry mcp`.

## Open-Source Setup (Zero Private Assets Required)

1. Sync environment dependencies from the repository root:
   ```bash
   uv sync                  # Core minimal install (polars + pure stdlib)
   uv sync --extra baostock # Optional: include free TCP BaoStock fallback
   ```
2. Initialize your local private workspace (stored **outside** this repository, default `~/Documents/QuantPrivate`):
   ```bash
   uv run --extra baostock python -m entry init
   ```
3. Optional credentials in `~/Documents/QuantPrivate/.env`:
   - Zero-key free sources work immediately without credentials: `tencent`, `sina`, `eastmoney` (`datacenter-web`), `cninfo` announcements, and optional `baostock`.
   - Optional `FUYAO_API_KEY` and `TUSHARE_TOKEN` unlock full-market cross-sections, auction snapshots, PIT financial statements, shareholder datasets, and local Parquet history backfill.
4. Wire & keep the production plugin runtime strictly synced from upstream (Dev/Prod isolation):
   - Always develop and release changes in your development repository -> push to upstream Git -> then sync the local production runtime one-way from upstream:
     ```bash
     # Inspect drift / isolation state of the local production plugin runtime
     uv run python -m entry plugin status --fetch

     # One-way sync from upstream (fast-forward only, refuses dirty/diverged prod runtime,
     # runs `uv sync --frozen`, rebuilds Rust kernel if needed, and atomically syncs
     # plugin.json, skills/, and rendered mcp_config.json)
     uv run python -m entry plugin sync
     # Or pin production to a specific release tag:
     uv run python -m entry plugin sync --ref v0.2.7
     ```
   - Optional workspace customization in `~/Documents/QuantPrivate/config.toml`: `[paths]` supports custom relative paths for the 6 logical subdirectories (`factors`, `strategies`, `data`, `runs`, `accounts`, `reports`) with zero-broken-link relative navigation, and `[report]` supports `daily_layout = "by_date"`, `filename_style = "readable"`, and `hide_technical_ids = true` (all backward-compatible by default).
   - Treat the local production plugin runtime (`~/.gemini/local-plugins/quant-local` or `QUANT_LOCAL_RUNTIME_DIR`) as strictly read-only: never edit or commit engine code inside it; always push upstream first and pull one-way via `plugin sync`.
   - All paths resolve dynamically via CLI flags or environment variables (`QUANT_PLUGIN_HOST_HOME`, `QUANT_LOCAL_RUNTIME_DIR`, `QUANT_LOCAL_PLUGIN_DIR`, `QUANT_UV_EXE`) without hardcoded user paths.
   - Note: keep only one active `"quant-local"` MCP entry (either in global `mcp_config.json` or inside the plugin's `mcp_config.json`) to avoid global server-name collisions.
