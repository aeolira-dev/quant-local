# Quant Local Plugin (A-Share)

Open-source Antigravity plugin bundle for **Quant Local** — a decoupled local A-share quantitative research kernel with 28 standardized datasets, explainable Python strategies, two-stage (`post_close` -> `pre_trade`) execution planning, unbiased PIT backtests, and integer-cent T+1 paper simulation.

## What Is Included

- `plugin.json`: Antigravity plugin manifest (`quant-local`).
- `skills/quant-local/SKILL.md`: Agent skill covering all 29 MCP tools and 28 A-share datasets.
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
4. Wire the MCP server:
   - Copy `mcp_config.example.json` to `mcp_config.json` (or add the `quant-local` block to `~/.gemini/config/mcp_config.json`), replacing `<path-to-quant-local-repo>` with your local checkout path (or omitting `--directory` when running directly from the repo root).
   - Note: keep only one active `"quant-local"` MCP entry (either in global `mcp_config.json` or inside the plugin's `mcp_config.json`) to avoid global server-name collisions.
