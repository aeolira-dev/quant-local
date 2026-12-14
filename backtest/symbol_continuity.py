"""A 股 1:1 更名换码连续性映射与财报追溯重述冷却期检测（模块顶层纯标准库，polars 仅在函数体内惰性导入）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Any, Sequence

from core.market import normalize_symbol
from data.fields import parse_iso_date
from ledger.account import AccountState, PositionState

RESTATEMENT_CORE_METRICS: tuple[str, ...] = (
    "deducted_profit_ttm",
    "net_profit_attr_p_ttm",
    "revenue_ttm",
    "ocf_ttm",
    "equity_attr_p",
)


@dataclass(frozen=True)
class SymbolMigrationRule:
    """官方核实 1:1 A 股更名换码规则（生效日起旧代码停用、新代码承接全部权益）。"""

    old_symbol: str
    new_symbol: str
    effective_date: str
    note: str = ""

    def __post_init__(self) -> None:
        old_norm = normalize_symbol(self.old_symbol)
        new_norm = normalize_symbol(self.new_symbol)
        if old_norm == new_norm:
            raise ValueError(f"SymbolMigrationRule.old_symbol 与 new_symbol 不能相同: {old_norm!r}")
        eff_iso = parse_iso_date(self.effective_date, "effective_date").isoformat()
        object.__setattr__(self, "old_symbol", old_norm)
        object.__setattr__(self, "new_symbol", new_norm)
        object.__setattr__(self, "effective_date", eff_iso)

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "old_symbol": self.old_symbol,
            "new_symbol": self.new_symbol,
            "effective_date": self.effective_date,
            "note": self.note,
        }


VERIFIED_SYMBOL_MIGRATIONS: tuple[SymbolMigrationRule, ...] = (
    SymbolMigrationRule("000022.SZ", "001872.SZ", "2018-12-26", "深赤湾A更名招商港口1:1换码"),
    SymbolMigrationRule("000043.SZ", "001914.SZ", "2019-12-16", "中航善达更名招商积余1:1换码"),
    SymbolMigrationRule("300114.SZ", "302132.SZ", "2025-02-17", "中航电测更名中航成飞1:1换码"),
)


def resolve_symbol_migrations(
    settings: Any | None = None,
    *,
    extra_rules: Sequence[SymbolMigrationRule] = (),
) -> tuple[SymbolMigrationRule, ...]:
    """合并内置官方核实换码表与可选 config.toml [[backtest.symbol_migrations]] 自定义 1:1 换码规则。"""
    merged: dict[tuple[str, str, str], SymbolMigrationRule] = {
        (r.old_symbol, r.new_symbol, r.effective_date): r for r in VERIFIED_SYMBOL_MIGRATIONS
    }
    if settings is not None and hasattr(settings, "config") and isinstance(settings.config, dict):
        bt_sec = settings.config.get("backtest")
        if isinstance(bt_sec, dict):
            raw_list = bt_sec.get("symbol_migrations")
            if raw_list is not None:
                if not isinstance(raw_list, list):
                    raise ValueError("[backtest].symbol_migrations 必须为表数组")
                for idx, item in enumerate(raw_list):
                    if not isinstance(item, dict):
                        raise ValueError(f"[backtest].symbol_migrations[{idx}] 必须为表对象")
                    old_s = item.get("old_symbol")
                    new_s = item.get("new_symbol")
                    eff_d = item.get("effective_date")
                    if not (isinstance(old_s, str) and isinstance(new_s, str) and isinstance(eff_d, (str, date))):
                        raise ValueError(
                            f"[backtest].symbol_migrations[{idx}] 须包含 old_symbol, new_symbol, effective_date"
                        )
                    rule = SymbolMigrationRule(
                        old_symbol=old_s,
                        new_symbol=new_s,
                        effective_date=eff_d.isoformat() if isinstance(eff_d, date) else eff_d,
                        note=str(item.get("note") or "").strip(),
                    )
                    merged[(rule.old_symbol, rule.new_symbol, rule.effective_date)] = rule
    for rule in extra_rules:
        merged[(rule.old_symbol, rule.new_symbol, rule.effective_date)] = rule
    ordered = sorted(merged.values(), key=lambda r: (r.effective_date, r.old_symbol, r.new_symbol))
    return tuple(ordered)


def active_symbol_migrations(
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    rules: Sequence[SymbolMigrationRule] = VERIFIED_SYMBOL_MIGRATIONS,
) -> list[SymbolMigrationRule]:
    """筛选生效日期落在 `[start_date, end_date]`（含端点）内的换码规则，按生效日期升序返回。"""
    start_iso: str | None = None
    if start_date is not None and str(start_date).strip():
        start_iso = parse_iso_date(start_date, "start_date").isoformat()
    end_iso: str | None = None
    if end_date is not None and str(end_date).strip():
        end_iso = parse_iso_date(end_date, "end_date").isoformat()

    matched: list[SymbolMigrationRule] = []
    for rule in rules:
        if start_iso is not None and rule.effective_date < start_iso:
            continue
        if end_iso is not None and rule.effective_date > end_iso:
            continue
        matched.append(rule)
    matched.sort(key=lambda r: (r.effective_date, r.old_symbol, r.new_symbol))
    return matched


def migrate_account_position(
    state: AccountState,
    rule: SymbolMigrationRule,
    *,
    peak_prices: dict[str, float] | None = None,
    pending_sells: dict[str, str] | None = None,
) -> tuple[AccountState, dict[str, Any] | None, dict[str, float], dict[str, str]]:
    """纯函数确定性执行 1:1 换码迁仓（0 费用、0 换手、0 已实现盈亏、整数分严格守恒）。

    若当前持有 `rule.old_symbol`（`total_shares > 0`），则将其持仓完整迁移至 `rule.new_symbol`，
    同步迁移 `peak_prices` 与 `pending_sells` 条目，并返回可审计的迁移记录字典；
    若未持有则原样返回 `(state, None, copy_peaks, copy_pending)`。
    """
    new_peaks: dict[str, float] = dict(peak_prices) if peak_prices is not None else {}
    new_pending: dict[str, str] = dict(pending_sells) if pending_sells is not None else {}

    old_pos = state.positions.get(rule.old_symbol)
    if old_pos is None or old_pos.total_shares <= 0:
        return state, None, new_peaks, new_pending

    new_positions = dict(state.positions)
    del new_positions[rule.old_symbol]

    existing_new = new_positions.get(rule.new_symbol)
    if existing_new is not None and existing_new.total_shares > 0:
        migrated_pos = PositionState(
            symbol=rule.new_symbol,
            total_shares=existing_new.total_shares + old_pos.total_shares,
            sellable_shares=existing_new.sellable_shares + old_pos.sellable_shares,
            locked_today_shares=existing_new.locked_today_shares + old_pos.locked_today_shares,
            cost_basis_cents=existing_new.cost_basis_cents + old_pos.cost_basis_cents,
            first_buy_day=min(existing_new.first_buy_day, old_pos.first_buy_day),
            last_buy_day=max(existing_new.last_buy_day, old_pos.last_buy_day),
        )
    else:
        migrated_pos = PositionState(
            symbol=rule.new_symbol,
            total_shares=old_pos.total_shares,
            sellable_shares=old_pos.sellable_shares,
            locked_today_shares=old_pos.locked_today_shares,
            cost_basis_cents=old_pos.cost_basis_cents,
            first_buy_day=old_pos.first_buy_day,
            last_buy_day=old_pos.last_buy_day,
        )
    new_positions[rule.new_symbol] = migrated_pos

    new_state = AccountState(
        account_id=state.account_id,
        strategy_id=state.strategy_id,
        strategy_version=state.strategy_version,
        initial_cash_cents=state.initial_cash_cents,
        cash_cents=state.cash_cents,
        realized_pnl_cents=state.realized_pnl_cents,
        fees=state.fees,
        last_trading_day=state.last_trading_day,
        positions=new_positions,
        order_seq=state.order_seq,
    )

    old_peak: float | None = None
    if rule.old_symbol in new_peaks:
        old_peak = new_peaks.pop(rule.old_symbol)
        if rule.new_symbol in new_peaks:
            new_peaks[rule.new_symbol] = max(new_peaks[rule.new_symbol], old_peak)
        else:
            new_peaks[rule.new_symbol] = old_peak

    orig_pending_reason: str | None = None
    if rule.old_symbol in new_pending:
        orig_pending_reason = new_pending.pop(rule.old_symbol)
        if rule.new_symbol not in new_pending:
            new_pending[rule.new_symbol] = orig_pending_reason

    record: dict[str, Any] = {
        "event_type": "symbol_migration",
        "old_symbol": rule.old_symbol,
        "new_symbol": rule.new_symbol,
        "symbol": rule.new_symbol,
        "effective_date": rule.effective_date,
        "shares": old_pos.total_shares,
        "total_shares": old_pos.total_shares,
        "sellable_shares": old_pos.sellable_shares,
        "locked_today_shares": old_pos.locked_today_shares,
        "cost_basis_cents": old_pos.cost_basis_cents,
        "first_buy_day": old_pos.first_buy_day,
        "last_buy_day": old_pos.last_buy_day,
        "fee_cents": 0,
        "net_cash_delta_cents": 0,
        "realized_pnl_delta_cents": 0,
        "peak_price_migrated": old_peak is not None,
        "pending_sell_migrated": orig_pending_reason is not None,
        "note": rule.note or f"{rule.old_symbol} -> {rule.new_symbol} 1:1 换码迁仓",
    }
    return new_state, record, new_peaks, new_pending


def detect_financial_restatement_cooldowns(
    fin_events_df: Any,
    *,
    cooldown_days: int = 180,
    rel_tol: float = 1e-6,
) -> Any:
    """检测事件型财报表的会计追溯重述/更正并生成严格 PIT 买入冷却区间。

    规则：
    - 按 `(symbol, report_period)` 分组并按公告日升序排列；
    - 仅当后续公告将任意核心财务指标（`deducted_profit_ttm`、`net_profit_attr_p_ttm`、
      `revenue_ttm`、`ocf_ttm`、`equity_attr_p`）从非空有限原值修改为另一非空有限新值，
      且 `abs(new - old) / max(abs(old), 1.0) > rel_tol` 时判定为重述（首次由 null 补齐不误报）；
    - 严格零前视偏差：冷却期绝不在重述公告前生效，恒满足 `cooldown_start > restatement_ann_date`，
      `cooldown_end = restatement_ann_date + cooldown_days`。
    """
    import polars as pl

    out_schema = {
        "symbol": pl.String,
        "report_period": pl.String,
        "orig_ann_date": pl.String,
        "restatement_ann_date": pl.String,
        "cooldown_start": pl.String,
        "cooldown_end": pl.String,
    }

    if isinstance(rel_tol, bool) or not isinstance(rel_tol, (int, float)) or not math.isfinite(float(rel_tol)) or float(rel_tol) < 0:
        raise ValueError(f"rel_tol 必须为非负有限数值: {rel_tol!r}")
    tol = float(rel_tol)

    days_int = int(cooldown_days)
    if days_int <= 0 or fin_events_df is None or fin_events_df.height == 0:
        return pl.DataFrame(schema=out_schema)

    cols = set(fin_events_df.columns)
    if "symbol" not in cols or "report_period" not in cols:
        return pl.DataFrame(schema=out_schema)
    if "ann_date" not in cols and "public_date" not in cols:
        return pl.DataFrame(schema=out_schema)

    present_metrics = [m for m in RESTATEMENT_CORE_METRICS if m in cols]
    if not present_metrics:
        return pl.DataFrame(schema=out_schema)

    work = fin_events_df.filter(pl.col("symbol").is_not_null() & pl.col("report_period").is_not_null())
    if work.height == 0:
        return pl.DataFrame(schema=out_schema)

    if work.schema["symbol"] != pl.String:
        work = work.with_columns(pl.col("symbol").cast(pl.String))

    raw_syms = work["symbol"].unique().to_list()
    sym_map: dict[str, str] = {}
    needs_map = False
    for rs in raw_syms:
        s_str = str(rs)
        if not s_str:
            needs_map = True
            continue
        try:
            ns = normalize_symbol(s_str)
        except ValueError:
            needs_map = True
            continue
        if ns != s_str:
            needs_map = True
        sym_map[s_str] = ns

    if needs_map:
        if not sym_map:
            return pl.DataFrame(schema=out_schema)
        work = work.with_columns(
            pl.col("symbol").replace_strict(sym_map, default=None, return_dtype=pl.String).alias("symbol")
        ).filter(pl.col("symbol").is_not_null())
        if work.height == 0:
            return pl.DataFrame(schema=out_schema)

    def _clean_date_str(col_name: str) -> Any:
        if col_name not in cols:
            return pl.lit(None, dtype=pl.String)
        dtype = work.schema[col_name]
        if dtype == pl.Date:
            return pl.col(col_name).dt.strftime("%Y-%m-%d")
        s = pl.col(col_name).cast(pl.String).str.strip_chars()
        return pl.when(s.is_not_null() & (s != "")).then(s).otherwise(None)

    select_exprs: list[Any] = [
        pl.col("symbol"),
        _clean_date_str("report_period").alias("report_period"),
        _clean_date_str("ann_date").alias("_raw_ann"),
        _clean_date_str("public_date").alias("_raw_pub"),
        _clean_date_str("effective_date").alias("_raw_eff"),
        *[pl.col(m).cast(pl.Float64).alias(m) for m in present_metrics],
    ]

    ev = (
        work.select(select_exprs)
        .filter(pl.col("report_period").is_not_null())
        .with_columns(pl.coalesce([pl.col("_raw_ann"), pl.col("_raw_pub")]).alias("_ann_iso"))
        .filter(pl.col("_ann_iso").is_not_null())
        # 仅保留存在多条公告记录的 (symbol, report_period)，单次公告绝不可能构成重述（大幅削减分组规模）
        .filter(pl.struct(["symbol", "report_period"]).is_duplicated())
    )
    if ev.height < 2:
        return pl.DataFrame(schema=out_schema)

    ev = (
        ev.with_columns(pl.coalesce([pl.col("_raw_pub"), pl.col("_ann_iso")]).alias("_pub_iso"))
        .with_columns(pl.max_horizontal([pl.col("_ann_iso"), pl.col("_pub_iso")]).alias("_min_ann"))
        .with_columns(
            pl.when(pl.col("_raw_eff").is_null() | (pl.col("_raw_eff") <= pl.col("_min_ann")))
            .then((pl.col("_min_ann").str.to_date("%Y-%m-%d") + pl.duration(days=1)).dt.strftime("%Y-%m-%d"))
            .otherwise(pl.col("_raw_eff"))
            .alias("_eff_iso")
        )
        .sort(["symbol", "report_period", "_min_ann", "_eff_iso"])
        .unique(subset=["symbol", "report_period", "_min_ann"], keep="last", maintain_order=True)
    )

    if ev.height < 2:
        return pl.DataFrame(schema=out_schema)

    group_keys = ["symbol", "report_period"]
    ev = ev.with_columns(
        pl.col("_min_ann").first().over(group_keys).alias("orig_ann_date"),
        *[
            pl.col(m).forward_fill().shift(1).over(group_keys).alias(f"_prev_{m}")
            for m in present_metrics
        ],
    )

    restated_conds: list[Any] = []
    for m in present_metrics:
        prev_col = pl.col(f"_prev_{m}")
        curr_col = pl.col(m)
        denom = pl.max_horizontal([prev_col.abs(), pl.lit(1.0)])
        restated_conds.append(
            prev_col.is_not_null()
            & prev_col.is_finite()
            & curr_col.is_not_null()
            & curr_col.is_finite()
            & (((curr_col - prev_col).abs() / denom) > tol)
        )

    restated = ev.filter(
        (pl.col("_min_ann") > pl.col("orig_ann_date")) & pl.any_horizontal(restated_conds)
    )
    if restated.height == 0:
        return pl.DataFrame(schema=out_schema)

    return (
        restated.select(
            [
                pl.col("symbol"),
                pl.col("report_period"),
                pl.col("orig_ann_date"),
                pl.col("_min_ann").alias("restatement_ann_date"),
                pl.col("_eff_iso").alias("cooldown_start"),
                (pl.col("_min_ann").str.to_date("%Y-%m-%d") + pl.duration(days=days_int))
                .dt.strftime("%Y-%m-%d")
                .alias("cooldown_end"),
            ]
        )
        .sort(["symbol", "cooldown_start", "report_period", "restatement_ann_date"])
    )


def exclude_financial_restatement_cooldown_rows(
    df: Any,
    cooldowns_df: Any,
    *,
    date_col: str = "trade_date",
) -> Any:
    """剔除处于财务追溯重述冷却区间 `[cooldown_start, cooldown_end]` 内的股票交易日行。"""
    if df is None or getattr(df, "height", 0) == 0 or cooldowns_df is None or getattr(cooldowns_df, "height", 0) == 0:
        return df
    if "symbol" not in df.columns or date_col not in df.columns:
        return df
    import polars as pl

    cd_slim = cooldowns_df.select(["symbol", "cooldown_start", "cooldown_end"])
    blocked = (
        df.select(["symbol", date_col])
        .unique()
        .join(cd_slim, on="symbol", how="inner")
        .filter((pl.col(date_col) >= pl.col("cooldown_start")) & (pl.col(date_col) <= pl.col("cooldown_end")))
        .select(["symbol", date_col])
        .unique()
    )
    if blocked.height == 0:
        return df
    return df.join(blocked, on=["symbol", date_col], how="anti")
