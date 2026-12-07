"""只读因子计算上下文与依赖预热执行引擎（纯标准库，仅通过 data.fetch 读取数据）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Callable, Iterable

from core.config import Settings
from core.market import SHANGHAI, normalize_symbol
from core.models import DataResult, FactorValue, Gap
from data import fetch as data_fetch
from data.fields import DATASETS, parse_iso_date
from factors.registry import FactorRegistry, discover_factors


class FactorExecutionError(Exception):
    """因子计算执行或输出契约校验失败。"""


class FactorContext:
    """向因子 compute(ctx, universe) 提供的只读防未来函数数据视图。"""

    def __init__(
        self,
        *,
        as_of_date: str,
        bars_by_symbol: dict[str, list[dict[str, Any]]],
        metrics_by_symbol: dict[str, dict[str, Any]],
        snapshot_by_symbol: dict[str, dict[str, Any]],
        datasets: dict[str, DataResult],
        computed_factors: dict[str, dict[str, FactorValue]],
        allowed_deps: frozenset[str],
        stock_moneyflow_by_symbol: dict[str, dict[str, Any]] | None = None,
        price_limits_by_symbol: dict[str, dict[str, Any]] | None = None,
        limit_pool_by_symbol: dict[str, dict[str, Any]] | None = None,
        financial_ttm_by_symbol: dict[str, dict[str, Any]] | None = None,
        shareholder_count_by_symbol: dict[str, dict[str, Any]] | None = None,
        top10_holders_by_symbol: dict[str, dict[str, Any]] | None = None,
        holder_trade_by_symbol: dict[str, dict[str, Any]] | None = None,
        equity_pledge_by_symbol: dict[str, dict[str, Any]] | None = None,
        share_float_by_symbol: dict[str, dict[str, Any]] | None = None,
        pit_rejected_by_dataset: dict[str, dict[str, str]] | None = None,
        metrics_history_by_symbol: dict[str, list[dict[str, Any]]] | None = None,
        metrics_window_days: tuple[str, ...] = (),
        readonly_views: bool = False,
    ) -> None:
        self.as_of_date = as_of_date
        self._readonly_views = bool(readonly_views)
        self._bars_by_symbol = bars_by_symbol
        self._metrics_by_symbol = metrics_by_symbol
        self._metrics_history_by_symbol = metrics_history_by_symbol or {}
        self._metrics_window_days = tuple(metrics_window_days)
        self._snapshot_by_symbol = snapshot_by_symbol
        self._stock_moneyflow_by_symbol = stock_moneyflow_by_symbol or {}
        self._price_limits_by_symbol = price_limits_by_symbol or {}
        self._limit_pool_by_symbol = limit_pool_by_symbol or {}
        self._financial_ttm_by_symbol = financial_ttm_by_symbol or {}
        self._shareholder_count_by_symbol = shareholder_count_by_symbol or {}
        self._top10_holders_by_symbol = top10_holders_by_symbol or {}
        self._holder_trade_by_symbol = holder_trade_by_symbol or {}
        self._equity_pledge_by_symbol = equity_pledge_by_symbol or {}
        self._share_float_by_symbol = share_float_by_symbol or {}
        self._pit_rejected_by_dataset = pit_rejected_by_dataset or {}
        self._datasets = datasets
        self._computed_factors = computed_factors
        self._allowed_deps = allowed_deps

    def bars(self, symbol: str) -> list[dict[str, Any]]:
        """返回标的不晚于 as_of_date 的升序日线列表副本。"""
        if self._readonly_views:
            rows = self._bars_by_symbol.get(symbol)
            if rows is None:
                rows = self._bars_by_symbol.get(normalize_symbol(symbol))
            return list(rows) if rows is not None else []
        sym = normalize_symbol(symbol)
        return [dict(row) for row in self._bars_by_symbol.get(sym, ())]

    def metrics(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日的日线指标行副本。"""
        if self._readonly_views:
            row = self._metrics_by_symbol.get(symbol)
            return row if row is not None else self._metrics_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._metrics_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def metrics_history(self, symbol: str) -> list[dict[str, Any]]:
        """返回标的不晚于 as_of_date 的升序多日 daily_metrics 列表副本。"""
        if self._readonly_views:
            rows = self._metrics_history_by_symbol.get(symbol)
            if rows:
                return list(rows)
            single = self._metrics_by_symbol.get(symbol)
            if single is not None:
                return [single]
            sym = normalize_symbol(symbol)
            if sym != symbol:
                rows = self._metrics_history_by_symbol.get(sym)
                if rows:
                    return list(rows)
                single = self._metrics_by_symbol.get(sym)
                if single is not None:
                    return [single]
            return []
        sym = normalize_symbol(symbol)
        rows = self._metrics_history_by_symbol.get(sym)
        if rows:
            return [dict(r) for r in rows]
        single = self._metrics_by_symbol.get(sym)
        return [dict(single)] if single is not None else []

    def metrics_window(self, symbol: str) -> list[dict[str, Any]]:
        """`metrics_history(symbol)` 的语义别名，返回近 N 个交易日的升序日线指标窗口。"""
        return self.metrics_history(symbol)

    @property
    def metrics_window_days(self) -> tuple[str, ...]:
        """返回引擎为多日 daily_metrics 窗口拉取的交易日升序元组（含 as_of_date）。"""
        return self._metrics_window_days

    def snapshot(self, symbol: str) -> dict[str, Any] | None:
        """返回标的的全市场快照行副本。"""
        if self._readonly_views:
            row = self._snapshot_by_symbol.get(symbol)
            return row if row is not None else self._snapshot_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._snapshot_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def stock_moneyflow(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日的个股资金流行副本。"""
        if self._readonly_views:
            row = self._stock_moneyflow_by_symbol.get(symbol)
            return row if row is not None else self._stock_moneyflow_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._stock_moneyflow_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def price_limit(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日的涨跌停价格行副本。"""
        if self._readonly_views:
            row = self._price_limits_by_symbol.get(symbol)
            return row if row is not None else self._price_limits_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._price_limits_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def limit_pool(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日的涨跌停/炸板池记录副本。"""
        if self._readonly_views:
            row = self._limit_pool_by_symbol.get(symbol)
            return row if row is not None else self._limit_pool_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._limit_pool_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def financial_ttm(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日严格 PIT（公告日 < as_of_date）的财报 TTM 记录副本。"""
        if self._readonly_views:
            row = self._financial_ttm_by_symbol.get(symbol)
            return row if row is not None else self._financial_ttm_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._financial_ttm_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def shareholder_count(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日严格 PIT（公告日 < as_of_date）的股东户数记录副本。"""
        if self._readonly_views:
            row = self._shareholder_count_by_symbol.get(symbol)
            return row if row is not None else self._shareholder_count_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._shareholder_count_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def top10_holders(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日严格 PIT（公告日 < as_of_date）的前十大股东聚合记录副本。"""
        if self._readonly_views:
            row = self._top10_holders_by_symbol.get(symbol)
            return row if row is not None else self._top10_holders_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._top10_holders_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def holder_trade(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日严格 PIT（公告日 < as_of_date）的股东增减持聚合记录副本。"""
        if self._readonly_views:
            row = self._holder_trade_by_symbol.get(symbol)
            return row if row is not None else self._holder_trade_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._holder_trade_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def equity_pledge(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日严格 PIT（effective_date <= as_of_date）的股权质押记录副本。"""
        if self._readonly_views:
            row = self._equity_pledge_by_symbol.get(symbol)
            return row if row is not None else self._equity_pledge_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._equity_pledge_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def share_float(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在 as_of_date 当日严格 PIT（公告日 < as_of_date）的未来限售解禁聚合记录副本。"""
        if self._readonly_views:
            row = self._share_float_by_symbol.get(symbol)
            return row if row is not None else self._share_float_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._share_float_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def pit_rejected_reason(self, dataset: str, symbol: str) -> str | None:
        """若标的在指定数据集中的记录因 PIT 防未来函数校验被拦截，返回原因说明。"""
        bucket = self._pit_rejected_by_dataset.get(dataset)
        if self._readonly_views:
            if not bucket:
                return None
            reason = bucket.get(symbol)
            return reason if reason is not None else bucket.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        return bucket.get(sym) if bucket else None

    def valid_dataset_count(self, dataset: str) -> int:
        """返回指定数据集通过 PIT 校验后的有效标的数量。"""
        mapping = {
            "financial_ttm": self._financial_ttm_by_symbol,
            "shareholder_count": self._shareholder_count_by_symbol,
            "top10_holders": self._top10_holders_by_symbol,
            "holder_trade": self._holder_trade_by_symbol,
            "equity_pledge": self._equity_pledge_by_symbol,
            "share_float": self._share_float_by_symbol,
            "daily_metrics": self._metrics_by_symbol,
            "stock_moneyflow": self._stock_moneyflow_by_symbol,
            "price_limits": self._price_limits_by_symbol,
            "limit_pool": self._limit_pool_by_symbol,
        }.get(dataset)
        return len(mapping) if mapping is not None else 0

    def dataset_result(self, dataset: str) -> DataResult | None:
        """返回底层标准化数据结果对象（可用于读取 source / as_of / gaps）。"""
        return self._datasets.get(dataset)

    def factor(self, factor_id: str) -> dict[str, FactorValue]:
        """读取当前因子声明在 depends_on 中的前置因子计算结果。"""
        if factor_id not in self._allowed_deps:
            raise FactorExecutionError(f"因子未声明对 {factor_id!r} 的前置依赖")
        values = self._computed_factors.get(factor_id)
        if values is None:
            raise FactorExecutionError(f"前置因子 {factor_id!r} 尚未计算完成")
        return dict(values)


@dataclass
class FactorRunResult:
    """一次因子引擎执行结果快照。"""

    as_of_date: str
    requested_factors: list[str]
    order: list[str]
    warmup_days: int
    values: dict[str, dict[str, FactorValue]]
    datasets: dict[str, DataResult]
    gaps: list[Gap]
    bars_by_symbol: dict[str, list[dict[str, Any]]] | None = None


def _index_by_symbol(
    records: list[dict[str, Any]],
    *,
    as_of_iso: str | None = None,
    copy_row: bool = True,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in records:
        if as_of_iso is not None:
            td = row.get("trade_date")
            if td is not None and str(td) > as_of_iso:
                continue
        raw_sym = row.get("symbol")
        if not raw_sym:
            continue
        try:
            sym = normalize_symbol(str(raw_sym))
        except ValueError:
            continue
        indexed[sym] = dict(row) if copy_row else row
    return indexed


def _filter_pit_records(
    dataset_name: str,
    records: list[dict[str, Any]],
    as_of_iso: str,
    *,
    copy_row: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """对 PIT 数据集执行防未来函数校验并返回 `(有效按标的映射, 被拦截标的及原因)`。"""
    valid: dict[str, dict[str, Any]] = {}
    rejected: dict[str, str] = {}

    for row in records:
        raw_sym = row.get("symbol")
        if not raw_sym:
            continue
        try:
            sym = normalize_symbol(str(raw_sym))
        except ValueError:
            continue

        td = row.get("trade_date")
        if td is not None and str(td) > as_of_iso:
            rejected[sym] = f"{dataset_name} 业务日期({td})晚于交易日 {as_of_iso}"
            continue

        if dataset_name == "equity_pledge":
            eff = row.get("effective_date")
            if not eff or str(eff) > as_of_iso:
                rejected[sym] = f"股权质押周报生效日({eff})晚于交易日 {as_of_iso}，按保守滞后规则拦截"
                continue
        elif dataset_name in ("holder_trade", "share_float"):
            ann = row.get("ann_date")
            latest_ann = row.get("latest_ann_date")
            ann_dates = [str(d) for d in (ann, latest_ann) if d is not None and str(d).strip()]
            if not ann_dates or any(d >= as_of_iso for d in ann_dates):
                shown = latest_ann if latest_ann is not None else ann
                rejected[sym] = f"{dataset_name} 公告日({shown})未早于交易日 {as_of_iso}，按 PIT 规则拦截"
                continue
        else:
            ann = row.get("ann_date")
            if not ann or str(ann) >= as_of_iso:
                rejected[sym] = f"{dataset_name} 公告日({ann})未早于交易日 {as_of_iso}，按 PIT 规则拦截"
                continue

        valid[sym] = dict(row) if copy_row else row
        rejected.pop(sym, None)

    return valid, rejected


def _recent_metrics_trading_days(
    fetch_fn: Callable[..., DataResult],
    settings: Settings | None,
    as_of_d: date,
    count: int,
) -> list[str]:
    """获取截至 as_of_d（含）的最近 count 个交易日升序列表；日历不可用时回退工作日序列。"""
    as_of_iso = as_of_d.isoformat()
    if count <= 1:
        return [as_of_iso]
    start_iso = (as_of_d - timedelta(days=count * 3 + 25)).isoformat()
    try:
        cal_res = fetch_fn("trade_calendar", settings, start=start_iso, end=as_of_iso)
        days = sorted(
            {
                str(r["trade_date"])
                for r in cal_res.records
                if r.get("trade_date") and str(r["trade_date"]) <= as_of_iso
            }
        )
        if days:
            if days[-1] != as_of_iso:
                days.append(as_of_iso)
            return days[-count:]
    except Exception:
        pass

    fallback: list[str] = []
    cur = as_of_d
    while len(fallback) < count:
        if cur.weekday() < 5 or cur == as_of_d:
            fallback.append(cur.isoformat())
        cur -= timedelta(days=1)
    fallback.reverse()
    return fallback


def compute_factors(
    factor_ids: Iterable[str],
    universe: Iterable[str],
    as_of_date: str | date,
    settings: Settings | None = None,
    *,
    registry: FactorRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    precomputed_factors: dict[str, dict[str, FactorValue]] | None = None,
) -> FactorRunResult:
    """解析因子依赖与预热窗口，拉取数据并按拓扑序计算全部因子值。"""
    req_factors = list(dict.fromkeys(str(fid) for fid in factor_ids))
    if not req_factors:
        raise ValueError("factor_ids 不能为空")

    raw_universe = list(universe)
    if not raw_universe:
        raise ValueError("universe 不能为空")
    norm_universe = list(dict.fromkeys(normalize_symbol(s) for s in raw_universe))

    as_of_d = parse_iso_date(as_of_date, "as_of_date")
    as_of_iso = as_of_d.isoformat()

    if fetcher is None and settings is None:
        raise ValueError("未提供 fetcher 时必须传入 settings")

    reg = registry if registry is not None else discover_factors(settings)
    order = reg.calculation_order(req_factors)
    total_warmup = reg.warmup_days(req_factors)
    req_data = reg.required_data(req_factors)

    fetch_fn = fetcher or data_fetch
    readonly_views = getattr(fetch_fn, "readonly_backtest_views", False) is True
    grouped_bars_fn = getattr(fetch_fn, "grouped_bars_readonly", None) if readonly_views else None
    datasets_map: dict[str, DataResult] = {}
    all_gaps: list[Gap] = []

    bars_by_symbol: dict[str, list[dict[str, Any]]] = {}
    metrics_by_symbol: dict[str, dict[str, Any]] = {}
    metrics_history_by_symbol: dict[str, list[dict[str, Any]]] = {}
    metrics_window_days: tuple[str, ...] = ()
    snapshot_by_symbol: dict[str, dict[str, Any]] = {}
    stock_moneyflow_by_symbol: dict[str, dict[str, Any]] = {}
    price_limits_by_symbol: dict[str, dict[str, Any]] = {}
    limit_pool_by_symbol: dict[str, dict[str, Any]] = {}
    financial_ttm_by_symbol: dict[str, dict[str, Any]] = {}
    shareholder_count_by_symbol: dict[str, dict[str, Any]] = {}
    top10_holders_by_symbol: dict[str, dict[str, Any]] = {}
    holder_trade_by_symbol: dict[str, dict[str, Any]] = {}
    equity_pledge_by_symbol: dict[str, dict[str, Any]] = {}
    share_float_by_symbol: dict[str, dict[str, Any]] = {}
    pit_rejected_by_dataset: dict[str, dict[str, str]] = {}

    copy_row = not readonly_views
    pending_factors = [
        fid
        for fid in order
        if precomputed_factors is None or fid not in precomputed_factors
    ]
    if len(pending_factors) == len(order):
        pending_req_data = req_data
    else:
        pending_collected: dict[str, set[str]] = {}
        for fid in pending_factors:
            f_spec = reg.require(fid)
            for ds in f_spec.required_datasets:
                bucket = pending_collected.setdefault(ds, set())
                ds_fields = DATASETS[ds]["fields"]
                for fld in f_spec.required_fields:
                    if fld in ds_fields:
                        bucket.add(fld)
        pending_req_data = {ds: tuple(sorted(fields)) for ds, fields in pending_collected.items()}

    metrics_warmup = max(
        (
            reg.require(fid).warmup_days
            for fid in pending_factors
            if "daily_metrics" in reg.require(fid).required_datasets
        ),
        default=1,
    )

    for dataset_name in sorted(pending_req_data):
        req_fields = pending_req_data[dataset_name]
        if dataset_name == "daily_bars":
            start_d = as_of_d - timedelta(days=total_warmup * 2 + 20)
            if callable(grouped_bars_fn):
                bars_by_symbol, res = grouped_bars_fn(
                    norm_universe,
                    start_d.isoformat(),
                    as_of_iso,
                    required_fields=req_fields,
                )
                datasets_map["daily_bars"] = res
                all_gaps.extend(res.gaps)
                continue
            query_kwargs: dict[str, Any] = {
                "start": start_d.isoformat(),
                "end": as_of_iso,
            }
            if len(norm_universe) == 1:
                query_kwargs["symbol"] = norm_universe[0]
            else:
                query_kwargs["symbols"] = list(norm_universe)
            res = fetch_fn("daily_bars", settings, required_fields=req_fields, **query_kwargs)
            datasets_map["daily_bars"] = res
            all_gaps.extend(res.gaps)
            for row in res.records:
                bar_date = str(row.get("trade_date") or "")
                if not bar_date or bar_date > as_of_iso:
                    continue
                raw_sym = row.get("symbol")
                if not raw_sym:
                    continue
                try:
                    sym = normalize_symbol(str(raw_sym))
                except ValueError:
                    continue
                bars_by_symbol.setdefault(sym, []).append(dict(row) if copy_row else row)
            for sym_bars in bars_by_symbol.values():
                sym_bars.sort(key=lambda item: str(item["trade_date"]))
        elif dataset_name == "daily_metrics":
            if metrics_warmup <= 1:
                res = fetch_fn("daily_metrics", settings, required_fields=req_fields, trade_date=as_of_iso)
                datasets_map["daily_metrics"] = res
                all_gaps.extend(res.gaps)
                metrics_by_symbol = _index_by_symbol(res.records, as_of_iso=as_of_iso, copy_row=copy_row)
                metrics_window_days = (as_of_iso,)
                for sym_k, row_v in metrics_by_symbol.items():
                    metrics_history_by_symbol[sym_k] = [row_v]
            else:
                win_days = _recent_metrics_trading_days(fetch_fn, settings, as_of_d, metrics_warmup)
                metrics_window_days = tuple(win_days)
                latest_res: DataResult | None = None
                for d_iso in win_days:
                    d_res = fetch_fn("daily_metrics", settings, required_fields=req_fields, trade_date=d_iso)
                    if d_iso == as_of_iso:
                        latest_res = d_res
                    all_gaps.extend(d_res.gaps)
                    day_indexed = _index_by_symbol(d_res.records, as_of_iso=d_iso, copy_row=copy_row)
                    if d_iso == as_of_iso:
                        metrics_by_symbol = day_indexed
                    for sym_k, row_v in day_indexed.items():
                        if "trade_date" not in row_v:
                            if readonly_views:
                                row_v = {**row_v, "trade_date": d_iso}
                            else:
                                row_v["trade_date"] = d_iso
                        metrics_history_by_symbol.setdefault(sym_k, []).append(row_v)
                for sym_rows in metrics_history_by_symbol.values():
                    sym_rows.sort(key=lambda item: str(item.get("trade_date") or ""))
                if latest_res is not None:
                    datasets_map["daily_metrics"] = latest_res
        elif dataset_name == "stock_moneyflow":
            res = fetch_fn("stock_moneyflow", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["stock_moneyflow"] = res
            all_gaps.extend(res.gaps)
            stock_moneyflow_by_symbol = _index_by_symbol(res.records, as_of_iso=as_of_iso, copy_row=copy_row)
        elif dataset_name == "price_limits":
            res = fetch_fn("price_limits", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["price_limits"] = res
            all_gaps.extend(res.gaps)
            price_limits_by_symbol = _index_by_symbol(res.records, as_of_iso=as_of_iso, copy_row=copy_row)
        elif dataset_name == "limit_pool":
            res = fetch_fn("limit_pool", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["limit_pool"] = res
            all_gaps.extend(res.gaps)
            limit_pool_by_symbol = _index_by_symbol(res.records, as_of_iso=as_of_iso, copy_row=copy_row)
        elif dataset_name == "financial_ttm":
            res = fetch_fn("financial_ttm", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["financial_ttm"] = res
            all_gaps.extend(res.gaps)
            financial_ttm_by_symbol, rej = _filter_pit_records(
                "financial_ttm", res.records, as_of_iso, copy_row=copy_row
            )
            pit_rejected_by_dataset["financial_ttm"] = rej
        elif dataset_name == "shareholder_count":
            res = fetch_fn("shareholder_count", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["shareholder_count"] = res
            all_gaps.extend(res.gaps)
            shareholder_count_by_symbol, rej = _filter_pit_records(
                "shareholder_count", res.records, as_of_iso, copy_row=copy_row
            )
            pit_rejected_by_dataset["shareholder_count"] = rej
        elif dataset_name == "top10_holders":
            res = fetch_fn("top10_holders", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["top10_holders"] = res
            all_gaps.extend(res.gaps)
            top10_holders_by_symbol, rej = _filter_pit_records(
                "top10_holders", res.records, as_of_iso, copy_row=copy_row
            )
            pit_rejected_by_dataset["top10_holders"] = rej
        elif dataset_name == "holder_trade":
            res = fetch_fn("holder_trade", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["holder_trade"] = res
            all_gaps.extend(res.gaps)
            holder_trade_by_symbol, rej = _filter_pit_records(
                "holder_trade", res.records, as_of_iso, copy_row=copy_row
            )
            pit_rejected_by_dataset["holder_trade"] = rej
        elif dataset_name == "equity_pledge":
            res = fetch_fn("equity_pledge", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["equity_pledge"] = res
            all_gaps.extend(res.gaps)
            equity_pledge_by_symbol, rej = _filter_pit_records(
                "equity_pledge", res.records, as_of_iso, copy_row=copy_row
            )
            pit_rejected_by_dataset["equity_pledge"] = rej
        elif dataset_name == "share_float":
            res = fetch_fn("share_float", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["share_float"] = res
            all_gaps.extend(res.gaps)
            share_float_by_symbol, rej = _filter_pit_records(
                "share_float", res.records, as_of_iso, copy_row=copy_row
            )
            pit_rejected_by_dataset["share_float"] = rej
        elif dataset_name == "market_snapshot":
            res = fetch_fn("market_snapshot", settings, required_fields=req_fields)
            datasets_map["market_snapshot"] = res
            all_gaps.extend(res.gaps)
            snapshot_by_symbol = _index_by_symbol(res.records, copy_row=copy_row)
        else:
            res = fetch_fn(dataset_name, settings, required_fields=req_fields)
            datasets_map[dataset_name] = res
            all_gaps.extend(res.gaps)

    computed_values: dict[str, dict[str, FactorValue]] = {}
    as_of_close_dt = datetime.combine(as_of_d, time(15, 0), tzinfo=SHANGHAI)
    for fid in order:
        spec = reg.require(fid)
        if precomputed_factors is not None and fid in precomputed_factors:
            pre_map = precomputed_factors[fid]
            if len(pre_map) == len(norm_universe) and all(sym in pre_map for sym in norm_universe):
                computed_values[fid] = pre_map
            else:
                pre_src: str | None = None
                for sample_fv in pre_map.values():
                    if sample_fv.source is not None:
                        pre_src = sample_fv.source
                        break
                if pre_src is None:
                    for ds in spec.required_datasets:
                        ds_res = datasets_map.get(ds)
                        if ds_res is not None and ds_res.source is not None:
                            pre_src = ds_res.source
                            break
                if pre_src is None and readonly_views:
                    pre_src = "backtest_pit"
                missing_msg = (
                    "缺少或不足有效日线行情"
                    if "daily_bars" in spec.required_datasets
                    else "缺少或不足有效因子输入数据"
                )
                missing_fv = FactorValue(
                    value=None,
                    unit=spec.unit,
                    as_of=as_of_close_dt,
                    source=pre_src,
                    missing_reason=missing_msg,
                )
                computed_values[fid] = {sym: pre_map.get(sym, missing_fv) for sym in norm_universe}
            continue
        ctx = FactorContext(
            as_of_date=as_of_iso,
            bars_by_symbol=bars_by_symbol,
            metrics_by_symbol=metrics_by_symbol,
            metrics_history_by_symbol=metrics_history_by_symbol,
            metrics_window_days=metrics_window_days,
            snapshot_by_symbol=snapshot_by_symbol,
            stock_moneyflow_by_symbol=stock_moneyflow_by_symbol,
            price_limits_by_symbol=price_limits_by_symbol,
            limit_pool_by_symbol=limit_pool_by_symbol,
            financial_ttm_by_symbol=financial_ttm_by_symbol,
            shareholder_count_by_symbol=shareholder_count_by_symbol,
            top10_holders_by_symbol=top10_holders_by_symbol,
            holder_trade_by_symbol=holder_trade_by_symbol,
            equity_pledge_by_symbol=equity_pledge_by_symbol,
            share_float_by_symbol=share_float_by_symbol,
            pit_rejected_by_dataset=pit_rejected_by_dataset,
            datasets=datasets_map,
            computed_factors=computed_values,
            allowed_deps=frozenset(spec.depends_on),
            readonly_views=readonly_views,
        )
        raw_out = spec.compute(ctx, list(norm_universe))
        if not isinstance(raw_out, dict):
            raise FactorExecutionError(f"因子 {spec.id} 返回值必须为 dict，收到 {type(raw_out).__name__}")

        checked: dict[str, FactorValue] = {}
        for sym in norm_universe:
            if sym not in raw_out:
                checked[sym] = FactorValue(
                    value=None,
                    unit=spec.unit,
                    missing_reason=f"因子 {spec.id} 未返回该标的结果",
                )
                continue
            fv = raw_out[sym]
            if not isinstance(fv, FactorValue):
                raise FactorExecutionError(
                    f"因子 {spec.id} 对 {sym} 返回值必须为 FactorValue，收到 {type(fv).__name__}"
                )
            if fv.unit != spec.unit:
                raise FactorExecutionError(
                    f"因子 {spec.id} 对 {sym} 返回单位 {fv.unit!r} 与声明 {spec.unit!r} 不一致"
                )
            checked[sym] = fv
        computed_values[fid] = checked

    return FactorRunResult(
        as_of_date=as_of_iso,
        requested_factors=req_factors,
        order=order,
        warmup_days=total_warmup,
        values=computed_values,
        datasets=datasets_map,
        gaps=all_gaps,
        bars_by_symbol=bars_by_symbol if "daily_bars" in datasets_map else None,
    )
