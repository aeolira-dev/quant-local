"""两段式策略运行器与只读策略上下文（纯标准库，严禁导入 polars 或写账本）。"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from typing import Any, Callable, Iterable

from core.config import Settings
from core.market import SHANGHAI, normalize_symbol
from core.models import (
    DataResult,
    ExitAdvice,
    FactorValue,
    Gap,
    PlanResult,
    PositionInput,
    TextEvidence,
)
from data import fetch as data_fetch, fetch_market_context
from data.fields import normalize_board_code, parse_iso_date
from factors import FactorRegistry, compute_factors
from strategies.registry import StrategyRegistry, StrategySpec, discover_strategies


class StrategyExecutionError(Exception):
    """策略执行或输出契约校验失败。"""


class StrategyContext:
    """向策略钩子暴露的只读行情/因子/板块/证据上下文。"""

    def __init__(
        self,
        *,
        as_of_date: str,
        stage: str,
        strategy_id: str,
        strategy_version: str,
        strategy_sha256: str | None,
        uses_ai_evidence: bool,
        stock_list_rows: list[dict[str, Any]],
        stock_by_symbol: dict[str, dict[str, Any]],
        bars_by_symbol: dict[str, list[dict[str, Any]]],
        quote_by_symbol: dict[str, dict[str, Any]],
        snapshot_by_symbol: dict[str, dict[str, Any]],
        metrics_by_symbol: dict[str, dict[str, Any]],
        factor_values: dict[str, dict[str, FactorValue]],
        datasets: dict[str, DataResult],
        gaps: list[Gap],
        ai_extractor: Callable[..., list[TextEvidence]] | None = None,
        concept_list_rows: list[dict[str, Any]] | None = None,
        board_bars_by_code: dict[str, list[dict[str, Any]]] | None = None,
        limit_pool_rows: list[dict[str, Any]] | None = None,
        limit_stats_row: dict[str, Any] | None = None,
        price_limits_by_symbol: dict[str, dict[str, Any]] | None = None,
        stock_moneyflow_by_symbol: dict[str, dict[str, Any]] | None = None,
        board_moneyflow_rows: list[dict[str, Any]] | None = None,
        auction_by_symbol: dict[str, dict[str, Any]] | None = None,
        financial_ttm_by_symbol: dict[str, dict[str, Any]] | None = None,
        shareholder_count_by_symbol: dict[str, dict[str, Any]] | None = None,
        top10_holders_by_symbol: dict[str, dict[str, Any]] | None = None,
        holder_trade_by_symbol: dict[str, dict[str, Any]] | None = None,
        equity_pledge_by_symbol: dict[str, dict[str, Any]] | None = None,
        share_float_by_symbol: dict[str, dict[str, Any]] | None = None,
        sw_industry_by_symbol: dict[str, dict[str, Any]] | None = None,
        declared_datasets: frozenset[str] | None = None,
        dataset_fields: dict[str, tuple[str, ...]] | None = None,
        scoped_fetcher: Callable[..., DataResult] | None = None,
        readonly_views: bool = False,
    ) -> None:
        self.as_of_date = as_of_date
        self._readonly_views = bool(readonly_views)
        self.stage = stage
        self.strategy_id = strategy_id
        self.strategy_version = strategy_version
        self.strategy_sha256 = strategy_sha256
        self.uses_ai_evidence = uses_ai_evidence
        self.ai_calls = 0
        self._stock_list_rows = stock_list_rows
        self._stock_by_symbol = stock_by_symbol
        self._bars_by_symbol = bars_by_symbol
        self._quote_by_symbol = quote_by_symbol
        self._snapshot_by_symbol = snapshot_by_symbol
        self._metrics_by_symbol = metrics_by_symbol
        self._factor_values = factor_values
        self._datasets = datasets
        self._gaps = list(gaps)
        self._extra_gaps: list[Gap] = []
        self._extra_gap_keys: set[tuple[str, str | None, str | None, str | None, str]] = {
            (g.code, g.source, g.field, g.symbol, g.message) for g in gaps
        }
        self._ai_extractor = ai_extractor
        self._concept_list_rows = list(concept_list_rows or ())
        self._board_bars_by_code = board_bars_by_code or {}
        self._limit_pool_rows = list(limit_pool_rows or ())
        self._limit_pool_by_sym: dict[str, dict[str, Any]] = {}
        for row in self._limit_pool_rows:
            raw_sym = row.get("symbol")
            if raw_sym:
                try:
                    self._limit_pool_by_sym[normalize_symbol(str(raw_sym))] = (
                        row if self._readonly_views else dict(row)
                    )
                except ValueError:
                    continue
        if limit_stats_row is not None:
            self._limit_stats_row = limit_stats_row if self._readonly_views else dict(limit_stats_row)
        else:
            self._limit_stats_row = None
        self._price_limits_by_symbol = price_limits_by_symbol or {}
        self._stock_moneyflow_by_symbol = stock_moneyflow_by_symbol or {}
        self._board_moneyflow_rows = list(board_moneyflow_rows or ())
        self._auction_by_symbol = auction_by_symbol or {}
        self._financial_ttm_by_symbol = financial_ttm_by_symbol or {}
        self._shareholder_count_by_symbol = shareholder_count_by_symbol or {}
        self._top10_holders_by_symbol = top10_holders_by_symbol or {}
        self._holder_trade_by_symbol = holder_trade_by_symbol or {}
        self._equity_pledge_by_symbol = equity_pledge_by_symbol or {}
        self._share_float_by_symbol = share_float_by_symbol or {}
        self._sw_industry_by_symbol = sw_industry_by_symbol or {}
        self._declared_datasets = declared_datasets if declared_datasets is not None else frozenset(datasets.keys())
        self._dataset_fields = dict(dataset_fields or {})
        self._scoped_fetcher = scoped_fetcher
        self._member_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        self._board_snap_cache: dict[str, dict[str, Any]] = {}
        self._index_bars_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}

    def _record_extra_gaps(self, new_gaps: Iterable[Gap]) -> None:
        for g in new_gaps:
            key = (g.code, g.source, g.field, g.symbol, g.message)
            if key not in self._extra_gap_keys:
                self._extra_gap_keys.add(key)
                self._extra_gaps.append(g)

    def stock_list(self) -> list[dict[str, Any]]:
        """返回股票基础列表行副本。"""
        if self._readonly_views:
            return list(self._stock_list_rows)
        return [dict(row) for row in self._stock_list_rows]

    def stock_name(self, symbol: str) -> str | None:
        """返回股票中文简称，缺少返回 None。"""
        sym = symbol if (self._readonly_views and symbol in self._stock_by_symbol) else normalize_symbol(symbol)
        row = self._stock_by_symbol.get(sym)
        if row and row.get("name"):
            return str(row["name"])
        snap = self._snapshot_by_symbol.get(sym)
        if snap and snap.get("name"):
            return str(snap["name"])
        qt = self._quote_by_symbol.get(sym)
        if qt and qt.get("name"):
            return str(qt["name"])
        auc = self._auction_by_symbol.get(sym)
        if auc and auc.get("name"):
            return str(auc["name"])
        lp = self._limit_pool_by_sym.get(sym)
        if lp and lp.get("name"):
            return str(lp["name"])
        return None

    def bars(self, symbol: str) -> list[dict[str, Any]]:
        """返回不晚于 as_of_date 的升序日线副本。"""
        if self._readonly_views:
            rows = self._bars_by_symbol.get(symbol)
            if rows is None:
                rows = self._bars_by_symbol.get(normalize_symbol(symbol))
            return list(rows) if rows is not None else []
        sym = normalize_symbol(symbol)
        return [dict(row) for row in self._bars_by_symbol.get(sym, ())]

    def latest_bar(self, symbol: str) -> dict[str, Any] | None:
        """返回截至 as_of_date 最新一根日线副本。"""
        if self._readonly_views:
            rows = self._bars_by_symbol.get(symbol)
            if rows is None:
                rows = self._bars_by_symbol.get(normalize_symbol(symbol))
            return rows[-1] if rows else None
        sym = normalize_symbol(symbol)
        rows = self._bars_by_symbol.get(sym)
        return dict(rows[-1]) if rows else None

    def quote(self, symbol: str) -> dict[str, Any] | None:
        """返回实时个股报价行副本。"""
        if self._readonly_views:
            row = self._quote_by_symbol.get(symbol)
            return row if row is not None else self._quote_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._quote_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def auction(self, symbol: str) -> dict[str, Any] | None:
        """返回集合竞价快照行副本（仅 confirm 阶段加载）。"""
        if self._readonly_views:
            row = self._auction_by_symbol.get(symbol)
            return row if row is not None else self._auction_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._auction_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def snapshot(self, symbol: str) -> dict[str, Any] | None:
        """返回全市场快照行副本。"""
        if self._readonly_views:
            row = self._snapshot_by_symbol.get(symbol)
            return row if row is not None else self._snapshot_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._snapshot_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def metrics(self, symbol: str) -> dict[str, Any] | None:
        """返回日线指标行副本。"""
        if self._readonly_views:
            row = self._metrics_by_symbol.get(symbol)
            return row if row is not None else self._metrics_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._metrics_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def concept_list(self) -> list[dict[str, Any]]:
        """返回概念板块目录行副本。"""
        if self._readonly_views:
            return list(self._concept_list_rows)
        return [dict(row) for row in self._concept_list_rows]

    def board_bars(self, board_code: str) -> list[dict[str, Any]]:
        """返回指定板块不晚于 as_of_date 的升序指数日线副本。"""
        code = normalize_board_code(board_code)
        if self._readonly_views:
            return list(self._board_bars_by_code.get(code, ()))
        return [dict(row) for row in self._board_bars_by_code.get(code, ())]

    def all_board_bars(self) -> dict[str, list[dict[str, Any]]]:
        """返回全部已加载板块的升序日线映射副本。"""
        if self._readonly_views:
            return {code: list(rows) for code, rows in self._board_bars_by_code.items()}
        return {code: [dict(r) for r in rows] for code, rows in self._board_bars_by_code.items()}

    def limit_pool(self, pool_type: str | None = None) -> list[dict[str, Any]]:
        """返回截止日涨跌停/炸板池记录副本，可按 pool_type 过滤。"""
        if self._readonly_views:
            if pool_type is None:
                return list(self._limit_pool_rows)
            return [row for row in self._limit_pool_rows if row.get("pool_type") == pool_type]
        if pool_type is None:
            return [dict(row) for row in self._limit_pool_rows]
        return [dict(row) for row in self._limit_pool_rows if row.get("pool_type") == pool_type]

    def limit_pool_entry(self, symbol: str) -> dict[str, Any] | None:
        """按标的返回截止日涨跌停/炸板池记录副本。"""
        if self._readonly_views:
            row = self._limit_pool_by_sym.get(symbol)
            return row if row is not None else self._limit_pool_by_sym.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._limit_pool_by_sym.get(sym)
        return dict(row) if row is not None else None

    def limit_stats(self) -> dict[str, Any] | None:
        """返回截止日涨停市场强度与连板统计副本。"""
        if self._readonly_views:
            return self._limit_stats_row
        return dict(self._limit_stats_row) if self._limit_stats_row is not None else None

    def price_limit(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日的涨跌停价格行副本。"""
        if self._readonly_views:
            row = self._price_limits_by_symbol.get(symbol)
            return row if row is not None else self._price_limits_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._price_limits_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def stock_moneyflow(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日的东财主力资金流行副本。"""
        if self._readonly_views:
            row = self._stock_moneyflow_by_symbol.get(symbol)
            return row if row is not None else self._stock_moneyflow_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._stock_moneyflow_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def board_moneyflow(self) -> list[dict[str, Any]]:
        """返回截止日板块资金流记录副本。"""
        if self._readonly_views:
            return list(self._board_moneyflow_rows)
        return [dict(row) for row in self._board_moneyflow_rows]

    def financial_ttm(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日严格 PIT（公告日 < as_of_date）的财报 TTM 记录副本。"""
        if self._readonly_views:
            row = self._financial_ttm_by_symbol.get(symbol)
            return row if row is not None else self._financial_ttm_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._financial_ttm_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def shareholder_count(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日严格 PIT（公告日 < as_of_date）的股东户数记录副本。"""
        if self._readonly_views:
            row = self._shareholder_count_by_symbol.get(symbol)
            return row if row is not None else self._shareholder_count_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._shareholder_count_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def top10_holders(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日严格 PIT（公告日 < as_of_date）的前十大股东聚合记录副本。"""
        if self._readonly_views:
            row = self._top10_holders_by_symbol.get(symbol)
            return row if row is not None else self._top10_holders_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._top10_holders_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def holder_trade(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日严格 PIT（公告日 < as_of_date）的股东增减持聚合记录副本。"""
        if self._readonly_views:
            row = self._holder_trade_by_symbol.get(symbol)
            return row if row is not None else self._holder_trade_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._holder_trade_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def equity_pledge(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日严格 PIT（effective_date <= as_of_date）的股权质押周报记录副本。"""
        if self._readonly_views:
            row = self._equity_pledge_by_symbol.get(symbol)
            return row if row is not None else self._equity_pledge_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._equity_pledge_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def share_float(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日严格 PIT（公告日 < as_of_date）的未来限售解禁聚合记录副本。"""
        if self._readonly_views:
            row = self._share_float_by_symbol.get(symbol)
            return row if row is not None else self._share_float_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._share_float_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def sw_industry(self, symbol: str) -> dict[str, Any] | None:
        """返回标的在截止日的申万一级行业记录副本（含 industry_code / industry_name）。"""
        if self._readonly_views:
            row = self._sw_industry_by_symbol.get(symbol)
            return row if row is not None else self._sw_industry_by_symbol.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        row = self._sw_industry_by_symbol.get(sym)
        return dict(row) if row is not None else None

    def sw_industry_name(self, symbol: str) -> str | None:
        """返回标的在截止日的申万一级行业名称；若无 sw_industry 则回退 stock_list.sw_industry_name。"""
        if self._readonly_views:
            row = self._sw_industry_by_symbol.get(symbol)
            if row is not None:
                if row.get("industry_name"):
                    return str(row["industry_name"])
                sl_row = self._stock_by_symbol.get(symbol)
                if sl_row and sl_row.get("sw_industry_name"):
                    return str(sl_row["sw_industry_name"])
                return None
            sl_row = self._stock_by_symbol.get(symbol)
            if sl_row is not None:
                if sl_row.get("sw_industry_name"):
                    return str(sl_row["sw_industry_name"])
                return None
            sym = normalize_symbol(symbol)
            if sym == symbol:
                return None
        else:
            sym = normalize_symbol(symbol)
        row = self._sw_industry_by_symbol.get(sym)
        if row and row.get("industry_name"):
            return str(row["industry_name"])
        sl_row = self._stock_by_symbol.get(sym)
        if sl_row and sl_row.get("sw_industry_name"):
            return str(sl_row["sw_industry_name"])
        return None

    def sw_industry_map(self) -> dict[str, str]:
        """返回全市场标的到申万一级行业名称的映射副本。"""
        out: dict[str, str] = {}
        for sym, sl_row in self._stock_by_symbol.items():
            raw = sl_row.get("sw_industry_name")
            if isinstance(raw, str) and raw.strip():
                out[sym] = raw.strip()
        for sym, row in self._sw_industry_by_symbol.items():
            raw = row.get("industry_name")
            if isinstance(raw, str) and raw.strip():
                out[sym] = raw.strip()
        return out

    def fetch_index_bars(self, index_code: str, *, lookback_bars: int = 80) -> list[dict[str, Any]]:
        """受控按需查询单只宽基/板块指数不晚于 as_of_date 的升序历史日线（带运行内缓存）。"""
        if "board_index_bars" not in self._declared_datasets:
            raise StrategyExecutionError("策略未在 META.datasets 中声明 'board_index_bars'")
        code = normalize_board_code(index_code)
        lb = max(5, int(lookback_bars))
        cache_key = (code, lb)
        if cache_key in self._index_bars_cache:
            return [dict(r) for r in self._index_bars_cache[cache_key]]
        if code in self._board_bars_by_code and len(self._board_bars_by_code[code]) >= lb:
            return [dict(r) for r in self._board_bars_by_code[code]]
        if self._scoped_fetcher is None:
            return [dict(r) for r in self._board_bars_by_code.get(code, ())]

        as_of_d = date.fromisoformat(self.as_of_date)
        start_iso = (as_of_d - timedelta(days=max(lb * 2 + 25, 45))).isoformat()
        res = self._scoped_fetcher(
            "board_index_bars",
            required_fields=self._dataset_fields.get("board_index_bars", ()),
            symbol=code,
            start=start_iso,
            end=self.as_of_date,
        )
        if "board_index_bars" not in self._datasets or (
            self._datasets["board_index_bars"].source is None and res.source is not None
        ):
            self._datasets["board_index_bars"] = res
        self._record_extra_gaps(res.gaps)
        rows = [
            dict(r)
            for r in res.records
            if r.get("trade_date") and str(r["trade_date"]) <= self.as_of_date
        ]
        rows.sort(key=lambda item: str(item["trade_date"]))
        self._index_bars_cache[cache_key] = rows
        return [dict(r) for r in rows]

    def fetch_concept_members(
        self,
        *,
        board_code: str | None = None,
        symbols: Iterable[str] | None = None,
        board_type: str | None = "concept",
    ) -> list[dict[str, Any]]:
        """受控按需查询少量主线板块成分股或少量股票所属板块（带运行内缓存与来源审计）。"""
        if "concept_members" not in self._declared_datasets:
            raise StrategyExecutionError("策略未在 META.datasets 中声明 'concept_members'")
        if self._scoped_fetcher is None:
            return []
        if (board_code is None) == (symbols is None):
            raise ValueError("fetch_concept_members 须二选一指定 board_code 或 symbols")

        req_fields = self._dataset_fields.get("concept_members", ())
        if board_code is not None:
            norm_bc = normalize_board_code(board_code)
            cache_key: tuple[Any, ...] = ("board", norm_bc)
            if cache_key in self._member_cache:
                return [dict(r) for r in self._member_cache[cache_key]]
            res = self._scoped_fetcher(
                "concept_members",
                required_fields=req_fields,
                board_code=norm_bc,
            )
        else:
            assert symbols is not None
            norm_syms = tuple(dict.fromkeys(normalize_symbol(s) for s in symbols))
            if not norm_syms:
                return []
            cache_key = ("symbols", norm_syms, board_type)
            if cache_key in self._member_cache:
                return [dict(r) for r in self._member_cache[cache_key]]
            kw: dict[str, Any] = {"symbols": list(norm_syms)}
            if board_type is not None:
                kw["board_type"] = board_type
            res = self._scoped_fetcher(
                "concept_members",
                required_fields=req_fields,
                **kw,
            )

        if "concept_members" not in self._datasets or (self._datasets["concept_members"].source is None and res.source is not None):
            self._datasets["concept_members"] = res
        self._record_extra_gaps(res.gaps)
        rows = [dict(r) for r in res.records]
        self._member_cache[cache_key] = rows
        return [dict(r) for r in rows]

    def fetch_board_index_snapshot(self, board_codes: Iterable[str]) -> dict[str, dict[str, Any]]:
        """受控查询主线板块实时指数快照（仅限 confirm/exit 阶段，防止盘后初选引入未来信息）。"""
        if self.stage == "draft":
            raise StrategyExecutionError("盘后初选阶段禁止读取实时板块指数快照")
        if "board_index_snapshot" not in self._declared_datasets:
            raise StrategyExecutionError("策略未在 META.datasets 中声明 'board_index_snapshot'")
        codes = list(dict.fromkeys(normalize_board_code(c) for c in board_codes))
        if not codes or self._scoped_fetcher is None:
            return {}
        missing = [c for c in codes if c not in self._board_snap_cache]
        if missing:
            res = self._scoped_fetcher(
                "board_index_snapshot",
                required_fields=self._dataset_fields.get("board_index_snapshot", ()),
                symbols=missing,
            )
            if "board_index_snapshot" not in self._datasets or (self._datasets["board_index_snapshot"].source is None and res.source is not None):
                self._datasets["board_index_snapshot"] = res
            self._record_extra_gaps(res.gaps)
            for row in res.records:
                raw_bc = row.get("board_code")
                if raw_bc:
                    try:
                        self._board_snap_cache[normalize_board_code(str(raw_bc))] = dict(row)
                    except ValueError:
                        continue
        return {c: dict(self._board_snap_cache[c]) for c in codes if c in self._board_snap_cache}

    def factor(self, factor_id: str, symbol: str) -> FactorValue | None:
        """读取指定因子在指定标的上的计算结果。"""
        fmap = self._factor_values.get(factor_id)
        if fmap is None:
            return None
        if self._readonly_views:
            fv = fmap.get(symbol)
            return fv if fv is not None else fmap.get(normalize_symbol(symbol))
        sym = normalize_symbol(symbol)
        return fmap.get(sym)

    def factor_map(self, factor_id: str) -> dict[str, FactorValue]:
        """读取指定因子全标的映射副本。"""
        return dict(self._factor_values.get(factor_id, {}))

    def dataset_result(self, dataset: str) -> DataResult | None:
        """返回底层标准化数据结果对象。"""
        return self._datasets.get(dataset)

    def data_sources(self) -> dict[str, str | None]:
        """返回各已拉取数据集实际采用的数据源名称。"""
        return {ds: res.source for ds, res in self._datasets.items()}

    def all_gaps(self) -> list[Gap]:
        """返回本次执行汇总的全部数据与能力缺口。"""
        return list(self._gaps) + list(self._extra_gaps)

    def extract_ai_evidence(
        self,
        query: str,
        texts: list[dict[str, Any]],
        *,
        symbol: str | None = None,
    ) -> list[TextEvidence]:
        """显式 AI 非结构化文本证据提取；纯代码策略调用立即报错。"""
        if not self.uses_ai_evidence:
            raise StrategyExecutionError("纯代码策略严禁调用 AI 证据提取")
        if self._ai_extractor is None:
            self._extra_gaps.append(
                Gap(
                    code="CAPABILITY_UNAVAILABLE",
                    message="策略需要 AI 证据提取，但未配置 AI 提取器",
                    source="ai_evidence",
                    symbol=normalize_symbol(symbol) if symbol else None,
                )
            )
            return []
        self.ai_calls += 1
        out = self._ai_extractor(query, texts, symbol=symbol)
        if not isinstance(out, list) or not all(isinstance(item, TextEvidence) for item in out):
            raise StrategyExecutionError("ai_extractor 必须返回 list[TextEvidence]")
        return list(out)


def _merge_params(spec: StrategySpec, param_overrides: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(spec.params)
    if param_overrides is None:
        return merged
    if not isinstance(param_overrides, dict):
        raise ValueError("param_overrides 必须为字典")
    unknown = sorted(set(param_overrides.keys()) - set(spec.params.keys()))
    if unknown:
        raise ValueError(f"策略 {spec.id} 不存在以下参数: {', '.join(unknown)}")
    merged.update(param_overrides)
    return merged


def _resolve_strategy(
    strategy_id: str,
    settings: Settings | None,
    strategy_registry: StrategyRegistry | None,
) -> StrategySpec:
    reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
    return reg.require(strategy_id)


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


def _filter_pit_by_symbol(
    dataset_name: str,
    records: list[dict[str, Any]],
    as_of_iso: str,
    *,
    copy_row: bool = True,
) -> dict[str, dict[str, Any]]:
    """对 PIT 数据集执行防未来函数校验并按证券代码建立只读索引。"""
    pit_rows: list[dict[str, Any]] = []
    for row in records:
        if dataset_name == "equity_pledge":
            eff = row.get("effective_date")
            if not eff or str(eff) > as_of_iso:
                continue
        elif dataset_name in ("holder_trade", "share_float"):
            ann = row.get("ann_date")
            latest_ann = row.get("latest_ann_date")
            ann_dates = [str(d) for d in (ann, latest_ann) if d is not None and str(d).strip()]
            if not ann_dates or any(d >= as_of_iso for d in ann_dates):
                continue
        else:
            ann = row.get("ann_date")
            if not ann or str(ann) >= as_of_iso:
                continue
        pit_rows.append(row)
    return _index_by_symbol(pit_rows, as_of_iso=as_of_iso, copy_row=copy_row)


def _group_bars(
    records: list[dict[str, Any]],
    as_of_iso: str,
    *,
    copy_row: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        td = str(row.get("trade_date") or "")
        if not td or td > as_of_iso:
            continue
        raw_sym = row.get("symbol")
        if not raw_sym:
            continue
        try:
            sym = normalize_symbol(str(raw_sym))
        except ValueError:
            continue
        grouped.setdefault(sym, []).append(dict(row) if copy_row else row)
    for bars in grouped.values():
        bars.sort(key=lambda item: str(item["trade_date"]))
    return grouped


def _group_board_bars(
    records: list[dict[str, Any]],
    as_of_iso: str,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        td = str(row.get("trade_date") or "")
        if not td or td > as_of_iso:
            continue
        raw_bc = row.get("board_code")
        if not raw_bc:
            continue
        try:
            bc = normalize_board_code(str(raw_bc))
        except ValueError:
            continue
        grouped.setdefault(bc, []).append(dict(row))
    for bars in grouped.values():
        bars.sort(key=lambda item: str(item["trade_date"]))
    return grouped


def _recent_trading_days(
    fetch_fn: Callable[..., DataResult],
    settings: Settings | None,
    as_of_d: date,
    count: int,
) -> list[str]:
    """获取截至 as_of_d（含）的最近 count 个交易日升序列表；日历不可用时回退工作日序列。"""
    as_of_iso = as_of_d.isoformat()
    start_iso = (as_of_d - timedelta(days=count * 3 + 15)).isoformat()
    try:
        cal_res = fetch_fn("trade_calendar", settings, start=start_iso, end=as_of_iso)
        days = sorted({str(r["trade_date"]) for r in cal_res.records if r.get("trade_date") and str(r["trade_date"]) <= as_of_iso})
        if days:
            return days[-count:]
    except Exception:
        pass

    fallback: list[str] = []
    cur = as_of_d
    while len(fallback) < count:
        if cur.weekday() < 5:
            fallback.append(cur.isoformat())
        cur -= timedelta(days=1)
    fallback.reverse()
    return fallback


def _dedup_gaps(gaps: Iterable[Gap]) -> list[Gap]:
    seen: set[tuple[str, str | None, str | None, str | None, str]] = set()
    out: list[Gap] = []
    for g in gaps:
        key = (g.code, g.source, g.field, g.symbol, g.message)
        if key not in seen:
            seen.add(key)
            out.append(g)
    return out


_POST_CLOSE_SNAPSHOT_CUTOFF = time(15, 5)
_MARKET_CLOSE_TIME = time(15, 0)


def _snapshot_rows_to_board_bars(
    snap_res: DataResult,
    as_of_d: date,
) -> list[dict[str, Any]]:
    """将已确认收盘后的板块指数快照转为截止日标准 board_index_bars 记录。"""
    if snap_res.as_of is not None:
        snap_dt = (
            snap_res.as_of.astimezone(SHANGHAI)
            if snap_res.as_of.tzinfo is not None
            else snap_res.as_of.replace(tzinfo=SHANGHAI)
        )
        if snap_dt.date() != as_of_d or snap_dt.time() < _MARKET_CLOSE_TIME:
            return []

    as_of_iso = as_of_d.isoformat()
    out: list[dict[str, Any]] = []
    for row in snap_res.records:
        raw_bc = row.get("board_code")
        raw_last = row.get("last")
        if not raw_bc or raw_last is None:
            continue
        try:
            bc = normalize_board_code(str(raw_bc))
            close_px = float(raw_last)
        except (ValueError, TypeError):
            continue
        if close_px <= 0:
            continue
        out.append(
            {
                "board_code": bc,
                "trade_date": as_of_iso,
                "open": row.get("open"),
                "high": row.get("high"),
                "low": row.get("low"),
                "close": close_px,
                "prev_close": row.get("prev_close"),
                "pct_change": row.get("pct_change"),
                "volume": row.get("volume"),
                "amount": row.get("amount"),
            }
        )
    return out


def _fetch_board_bars_window(
    fetch_fn: Callable[..., DataResult],
    settings: Settings | None,
    as_of_d: date,
    lookback_bars: int,
    required_fields: tuple[str, ...],
    *,
    concept_codes: Iterable[str] | None = None,
    now: datetime | None = None,
) -> DataResult:
    """按交易日截面拉取最近 lookback_bars 个交易日的全市场同花顺板块指数日线。

    仅当截止日为北京时间当日且已过 15:05 收盘清算、截面日线（如 Tushare ths_daily）
    尚未入库返回空记录时，方可使用收盘后板块指数快照（board_index_snapshot）补齐当天
    一根收盘 K 线，并如实标注组合来源；盘中与历史回放日严禁触发。
    """
    from core.market import now_shanghai

    now_dt = now or now_shanghai()
    now_dt = now_dt.astimezone(SHANGHAI) if now_dt.tzinfo is not None else now_dt.replace(tzinfo=SHANGHAI)

    as_of_iso = as_of_d.isoformat()
    days = _recent_trading_days(fetch_fn, settings, as_of_d, lookback_bars)
    all_records: list[dict[str, Any]] = []
    all_gaps: list[Gap] = []
    all_notes: list[str] = []
    sources_used: list[str] = []
    units: dict[str, str] = {}
    latest_received = None
    endpoint = None

    clean_codes: list[str] = []
    if concept_codes:
        seen_codes: set[str] = set()
        for raw_bc in concept_codes:
            try:
                bc = normalize_board_code(str(raw_bc))
            except ValueError:
                continue
            if not bc.endswith(".DC") and bc not in seen_codes:
                seen_codes.add(bc)
                clean_codes.append(bc)

    for day_iso in days:
        res = fetch_fn("board_index_bars", settings, required_fields=required_fields, trade_date=day_iso)
        if res.records:
            if res.source and res.source not in sources_used:
                sources_used.append(res.source)
            if res.endpoint:
                endpoint = res.endpoint
            if res.received_at is not None:
                latest_received = res.received_at
            if res.units:
                units.update(res.units)
            all_records.extend(res.records)
            all_gaps.extend(res.gaps)
            for n in res.notes:
                if n not in all_notes:
                    all_notes.append(n)
            continue

        can_supplement_today = (
            day_iso == as_of_iso
            and as_of_d == now_dt.date()
            and now_dt.time() >= _POST_CLOSE_SNAPSHOT_CUTOFF
            and bool(clean_codes)
        )
        supplemented: list[dict[str, Any]] = []
        snap_res: DataResult | None = None
        if can_supplement_today:
            try:
                snap_res = fetch_fn("board_index_snapshot", settings, symbols=clean_codes)
                supplemented = _snapshot_rows_to_board_bars(snap_res, as_of_d)
            except Exception:
                snap_res = None
                supplemented = []

        if supplemented and snap_res is not None:
            snap_src = snap_res.source or "board_index_snapshot"
            if snap_src not in sources_used:
                sources_used.append(snap_src)
            if snap_res.received_at is not None:
                latest_received = snap_res.received_at
            if snap_res.units:
                units.update(snap_res.units)
            all_records.extend(supplemented)
            all_gaps.extend(snap_res.gaps)
            note = (
                f"截止日 {as_of_iso} 板块截面日线尚未入库，已按收盘后快照补齐 "
                f"{len(supplemented)} 个概念收盘点位（来源: {snap_src}）"
            )
            if note not in all_notes:
                all_notes.append(note)
        else:
            if res.source and res.source not in sources_used:
                sources_used.append(res.source)
            if res.endpoint:
                endpoint = res.endpoint
            if res.received_at is not None:
                latest_received = res.received_at
            if res.units:
                units.update(res.units)
            all_gaps.extend(res.gaps)
            for n in res.notes:
                if n not in all_notes:
                    all_notes.append(n)

    return DataResult(
        dataset="board_index_bars",
        source="+".join(sources_used) if sources_used else None,
        endpoint=endpoint,
        requested_at=now_dt,
        received_at=latest_received,
        as_of=None,
        units=units,
        records=all_records,
        gaps=_dedup_gaps(all_gaps),
        notes=all_notes,
    )


def _fetch_bars_for_symbols(
    fetch_fn: Callable[..., DataResult],
    settings: Settings | None,
    symbols: list[str],
    start_iso: str,
    end_iso: str,
    required_fields: tuple[str, ...],
) -> DataResult:
    kwargs: dict[str, Any] = {"start": start_iso, "end": end_iso}
    if len(symbols) == 1:
        kwargs["symbol"] = symbols[0]
    else:
        kwargs["symbols"] = list(symbols)
    return fetch_fn("daily_bars", settings, required_fields=required_fields, **kwargs)


def run_post_close(
    strategy_id: str,
    as_of_date: str | date,
    settings: Settings | None = None,
    *,
    universe: Iterable[str] | None = None,
    param_overrides: dict[str, Any] | None = None,
    strategy_registry: StrategyRegistry | None = None,
    factor_registry: FactorRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    ai_extractor: Callable[..., list[TextEvidence]] | None = None,
    precomputed_factors: dict[str, dict[str, FactorValue]] | None = None,
) -> PlanResult:
    """执行策略的 T 日盘后初选（draft），严禁混入次日实时报价。"""
    if fetcher is None and settings is None:
        raise ValueError("未提供 fetcher 时必须传入 settings")
    as_of_iso = parse_iso_date(as_of_date, "as_of_date").isoformat()
    as_of_d = date.fromisoformat(as_of_iso)
    spec = _resolve_strategy(strategy_id, settings, strategy_registry)
    if not callable(spec.screen_post_close):
        raise StrategyExecutionError(f"策略 {spec.id} 未实现 screen_post_close")
    params = _merge_params(spec, param_overrides)
    fetch_fn = fetcher or data_fetch
    readonly_views = getattr(fetch_fn, "readonly_backtest_views", False) is True
    grouped_bars_fn = getattr(fetch_fn, "grouped_bars_readonly", None) if readonly_views else None

    datasets_map: dict[str, DataResult] = {}
    gaps: list[Gap] = []
    stock_list_rows: list[dict[str, Any]] = []
    stock_by_symbol: dict[str, dict[str, Any]] = {}

    if universe is None or "stock_list" in spec.datasets:
        sl_res = fetch_fn(
            "stock_list",
            settings,
            required_fields=spec.dataset_fields.get("stock_list", ()),
        )
        datasets_map["stock_list"] = sl_res
        gaps.extend(sl_res.gaps)
        if readonly_views:
            stock_list_rows = sl_res.records
            stock_by_symbol = {str(r["symbol"]): r for r in sl_res.records if r.get("symbol")}
        else:
            stock_list_rows = [dict(r) for r in sl_res.records]
            stock_by_symbol = _index_by_symbol(sl_res.records)

    if universe is not None:
        norm_universe = list(dict.fromkeys(normalize_symbol(s) for s in universe))
    elif readonly_views and stock_by_symbol:
        norm_universe = list(stock_by_symbol.keys())
    else:
        norm_universe = list(
            dict.fromkeys(
                normalize_symbol(str(r["symbol"]))
                for r in stock_list_rows
                if r.get("symbol")
            )
        )

    if not norm_universe:
        from core.market import now_shanghai

        return PlanResult(
            strategy_id=spec.id,
            strategy_name=spec.name,
            strategy_version=spec.version,
            strategy_sha256=spec.source_sha256,
            stage="draft",
            as_of_date=as_of_iso,
            generated_at=now_shanghai(),
            params=dict(params),
            universe_count=0,
            candidates=[],
            rejected_summary=[],
            data_sources={ds: res.source for ds, res in datasets_map.items()},
            gaps=gaps,
            notes=["股票列表为空，无法执行初选"],
            ai_calls=0,
        )

    factor_values: dict[str, dict[str, FactorValue]] = {}
    bars_by_symbol: dict[str, list[dict[str, Any]]] = {}
    metrics_by_symbol: dict[str, dict[str, Any]] = {}
    snapshot_by_symbol: dict[str, dict[str, Any]] = {}
    stock_moneyflow_by_symbol: dict[str, dict[str, Any]] = {}
    price_limits_by_symbol: dict[str, dict[str, Any]] = {}
    limit_pool_rows: list[dict[str, Any]] = []
    concept_list_rows: list[dict[str, Any]] = []
    board_bars_by_code: dict[str, list[dict[str, Any]]] = {}
    limit_stats_row: dict[str, Any] | None = None
    board_moneyflow_rows: list[dict[str, Any]] = []
    financial_ttm_by_symbol: dict[str, dict[str, Any]] = {}
    shareholder_count_by_symbol: dict[str, dict[str, Any]] = {}
    top10_holders_by_symbol: dict[str, dict[str, Any]] = {}
    holder_trade_by_symbol: dict[str, dict[str, Any]] = {}
    equity_pledge_by_symbol: dict[str, dict[str, Any]] = {}
    share_float_by_symbol: dict[str, dict[str, Any]] = {}
    sw_industry_by_symbol: dict[str, dict[str, Any]] = {}

    if spec.factors:
        fr = compute_factors(
            spec.factors,
            norm_universe,
            as_of_iso,
            settings,
            registry=factor_registry,
            fetcher=fetch_fn,
            precomputed_factors=precomputed_factors,
        )
        factor_values = fr.values
        for ds_name, ds_res in fr.datasets.items():
            datasets_map[ds_name] = ds_res
        gaps.extend(fr.gaps)
        copy_r = not readonly_views
        if fr.bars_by_symbol is not None:
            bars_by_symbol = fr.bars_by_symbol
        elif "daily_bars" in fr.datasets:
            bars_by_symbol = _group_bars(fr.datasets["daily_bars"].records, as_of_iso, copy_row=copy_r)
        if "daily_metrics" in fr.datasets:
            metrics_by_symbol = _index_by_symbol(fr.datasets["daily_metrics"].records, as_of_iso=as_of_iso, copy_row=copy_r)
        if "market_snapshot" in fr.datasets:
            snapshot_by_symbol = _index_by_symbol(fr.datasets["market_snapshot"].records, copy_row=copy_r)
        if "stock_moneyflow" in fr.datasets:
            stock_moneyflow_by_symbol = _index_by_symbol(fr.datasets["stock_moneyflow"].records, as_of_iso=as_of_iso, copy_row=copy_r)
        if "price_limits" in fr.datasets:
            price_limits_by_symbol = _index_by_symbol(fr.datasets["price_limits"].records, as_of_iso=as_of_iso, copy_row=copy_r)
        if "limit_pool" in fr.datasets:
            limit_pool_rows = [
                (r if readonly_views else dict(r)) for r in fr.datasets["limit_pool"].records
                if r.get("trade_date") is None or str(r.get("trade_date")) <= as_of_iso
            ]
        if "financial_ttm" in fr.datasets:
            financial_ttm_by_symbol = _filter_pit_by_symbol(
                "financial_ttm", fr.datasets["financial_ttm"].records, as_of_iso, copy_row=copy_r
            )
        if "shareholder_count" in fr.datasets:
            shareholder_count_by_symbol = _filter_pit_by_symbol(
                "shareholder_count", fr.datasets["shareholder_count"].records, as_of_iso, copy_row=copy_r
            )
        if "top10_holders" in fr.datasets:
            top10_holders_by_symbol = _filter_pit_by_symbol(
                "top10_holders", fr.datasets["top10_holders"].records, as_of_iso, copy_row=copy_r
            )
        if "holder_trade" in fr.datasets:
            holder_trade_by_symbol = _filter_pit_by_symbol(
                "holder_trade", fr.datasets["holder_trade"].records, as_of_iso, copy_row=copy_r
            )
        if "equity_pledge" in fr.datasets:
            equity_pledge_by_symbol = _filter_pit_by_symbol(
                "equity_pledge", fr.datasets["equity_pledge"].records, as_of_iso, copy_row=copy_r
            )
        if "share_float" in fr.datasets:
            share_float_by_symbol = _filter_pit_by_symbol(
                "share_float", fr.datasets["share_float"].records, as_of_iso, copy_row=copy_r
            )

    _INTRADAY_OR_ONDEMAND = (
        "realtime_quote",
        "auction_snapshot",
        "board_index_snapshot",
        "concept_members",
        "stock_list",
    )
    for ds_name in spec.datasets:
        if ds_name in _INTRADAY_OR_ONDEMAND or ds_name in datasets_map:
            continue
        req_fields = spec.dataset_fields.get(ds_name, ())
        if ds_name == "daily_bars":
            start_iso = (as_of_d - timedelta(days=60)).isoformat()
            if callable(grouped_bars_fn):
                bars_by_symbol, res = grouped_bars_fn(
                    norm_universe, start_iso, as_of_iso, required_fields=req_fields
                )
                datasets_map["daily_bars"] = res
                gaps.extend(res.gaps)
            else:
                res = _fetch_bars_for_symbols(fetch_fn, settings, norm_universe, start_iso, as_of_iso, req_fields)
                datasets_map["daily_bars"] = res
                gaps.extend(res.gaps)
                bars_by_symbol = _group_bars(res.records, as_of_iso, copy_row=not readonly_views)
        elif ds_name == "daily_metrics":
            res = fetch_fn("daily_metrics", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["daily_metrics"] = res
            gaps.extend(res.gaps)
            metrics_by_symbol = _index_by_symbol(res.records, as_of_iso=as_of_iso, copy_row=not readonly_views)
        elif ds_name == "market_snapshot":
            res = fetch_fn("market_snapshot", settings, required_fields=req_fields)
            datasets_map["market_snapshot"] = res
            gaps.extend(res.gaps)
            snapshot_by_symbol = _index_by_symbol(res.records, copy_row=not readonly_views)
        elif ds_name == "concept_list":
            res = fetch_fn("concept_list", settings, required_fields=req_fields, board_type="concept")
            datasets_map["concept_list"] = res
            gaps.extend(res.gaps)
            concept_list_rows = res.records if readonly_views else [dict(r) for r in res.records]
        elif ds_name == "board_index_bars":
            if "concept_list" in spec.datasets:
                raw_lb = params.get("concept_lookback_days", 5)
                lookback_bars = max(6, min(int(raw_lb) + 1, 15))
                concept_codes = [str(r["board_code"]) for r in concept_list_rows if r.get("board_code")]
                res = _fetch_board_bars_window(
                    fetch_fn,
                    settings,
                    as_of_d,
                    lookback_bars,
                    req_fields,
                    concept_codes=concept_codes,
                )
                datasets_map["board_index_bars"] = res
                gaps.extend(res.gaps)
                board_bars_by_code = _group_board_bars(res.records, as_of_iso)
        elif ds_name == "financial_ttm":
            res = fetch_fn("financial_ttm", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["financial_ttm"] = res
            gaps.extend(res.gaps)
            financial_ttm_by_symbol = _filter_pit_by_symbol(
                "financial_ttm", res.records, as_of_iso, copy_row=not readonly_views
            )
        elif ds_name == "shareholder_count":
            res = fetch_fn("shareholder_count", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["shareholder_count"] = res
            gaps.extend(res.gaps)
            shareholder_count_by_symbol = _filter_pit_by_symbol(
                "shareholder_count", res.records, as_of_iso, copy_row=not readonly_views
            )
        elif ds_name == "top10_holders":
            res = fetch_fn("top10_holders", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["top10_holders"] = res
            gaps.extend(res.gaps)
            top10_holders_by_symbol = _filter_pit_by_symbol(
                "top10_holders", res.records, as_of_iso, copy_row=not readonly_views
            )
        elif ds_name == "holder_trade":
            res = fetch_fn("holder_trade", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["holder_trade"] = res
            gaps.extend(res.gaps)
            holder_trade_by_symbol = _filter_pit_by_symbol(
                "holder_trade", res.records, as_of_iso, copy_row=not readonly_views
            )
        elif ds_name == "equity_pledge":
            res = fetch_fn("equity_pledge", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["equity_pledge"] = res
            gaps.extend(res.gaps)
            equity_pledge_by_symbol = _filter_pit_by_symbol(
                "equity_pledge", res.records, as_of_iso, copy_row=not readonly_views
            )
        elif ds_name == "share_float":
            res = fetch_fn("share_float", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["share_float"] = res
            gaps.extend(res.gaps)
            share_float_by_symbol = _filter_pit_by_symbol(
                "share_float", res.records, as_of_iso, copy_row=not readonly_views
            )
        elif ds_name == "limit_pool":
            res = fetch_fn("limit_pool", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["limit_pool"] = res
            gaps.extend(res.gaps)
            limit_pool_rows = [
                (r if readonly_views else dict(r)) for r in res.records
                if r.get("trade_date") is None or str(r.get("trade_date")) <= as_of_iso
            ]
        elif ds_name == "limit_stats":
            res = fetch_fn("limit_stats", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["limit_stats"] = res
            gaps.extend(res.gaps)
            valid_stats = [
                (r if readonly_views else dict(r)) for r in res.records
                if r.get("trade_date") is None or str(r.get("trade_date")) <= as_of_iso
            ]
            limit_stats_row = valid_stats[0] if valid_stats else None
        elif ds_name == "price_limits":
            res = fetch_fn("price_limits", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["price_limits"] = res
            gaps.extend(res.gaps)
            price_limits_by_symbol = _index_by_symbol(res.records, as_of_iso=as_of_iso, copy_row=not readonly_views)
        elif ds_name == "stock_moneyflow":
            res = fetch_fn("stock_moneyflow", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["stock_moneyflow"] = res
            gaps.extend(res.gaps)
            stock_moneyflow_by_symbol = _index_by_symbol(res.records, as_of_iso=as_of_iso, copy_row=not readonly_views)
        elif ds_name == "board_moneyflow":
            res = fetch_fn("board_moneyflow", settings, required_fields=req_fields, trade_date=as_of_iso, board_type="concept")
            datasets_map["board_moneyflow"] = res
            gaps.extend(res.gaps)
            board_moneyflow_rows = [
                (r if readonly_views else dict(r)) for r in res.records
                if r.get("trade_date") is None or str(r.get("trade_date")) <= as_of_iso
            ]
        elif ds_name == "sw_industry":
            res = fetch_fn("sw_industry", settings, required_fields=req_fields, trade_date=as_of_iso)
            datasets_map["sw_industry"] = res
            gaps.extend(res.gaps)
            sw_industry_by_symbol = _index_by_symbol(res.records, as_of_iso=as_of_iso, copy_row=not readonly_views)

    def _scoped_fetch(ds: str, **kw: Any) -> DataResult:
        return fetch_fn(ds, settings, **kw)

    ctx = StrategyContext(
        as_of_date=as_of_iso,
        stage="draft",
        strategy_id=spec.id,
        strategy_version=spec.version,
        strategy_sha256=spec.source_sha256,
        uses_ai_evidence=spec.uses_ai_evidence,
        stock_list_rows=stock_list_rows,
        stock_by_symbol=stock_by_symbol,
        bars_by_symbol=bars_by_symbol,
        quote_by_symbol={},
        snapshot_by_symbol=snapshot_by_symbol,
        metrics_by_symbol=metrics_by_symbol,
        factor_values=factor_values,
        datasets=datasets_map,
        gaps=_dedup_gaps(gaps),
        ai_extractor=ai_extractor,
        concept_list_rows=concept_list_rows,
        board_bars_by_code=board_bars_by_code,
        limit_pool_rows=limit_pool_rows,
        limit_stats_row=limit_stats_row,
        price_limits_by_symbol=price_limits_by_symbol,
        stock_moneyflow_by_symbol=stock_moneyflow_by_symbol,
        board_moneyflow_rows=board_moneyflow_rows,
        financial_ttm_by_symbol=financial_ttm_by_symbol,
        shareholder_count_by_symbol=shareholder_count_by_symbol,
        top10_holders_by_symbol=top10_holders_by_symbol,
        holder_trade_by_symbol=holder_trade_by_symbol,
        equity_pledge_by_symbol=equity_pledge_by_symbol,
        share_float_by_symbol=share_float_by_symbol,
        sw_industry_by_symbol=sw_industry_by_symbol,
        declared_datasets=frozenset(spec.datasets),
        dataset_fields=spec.dataset_fields,
        scoped_fetcher=_scoped_fetch,
        readonly_views=readonly_views,
    )
    plan = spec.screen_post_close(ctx, dict(params))
    if not isinstance(plan, PlanResult) or plan.stage != "draft":
        raise StrategyExecutionError("screen_post_close 必须返回 stage='draft' 的 PlanResult")
    if not spec.uses_ai_evidence and ctx.ai_calls != 0:
        raise StrategyExecutionError("纯代码策略运行期间检测到非法 AI 调用")
    plan.strategy_sha256 = spec.source_sha256
    plan.ai_calls = ctx.ai_calls
    plan.params = dict(params)
    if spec.param_labels:
        plan.param_labels = {**spec.param_labels, **plan.param_labels}
    if plan.rebalance_mode is None and spec.rebalance_mode is not None:
        plan.rebalance_mode = spec.rebalance_mode
    for ds_key, ds_src in ctx.data_sources().items():
        plan.data_sources.setdefault(ds_key, ds_src)
    if ctx._extra_gaps:
        plan.gaps = _dedup_gaps(list(plan.gaps) + list(ctx._extra_gaps))
    if fetcher is None and settings is not None and plan.market_context is None:
        try:
            plan.market_context = fetch_market_context(
                settings, snapshot_result=datasets_map.get("market_snapshot")
            )
        except Exception:
            pass
    return plan


def run_confirm_before_trade(
    strategy_id: str,
    draft_plan: PlanResult,
    as_of_date: str | date,
    settings: Settings | None = None,
    *,
    param_overrides: dict[str, Any] | None = None,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    ai_extractor: Callable[..., list[TextEvidence]] | None = None,
) -> PlanResult:
    """执行 T+1 交易前复核（confirm），读取冻结初选名单与最新实时报价。"""
    if fetcher is None and settings is None:
        raise ValueError("未提供 fetcher 时必须传入 settings")
    if not isinstance(draft_plan, PlanResult) or draft_plan.stage != "draft":
        raise ValueError("confirm_before_trade 需要 stage='draft' 的 PlanResult")

    as_of_iso = parse_iso_date(as_of_date, "as_of_date").isoformat()
    spec = _resolve_strategy(strategy_id, settings, strategy_registry)
    if draft_plan.strategy_id != spec.id:
        raise ValueError(
            f"初选名单所属策略 {draft_plan.strategy_id!r} 与目标策略 {spec.id!r} 不匹配"
        )
    if not callable(spec.confirm_before_trade):
        raise StrategyExecutionError(f"策略 {spec.id} 未实现 confirm_before_trade")
    params = _merge_params(spec, param_overrides)
    fetch_fn = fetcher or data_fetch
    readonly_views = getattr(fetch_fn, "readonly_backtest_views", False) is True

    target_symbols = list(
        dict.fromkeys(
            c.symbol for c in draft_plan.candidates if c.action in ("consider", "watch")
        )
    )
    datasets_map: dict[str, DataResult] = {}
    gaps: list[Gap] = []
    quote_by_symbol: dict[str, dict[str, Any]] = {}
    auction_by_symbol: dict[str, dict[str, Any]] = {}

    if target_symbols and "realtime_quote" in spec.datasets:
        qt_res = fetch_fn(
            "realtime_quote",
            settings,
            required_fields=spec.dataset_fields.get("realtime_quote", ()),
            symbols=target_symbols,
        )
        datasets_map["realtime_quote"] = qt_res
        gaps.extend(qt_res.gaps)
        quote_by_symbol = _index_by_symbol(qt_res.records, copy_row=not readonly_views)

    if target_symbols and "auction_snapshot" in spec.datasets:
        auc_res = fetch_fn(
            "auction_snapshot",
            settings,
            required_fields=spec.dataset_fields.get("auction_snapshot", ()),
            symbols=target_symbols,
            stage="final",
        )
        datasets_map["auction_snapshot"] = auc_res
        gaps.extend(auc_res.gaps)
        auction_by_symbol = _index_by_symbol(auc_res.records, copy_row=not readonly_views)

    def _scoped_confirm_fetch(ds: str, **kw: Any) -> DataResult:
        return fetch_fn(ds, settings, **kw)

    frozen_draft = PlanResult.from_dict(draft_plan.to_dict())
    ctx = StrategyContext(
        as_of_date=as_of_iso,
        stage="confirm",
        strategy_id=spec.id,
        strategy_version=spec.version,
        strategy_sha256=spec.source_sha256,
        uses_ai_evidence=spec.uses_ai_evidence,
        stock_list_rows=[],
        stock_by_symbol={},
        bars_by_symbol={},
        quote_by_symbol=quote_by_symbol,
        snapshot_by_symbol={},
        metrics_by_symbol={},
        factor_values={},
        datasets=datasets_map,
        gaps=_dedup_gaps(gaps),
        ai_extractor=ai_extractor,
        auction_by_symbol=auction_by_symbol,
        declared_datasets=frozenset(spec.datasets),
        dataset_fields=spec.dataset_fields,
        scoped_fetcher=_scoped_confirm_fetch,
        readonly_views=readonly_views,
    )
    plan = spec.confirm_before_trade(ctx, frozen_draft, dict(params))
    if not isinstance(plan, PlanResult) or plan.stage != "confirm":
        raise StrategyExecutionError("confirm_before_trade 必须返回 stage='confirm' 的 PlanResult")
    if not spec.uses_ai_evidence and ctx.ai_calls != 0:
        raise StrategyExecutionError("纯代码策略运行期间检测到非法 AI 调用")
    plan.strategy_sha256 = spec.source_sha256
    plan.ai_calls = ctx.ai_calls
    plan.params = dict(params)
    if draft_plan.param_labels or spec.param_labels:
        plan.param_labels = {**draft_plan.param_labels, **spec.param_labels, **plan.param_labels}
    if plan.source_draft_date is None:
        plan.source_draft_date = draft_plan.as_of_date
    if plan.rebalance_mode is None:
        plan.rebalance_mode = draft_plan.rebalance_mode or spec.rebalance_mode
    if plan.buffer_size is None and draft_plan.buffer_size is not None:
        plan.buffer_size = draft_plan.buffer_size
    if plan.max_per_industry is None and draft_plan.max_per_industry is not None:
        plan.max_per_industry = draft_plan.max_per_industry
    for ds_key, ds_src in ctx.data_sources().items():
        plan.data_sources.setdefault(ds_key, ds_src)
    if ctx._extra_gaps:
        plan.gaps = _dedup_gaps(list(plan.gaps) + list(ctx._extra_gaps))
    if fetcher is None and settings is not None and plan.market_context is None:
        try:
            plan.market_context = fetch_market_context(
                settings,
                snapshot_result=datasets_map.get("market_snapshot"),
                allow_slow_fallback=False,
            )
        except Exception:
            pass
    return plan


def run_check_exit(
    strategy_id: str,
    positions: Iterable[PositionInput],
    as_of_date: str | date,
    settings: Settings | None = None,
    *,
    param_overrides: dict[str, Any] | None = None,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    ai_extractor: Callable[..., list[TextEvidence]] | None = None,
) -> list[ExitAdvice]:
    """针对模拟持仓或人工持仓执行退出与 T+1 限卖检查。"""
    if fetcher is None and settings is None:
        raise ValueError("未提供 fetcher 时必须传入 settings")
    as_of_iso = parse_iso_date(as_of_date, "as_of_date").isoformat()
    as_of_d = date.fromisoformat(as_of_iso)
    spec = _resolve_strategy(strategy_id, settings, strategy_registry)
    if not callable(spec.check_exit):
        raise StrategyExecutionError(f"策略 {spec.id} 未实现 check_exit")
    params = _merge_params(spec, param_overrides)

    pos_list = list(positions)
    if not pos_list:
        return []
    for pos in pos_list:
        if not isinstance(pos, PositionInput):
            raise TypeError(f"positions 元素必须为 PositionInput，收到 {type(pos).__name__}")

    symbols = list(dict.fromkeys(p.symbol for p in pos_list))
    fetch_fn = fetcher or data_fetch
    readonly_views = getattr(fetch_fn, "readonly_backtest_views", False) is True
    grouped_bars_fn = getattr(fetch_fn, "grouped_bars_readonly", None) if readonly_views else None
    datasets_map: dict[str, DataResult] = {}
    gaps: list[Gap] = []
    quote_by_symbol: dict[str, dict[str, Any]] = {}
    bars_by_symbol: dict[str, list[dict[str, Any]]] = {}

    exit_declared = frozenset(spec.exit_datasets)
    if "realtime_quote" in spec.datasets or "realtime_quote" in exit_declared:
        qt_res = fetch_fn(
            "realtime_quote",
            settings,
            required_fields=spec.dataset_fields.get("realtime_quote", ()),
            symbols=symbols,
        )
        datasets_map["realtime_quote"] = qt_res
        gaps.extend(qt_res.gaps)
        quote_by_symbol = _index_by_symbol(qt_res.records, copy_row=not readonly_views)

    if "daily_bars" in spec.datasets or "daily_bars" in exit_declared:
        earliest_entry = min(date.fromisoformat(p.entry_date) for p in pos_list)
        lookback_days = max(110, min(1800, (as_of_d - earliest_entry).days + 60))
        start_iso = (as_of_d - timedelta(days=lookback_days)).isoformat()
        if callable(grouped_bars_fn):
            bars_by_symbol, bar_res = grouped_bars_fn(
                symbols,
                start_iso,
                as_of_iso,
                required_fields=spec.dataset_fields.get("daily_bars", ()),
            )
            datasets_map["daily_bars"] = bar_res
            gaps.extend(bar_res.gaps)
        else:
            bar_res = _fetch_bars_for_symbols(
                fetch_fn,
                settings,
                symbols,
                start_iso,
                as_of_iso,
                spec.dataset_fields.get("daily_bars", ()),
            )
            datasets_map["daily_bars"] = bar_res
            gaps.extend(bar_res.gaps)
            bars_by_symbol = _group_bars(bar_res.records, as_of_iso, copy_row=not readonly_views)

    financial_ttm_by_symbol: dict[str, dict[str, Any]] = {}
    shareholder_count_by_symbol: dict[str, dict[str, Any]] = {}
    top10_holders_by_symbol: dict[str, dict[str, Any]] = {}
    holder_trade_by_symbol: dict[str, dict[str, Any]] = {}
    equity_pledge_by_symbol: dict[str, dict[str, Any]] = {}
    share_float_by_symbol: dict[str, dict[str, Any]] = {}
    sw_industry_by_symbol: dict[str, dict[str, Any]] = {}
    pit_exit_targets = (
        ("financial_ttm", financial_ttm_by_symbol),
        ("shareholder_count", shareholder_count_by_symbol),
        ("top10_holders", top10_holders_by_symbol),
        ("holder_trade", holder_trade_by_symbol),
        ("equity_pledge", equity_pledge_by_symbol),
        ("share_float", share_float_by_symbol),
    )
    # 仅在策略显式声明 META["exit_datasets"] 时才于 check_exit 预拉 PIT 财报/股东表，
    # 避免盘前/早盘复核因未命中当日缓存而无意义全市场拉取 6 张 PIT 表。
    for ds_name, target_map in pit_exit_targets:
        if ds_name in exit_declared:
            pit_kwargs: dict[str, Any] = {
                "required_fields": spec.dataset_fields.get(ds_name, ()),
                "trade_date": as_of_iso,
            }
            if readonly_views:
                pit_kwargs["symbols"] = symbols
            pit_res = fetch_fn(ds_name, settings, **pit_kwargs)
            datasets_map[ds_name] = pit_res
            gaps.extend(pit_res.gaps)
            target_map.update(
                _filter_pit_by_symbol(
                    ds_name,
                    pit_res.records,
                    as_of_iso,
                    copy_row=not readonly_views,
                )
            )

    if "sw_industry" in exit_declared:
        sw_kwargs: dict[str, Any] = {
            "required_fields": spec.dataset_fields.get("sw_industry", ()),
            "trade_date": as_of_iso,
        }
        if readonly_views:
            sw_kwargs["symbols"] = symbols
        sw_res = fetch_fn("sw_industry", settings, **sw_kwargs)
        datasets_map["sw_industry"] = sw_res
        gaps.extend(sw_res.gaps)
        sw_industry_by_symbol = _index_by_symbol(
            sw_res.records, as_of_iso=as_of_iso, copy_row=not readonly_views
        )

    def _scoped_exit_fetch(ds: str, **kw: Any) -> DataResult:
        return fetch_fn(ds, settings, **kw)

    ctx = StrategyContext(
        as_of_date=as_of_iso,
        stage="exit",
        strategy_id=spec.id,
        strategy_version=spec.version,
        strategy_sha256=spec.source_sha256,
        uses_ai_evidence=spec.uses_ai_evidence,
        stock_list_rows=[],
        stock_by_symbol={},
        bars_by_symbol=bars_by_symbol,
        quote_by_symbol=quote_by_symbol,
        snapshot_by_symbol={},
        metrics_by_symbol={},
        factor_values={},
        datasets=datasets_map,
        gaps=gaps,
        ai_extractor=ai_extractor,
        financial_ttm_by_symbol=financial_ttm_by_symbol,
        shareholder_count_by_symbol=shareholder_count_by_symbol,
        top10_holders_by_symbol=top10_holders_by_symbol,
        holder_trade_by_symbol=holder_trade_by_symbol,
        equity_pledge_by_symbol=equity_pledge_by_symbol,
        share_float_by_symbol=share_float_by_symbol,
        sw_industry_by_symbol=sw_industry_by_symbol,
        declared_datasets=frozenset(spec.datasets) | exit_declared,
        dataset_fields=spec.dataset_fields,
        scoped_fetcher=_scoped_exit_fetch,
        readonly_views=readonly_views,
    )
    resolved_positions = _fill_missing_stock_names(pos_list, ctx)
    advices = spec.check_exit(ctx, resolved_positions, dict(params))
    if not isinstance(advices, list) or not all(isinstance(item, ExitAdvice) for item in advices):
        raise StrategyExecutionError("check_exit 必须返回 list[ExitAdvice]")
    if not spec.uses_ai_evidence and ctx.ai_calls != 0:
        raise StrategyExecutionError("纯代码策略运行期间检测到非法 AI 调用")
    return _fill_missing_stock_names(advices, ctx)


def _fill_missing_stock_names(items: Iterable[Any], ctx: StrategyContext) -> list[Any]:
    """用上下文股票简称兜底补全缺失名称的持仓输入或退出建议。"""
    out: list[Any] = []
    for item in items:
        if item.name and str(item.name).strip():
            out.append(item)
            continue
        fallback_name = ctx.stock_name(item.symbol)
        out.append(replace(item, name=fallback_name) if fallback_name else item)
    return out
