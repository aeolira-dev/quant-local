"""腾讯免费行情数据源适配器。"""

from __future__ import annotations

from datetime import date, datetime, time
import re
from typing import Any, Callable

from core.market import SHANGHAI, normalize_symbol, now_shanghai, split_symbol
from core.models import DataResult, Gap
from data.fields import (
    AUCTION_STAGES,
    missing_field_gaps,
    normalize_board_code,
    parse_iso_date,
    parse_number,
    parse_price,
    units_for,
)
from data.http import SourceError, decode_json, fetch

NAME = "tencent"
CREDENTIAL = None

_QT_URL = "https://qt.gtimg.cn/q="
_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
_QT_BATCH_SIZE = 60
_KLINE_LIMIT = 500
_QT_LINE_RE = re.compile(r'^\s*v_([a-z]{2}\d{6})="([^"]*)"\s*$')

_QUOTE_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "last",
        "prev_close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "pct_change",
        "turnover_rate",
        "total_mv",
        "float_mv",
        "limit_up",
        "limit_down",
        "bid1",
        "ask1",
        "observed_at",
    }
)
_DAILY_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "pct_change",
    }
)
_AUCTION_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "auction_price",
        "auction_pct",
        "auction_volume",
        "auction_amount",
        "auction_turnover_pct",
        "prev_close",
        "open",
        "last",
        "float_mv",
        "auction_phase",
        "data_status",
    }
)
_BOARD_INDEX_SNAPSHOT_FIELDS = frozenset(
    {
        "board_code",
        "last",
        "prev_close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "pct_change",
    }
)
_INDEX_SNAPSHOT_EXCHANGES = frozenset({"SH", "SZ"})

PROVIDES: dict[str, dict[str, Any]] = {
    "trade_calendar": {
        "shapes": ("range",),
        "fields": frozenset({"trade_date"}),
    },
    "realtime_quote": {
        "shapes": ("by_symbols",),
        "fields": _QUOTE_FIELDS,
    },
    "daily_bars": {
        "shapes": ("by_symbol",),
        "fields": _DAILY_FIELDS,
    },
    "board_index_snapshot": {
        "shapes": ("by_symbols",),
        "fields": _BOARD_INDEX_SNAPSHOT_FIELDS,
    },
    "auction_snapshot": {
        "shapes": ("by_symbols",),
        "fields": _AUCTION_FIELDS,
    },
}

_VOLUME_NOTE = "腾讯科创板成交量原值为股，其余板块为手，已统一换算为股。"


def _volume_multiplier(code: str) -> int:
    """按板块返回腾讯成交量到股的换算倍数。

    依据 2026-11-26 与扶摇、Tushare 交叉核对：科创板（688981、688001）实时与日线
    成交量原值即为股（×1），其余沪深主板、创业板、北交所为手（×100）。
    """
    return 1 if code.startswith("68") else 100


def _to_tencent_ticker(symbol: str) -> str:
    code, exchange = split_symbol(symbol)
    return f"{exchange.lower()}{code}"


def _parse_observed_at(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y%m%d%H%M%S").replace(tzinfo=SHANGHAI)
    except ValueError:
        return None


def _request_end(end_d: date) -> date:
    """将 fqkline 查询结束日钳制至不晚于今天，避免未来结束日漏掉当日 K 线。"""
    return min(end_d, now_shanghai().date())


def fetch_realtime_quote(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取腾讯免费实时个股报价（每次最多 60 只，gb18030 解码）。"""
    del credential
    raw_symbols = params.get("symbols")
    if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
        raise ValueError("realtime_quote 需要非空的 symbols 列表")
    symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))
    ticker_to_symbol = {_to_tencent_ticker(sym): sym for sym in symbols}

    requested_at = now_shanghai()
    records: list[dict[str, Any]] = []
    gaps: list[Gap] = [
        Gap(
            code="FIELD_NOT_PROVIDED",
            message="盘口量单位未经交叉核实，暂不输出",
            source=NAME,
            field="bid1_volume",
        ),
        Gap(
            code="FIELD_NOT_PROVIDED",
            message="盘口量单位未经交叉核实，暂不输出",
            source=NAME,
            field="ask1_volume",
        ),
    ]
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None

    tickers = list(ticker_to_symbol)
    for offset in range(0, len(tickers), _QT_BATCH_SIZE):
        batch = tickers[offset : offset + _QT_BATCH_SIZE]
        raw, received_at = http(
            f"{_QT_URL}{','.join(batch)}",
            headers={"Accept": "text/plain"},
        )
        latest_received = received_at
        try:
            text = raw.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise SourceError("SOURCE_RESPONSE", "腾讯实时报价 gb18030 解码失败") from exc

        seen_batch: set[str] = set()
        for line in text.split(";"):
            stripped = line.strip()
            if not stripped:
                continue
            match = _QT_LINE_RE.match(stripped)
            if not match:
                continue
            ticker, body = match.group(1), match.group(2)
            if ticker not in ticker_to_symbol or ticker in seen_batch:
                continue
            seen_batch.add(ticker)
            sym = ticker_to_symbol[ticker]
            code, _ = split_symbol(sym)
            values = body.split("~")
            if len(values) < 49 or values[2].strip() != code:
                gaps.append(
                    Gap(
                        code="SOURCE_RESPONSE",
                        message="腾讯报价字段不足 49 段或代码校验不符",
                        source=NAME,
                        symbol=sym,
                    )
                )
                continue

            observed_dt = _parse_observed_at(values[30])
            if observed_dt is not None and (latest_as_of is None or observed_dt > latest_as_of):
                latest_as_of = observed_dt

            mult = _volume_multiplier(code)
            records.append(
                {
                    "symbol": sym,
                    "name": values[1].strip() or None,
                    "last": parse_price(values[3]),
                    "prev_close": parse_price(values[4]),
                    "open": parse_price(values[5]),
                    "high": parse_price(values[33]),
                    "low": parse_price(values[34]),
                    "volume": parse_number(values[6], multiplier=mult),
                    "amount": parse_number(values[37], multiplier=10000),
                    "pct_change": parse_number(values[32]),
                    "turnover_rate": parse_number(values[38]),
                    "total_mv": parse_number(values[45], multiplier=100000000),
                    "float_mv": parse_number(values[44], multiplier=100000000),
                    "limit_up": parse_price(values[47]),
                    "limit_down": parse_price(values[48]),
                    "bid1": parse_price(values[9]),
                    "bid1_volume": None,
                    "ask1": parse_price(values[19]),
                    "ask1_volume": None,
                    "observed_at": observed_dt.isoformat() if observed_dt else None,
                }
            )

        for ticker in batch:
            if ticker not in seen_batch:
                gaps.append(
                    Gap(
                        code="NO_DATA",
                        message="腾讯未返回该标的实时报价",
                        source=NAME,
                        symbol=ticker_to_symbol[ticker],
                    )
                )

    return DataResult(
        dataset="realtime_quote",
        source=NAME,
        endpoint=_QT_URL,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_QUOTE_FIELDS),
        records=records,
        gaps=gaps,
        notes=[_VOLUME_NOTE],
    )


def _to_tencent_index_ticker(board_code: str) -> str:
    """将沪深交易所宽基指数代码（如 000300.SH / 399001.SZ）转为腾讯行情 ticker（sh000300 / sz399001）。"""
    code, sep, exchange = board_code.partition(".")
    if sep != "." or exchange not in _INDEX_SNAPSHOT_EXCHANGES or len(code) != 6 or not code.isdigit():
        raise SourceError(
            "CAPABILITY_UNAVAILABLE",
            f"腾讯实时指数快照仅支持沪深交易所指数（.SH/.SZ），不支持代码 {board_code}",
        )
    return f"{exchange.lower()}{code}"


def fetch_board_index_snapshot(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取腾讯免费沪深交易所宽基指数实时快照（.SH/.SZ；.TI/.DC 等板块代码显式报 CAPABILITY_UNAVAILABLE）。"""
    del credential
    raw_symbols = params.get("symbols")
    if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
        raise ValueError("board_index_snapshot 需要非空的 symbols 列表")
    codes = list(dict.fromkeys(normalize_board_code(s) for s in raw_symbols))
    ticker_to_code = {_to_tencent_index_ticker(bc): bc for bc in codes}

    requested_at = now_shanghai()
    records: list[dict[str, Any]] = []
    gaps: list[Gap] = []
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None

    tickers = list(ticker_to_code)
    for offset in range(0, len(tickers), _QT_BATCH_SIZE):
        batch = tickers[offset : offset + _QT_BATCH_SIZE]
        raw, received_at = http(
            f"{_QT_URL}{','.join(batch)}",
            headers={"Accept": "text/plain"},
        )
        latest_received = received_at
        try:
            text = raw.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise SourceError("SOURCE_RESPONSE", "腾讯实时指数快照 gb18030 解码失败") from exc

        seen_batch: set[str] = set()
        for line in text.split(";"):
            stripped = line.strip()
            if not stripped:
                continue
            match = _QT_LINE_RE.match(stripped)
            if not match:
                continue
            ticker, body = match.group(1), match.group(2)
            if ticker not in ticker_to_code or ticker in seen_batch:
                continue
            seen_batch.add(ticker)
            bc = ticker_to_code[ticker]
            code = bc.split(".", 1)[0]
            values = body.split("~")
            if len(values) < 38 or values[2].strip() != code:
                gaps.append(
                    Gap(
                        code="SOURCE_RESPONSE",
                        message="腾讯指数快照字段不足 38 段或代码校验不符",
                        source=NAME,
                        symbol=bc,
                    )
                )
                continue

            observed_dt = _parse_observed_at(values[30])
            if observed_dt is not None and (latest_as_of is None or observed_dt > latest_as_of):
                latest_as_of = observed_dt

            last_px = parse_price(values[3])
            prev_px = parse_price(values[4])
            pct = parse_number(values[32])
            if pct is None and last_px is not None and prev_px is not None and prev_px > 0:
                pct = round((last_px / prev_px - 1.0) * 100.0, 4)

            records.append(
                {
                    "board_code": bc,
                    "last": last_px,
                    "prev_close": prev_px,
                    "open": parse_price(values[5]),
                    "high": parse_price(values[33]),
                    "low": parse_price(values[34]),
                    "volume": parse_number(values[6], multiplier=100),
                    "amount": parse_number(values[37], multiplier=10000),
                    "pct_change": pct,
                }
            )

        for ticker in batch:
            if ticker not in seen_batch:
                gaps.append(
                    Gap(
                        code="NO_DATA",
                        message="腾讯未返回该指数实时快照",
                        source=NAME,
                        symbol=ticker_to_code[ticker],
                    )
                )

    return DataResult(
        dataset="board_index_snapshot",
        source=NAME,
        endpoint=_QT_URL,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_BOARD_INDEX_SNAPSHOT_FIELDS, dataset="board_index_snapshot"),
        records=records,
        gaps=gaps,
    )


def fetch_auction_snapshot(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """复用腾讯免费实时报价提取 09:25 竞价快照（09:30 后仅保留开盘竞价价，不混入连续竞价成交量额）。"""
    del credential
    raw_symbols = params.get("symbols")
    if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
        raise ValueError("auction_snapshot 需要非空的 symbols 列表")
    symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))
    stage = str(params.get("stage") or "final").strip().lower()
    if stage not in AUCTION_STAGES:
        raise ValueError(f"stage 必须是 {AUCTION_STAGES} 之一，收到: {stage!r}")

    requested_at = now_shanghai()
    today_d = requested_at.date()
    qt_res = fetch_realtime_quote({"symbols": symbols}, None, http=http)

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    not_ready_seen = False
    post_open_trimmed = False

    for q in qt_res.records:
        sym = str(q["symbol"])
        seen.add(sym)
        raw_obs = q.get("observed_at")
        obs_dt = datetime.fromisoformat(str(raw_obs)) if raw_obs else None
        is_today = obs_dt is not None and obs_dt.date() == today_d
        obs_t = obs_dt.time() if obs_dt is not None else None
        in_auc_window = is_today and obs_t is not None and time(9, 25) <= obs_t < time(9, 30)
        after_open = is_today and obs_t is not None and obs_t >= time(9, 30)

        prev_px = q.get("prev_close")
        open_px = q.get("open")
        last_px = q.get("last")
        vol = q.get("volume")
        amt = q.get("amount")
        to_pct = q.get("turnover_rate")

        if not is_today or obs_t is None or obs_t < time(9, 25):
            auc_px = None
        else:
            auc_px = open_px if open_px is not None else (
                last_px if in_auc_window and vol is not None and float(vol) > 0 else None
            )

        if in_auc_window:
            auc_vol = vol
            auc_amt = amt if (amt is None or float(amt) > 0 or (vol is not None and float(vol) == 0)) else None
            auc_to = to_pct
            phase = "final"
        elif after_open:
            auc_vol = None
            auc_amt = None
            auc_to = None
            phase = "closed"
            post_open_trimmed = True
        else:
            auc_vol = None
            auc_amt = None
            auc_to = None
            phase = "pre_open"

        ready = auc_px is not None and prev_px is not None
        if not ready:
            not_ready_seen = True
        auc_pct = (
            round((float(auc_px) / float(prev_px) - 1.0) * 100.0, 4)
            if ready and float(prev_px) > 0
            else None
        )
        records.append(
            {
                "symbol": sym,
                "name": q.get("name"),
                "auction_price": auc_px,
                "auction_pct": auc_pct,
                "auction_volume": auc_vol,
                "auction_amount": auc_amt,
                "auction_unmatched": None,
                "auction_turnover_pct": auc_to,
                "auction_yesterday_ratio_pct": None,
                "auction_volume_ratio": None,
                "prev_close": prev_px,
                "open": open_px if is_today else None,
                "last": last_px if is_today else None,
                "float_mv": q.get("float_mv"),
                "auction_phase": phase,
                "data_status": "final" if ready else "not_ready",
            }
        )

    gaps = missing_field_gaps("auction_snapshot", _AUCTION_FIELDS, NAME)
    if not_ready_seen:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="腾讯实时报价尚未进入当日 09:25 开盘集合竞价定稿状态",
                source=NAME,
            )
        )
    for sym in symbols:
        if sym not in seen:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="腾讯未返回该标的集合竞价报价",
                    source=NAME,
                    symbol=sym,
                )
            )

    notes = [_VOLUME_NOTE, "腾讯兜底源不含未匹配量（auction_unmatched）与占昨量比例"]
    if post_open_trimmed:
        notes.append("当前已过 09:30 连续竞价开盘，腾讯快照仅保留开盘竞价价并屏蔽累计成交量额以防污染")

    return DataResult(
        dataset="auction_snapshot",
        source=NAME,
        endpoint=_QT_URL,
        requested_at=requested_at,
        received_at=qt_res.received_at,
        as_of=qt_res.as_of,
        units=units_for(_AUCTION_FIELDS, dataset="auction_snapshot"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def _fetch_fqkline_rows(
    ticker: str,
    start_str: str,
    end_str: str,
    http: Callable[..., tuple[bytes, datetime]],
) -> tuple[list[list[Any]], datetime]:
    url = f"{_KLINE_URL}?param={ticker},day,{start_str},{end_str},{_KLINE_LIMIT},"
    raw, received_at = http(url)
    payload = decode_json(raw)
    if not isinstance(payload, dict) or payload.get("code") != 0:
        raise SourceError("SOURCE_RESPONSE", "腾讯 fqkline 返回错误状态")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise SourceError("SOURCE_RESPONSE", "腾讯 fqkline data 结构无效")
    sec = data.get(ticker)
    if not isinstance(sec, dict):
        return [], received_at
    bars = sec.get("day")
    if bars is None:
        return [], received_at
    if not isinstance(bars, list):
        raise SourceError("SOURCE_RESPONSE", "腾讯 fqkline day 结构无效")
    return bars, received_at


def fetch_daily_bars(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取单只 A 股不复权日线（fqkline 末尾参数留空）。"""
    del credential
    if "trade_date" in params and params.get("trade_date") is not None:
        raise SourceError("CAPABILITY_UNAVAILABLE", "腾讯日线仅支持按单只标的查询")

    symbol = normalize_symbol(params.get("symbol"))
    start_d = parse_iso_date(params.get("start"), "start")
    end_d = parse_iso_date(params.get("end"), "end")
    if start_d > end_d:
        raise ValueError("start 不能晚于 end")

    code, exchange = split_symbol(symbol)
    ticker = f"{exchange.lower()}{code}"
    requested_at = now_shanghai()
    req_end = _request_end(end_d)

    raw_bars, received_at = _fetch_fqkline_rows(
        ticker, start_d.isoformat(), req_end.isoformat(), http
    )

    gaps: list[Gap] = [
        Gap(code="FIELD_NOT_PROVIDED", message="腾讯日线接口未提供成交额", source=NAME, field="amount"),
        Gap(
            code="FIELD_NOT_PROVIDED",
            message="腾讯不复权日线未提供复权因子",
            source=NAME,
            field="adj_factor",
        ),
    ]
    if len(raw_bars) >= _KLINE_LIMIT:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message=f"腾讯日线返回行数达到单次上限 {_KLINE_LIMIT}",
                source=NAME,
                symbol=symbol,
            )
        )

    now_dt = now_shanghai()
    exclude_today = now_dt.time() < time(15, 0)
    today_iso = now_dt.date().isoformat()
    excluded_today = False

    mult = _volume_multiplier(code)
    records: list[dict[str, Any]] = []
    prev_close: float | None = None
    start_iso, end_iso = start_d.isoformat(), end_d.isoformat()

    for row in raw_bars:
        if not isinstance(row, list) or len(row) < 6:
            raise SourceError("SOURCE_RESPONSE", "腾讯 fqkline 单行长度不足 6 列")
        bar_date = parse_iso_date(row[0], "trade_date").isoformat()
        if exclude_today and bar_date == today_iso:
            excluded_today = True
            continue
        close_px = parse_price(row[2])
        if start_iso <= bar_date <= end_iso:
            pct = (
                round((close_px / prev_close - 1.0) * 100.0, 4)
                if close_px is not None and prev_close is not None
                else None
            )
            records.append(
                {
                    "symbol": symbol,
                    "trade_date": bar_date,
                    "open": parse_price(row[1]),
                    "high": parse_price(row[3]),
                    "low": parse_price(row[4]),
                    "close": close_px,
                    "prev_close": prev_close,
                    "volume": parse_number(row[5], multiplier=mult),
                    "amount": None,
                    "pct_change": pct,
                    "adj_factor": None,
                }
            )
        if close_px is not None:
            prev_close = close_px

    if exchange == "BJ":
        if not records:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="腾讯北交所日线历史不可用",
                    source=NAME,
                    symbol=symbol,
                )
            )
        else:
            gaps.append(
                Gap(
                    code="POSSIBLY_TRUNCATED",
                    message="腾讯北交所日线历史覆盖不完整（实测仅返回当日或为空）",
                    source=NAME,
                    symbol=symbol,
                )
            )
    elif not records:
        gaps.append(
            Gap(code="NO_DATA", message="查询区间内腾讯未返回日线数据", source=NAME, symbol=symbol)
        )

    notes = [
        _VOLUME_NOTE,
        "prev_close 为前一交易日原始收盘价，除权日不等于交易所除权参考价",
    ]
    if excluded_today:
        notes.append("当日尚未收盘，已排除当日盘中 K 线")

    return DataResult(
        dataset="daily_bars",
        source=NAME,
        endpoint=_KLINE_URL,
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_DAILY_FIELDS),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_trade_calendar(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """通过上证指数（sh000001）不复权日线日期序列推导历史开市日。"""
    del credential
    start_d = parse_iso_date(params.get("start"), "start")
    end_d = parse_iso_date(params.get("end"), "end")
    if start_d > end_d:
        raise ValueError("start 不能晚于 end")

    requested_at = now_shanghai()
    req_end = _request_end(end_d)
    raw_bars, received_at = _fetch_fqkline_rows(
        "sh000001", start_d.isoformat(), req_end.isoformat(), http
    )

    gaps: list[Gap] = []
    if len(raw_bars) >= _KLINE_LIMIT:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message=f"腾讯日历参考指数日线达到单次上限 {_KLINE_LIMIT}",
                source=NAME,
            )
        )

    start_iso, end_iso = start_d.isoformat(), end_d.isoformat()
    all_dates: list[str] = []
    dates: set[str] = set()
    for row in raw_bars:
        if not isinstance(row, list) or not row:
            raise SourceError("SOURCE_RESPONSE", "腾讯指数日线行格式无效")
        day_iso = parse_iso_date(row[0], "trade_date").isoformat()
        all_dates.append(day_iso)
        if start_iso <= day_iso <= end_iso:
            dates.add(day_iso)

    records = [{"trade_date": d} for d in sorted(dates)]
    last_bar_date = max(all_dates) if all_dates else None
    if not records:
        gaps.append(Gap(code="NO_DATA", message="查询区间内腾讯未返回交易日", source=NAME))
    if last_bar_date is None or end_iso > last_bar_date:
        gaps.append(
            Gap(
                code="CALENDAR_COVERAGE",
                message="免费源无法确认该日期之后的交易日",
                source=NAME,
            )
        )

    return DataResult(
        dataset="trade_calendar",
        source=NAME,
        endpoint=_KLINE_URL,
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(("trade_date",)),
        records=records,
        gaps=gaps,
    )
