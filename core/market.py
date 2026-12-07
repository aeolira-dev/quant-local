"""A 股市场时区与证券代码标准化工具。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re

SHANGHAI = timezone(timedelta(hours=8))

EXCHANGE_PREFIXES: dict[str, tuple[str, ...]] = {
    "SH": ("60", "68"),
    "SZ": ("00", "30"),
    "BJ": ("43", "83", "87", "92"),
}

_PREFIX_TO_EXCHANGE: dict[str, str] = {
    prefix: exchange
    for exchange, prefixes in EXCHANGE_PREFIXES.items()
    for prefix in prefixes
}

_EXCHANGE_SUFFIX_RE = re.compile(r"^(\d{6})\.(SH|SZ|BJ)$", re.IGNORECASE)
_EXCHANGE_PREFIX_RE = re.compile(r"^(SH|SZ|BJ)(\d{6})$", re.IGNORECASE)
_PLAIN_CODE_RE = re.compile(r"^(\d{6})$")
_NORM_SYMBOL_CACHE: dict[str, str] = {}
_NORM_SYMBOL_CACHE_MAX = 16384


def now_shanghai() -> datetime:
    """返回当前上海时间（固定 UTC+8，不依赖宿主 tzdata）。"""
    return datetime.now(SHANGHAI)


def normalize_symbol(raw: str) -> str:
    """将各类 A 股证券代码标准化为 `600000.SH` 形式，非 A 股代码抛出 ValueError。"""
    if not isinstance(raw, str):
        raise ValueError(f"证券代码必须为字符串: {raw!r}")
    cached = _NORM_SYMBOL_CACHE.get(raw)
    if cached is not None:
        return cached
    text = raw.strip()
    if not text:
        raise ValueError("证券代码不能为空")

    exchange: str | None = None
    code: str | None = None

    if match := _EXCHANGE_SUFFIX_RE.match(text):
        code, exchange = match.group(1), match.group(2).upper()
    elif match := _EXCHANGE_PREFIX_RE.match(text):
        exchange, code = match.group(1).upper(), match.group(2)
    elif match := _PLAIN_CODE_RE.match(text):
        code = match.group(1)
        exchange = _PREFIX_TO_EXCHANGE.get(code[:2])

    if code is None or exchange is None:
        raise ValueError(f"无法识别的 A 股证券代码: {raw!r}")

    if code[:2] not in EXCHANGE_PREFIXES[exchange]:
        raise ValueError(f"非受支持的 A 股板块代码: {raw!r}")

    out = f"{code}.{exchange}"
    if len(_NORM_SYMBOL_CACHE) < _NORM_SYMBOL_CACHE_MAX:
        _NORM_SYMBOL_CACHE[raw] = out
    return out


def split_symbol(symbol: str) -> tuple[str, str]:
    """拆分标准化证券代码为 `(6位代码, 交易所代码)`。"""
    normalized = normalize_symbol(symbol)
    code, exchange = normalized.split(".", 1)
    return code, exchange
