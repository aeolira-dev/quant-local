"""Rust C-ABI 动态库（ctypes）与同契约纯 Python 整数分撮合核桥接（零 polars 导入）。"""

from __future__ import annotations

from array import array
from bisect import bisect_left
import ctypes
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from itertools import chain
import math
import os
from pathlib import Path
import platform
import subprocess
import time as time_mod
from typing import Any, Sequence

from backtest.metrics import BacktestNavPoint, BacktestTradeRecord
from factors.preprocess import _sequential_orthogonalize_py
from ledger.account import FeeConfig, is_star_board_symbol, validate_participation_pct

ABI_VERSION = 4

SIDE_BUY = 1
SIDE_SELL = 2

BUF_REASON_NONE = 0
BUF_REASON_STOP_LOSS = 1
BUF_REASON_TRAILING_STOP = 2
BUF_REASON_FLAT_EXIT = 3
BUF_REASON_BUFFER_EXIT = 4
BUF_REASON_INDUSTRY_EXIT = 5
REASON_PENDING_SELL_RETRY = 6
BUF_REASON_BUY_RANK_BASE = 1000

PENDING_SELL_RETRY_NOTE = "跌停/停牌顺延卖出"

STAR_MIN_SHARES = 200
MAIN_LOT_SHARES = 100

# 冻结拒单优先级：
# unknown_symbol -> non_trading_day -> suspended -> lot_size ->
# limit_up/limit_down -> no_position/t_plus_1 -> max_price -> cash
REJECT_NONE = 0
REJECT_UNKNOWN_SYMBOL = 1
REJECT_NON_TRADING_DAY = 2
REJECT_SUSPENDED = 3
REJECT_LOT_SIZE = 4
REJECT_LIMIT_UP = 5
REJECT_LIMIT_DOWN = 6
REJECT_T_PLUS_1 = 7
REJECT_NO_POSITION = 8
REJECT_MAX_PRICE = 9
REJECT_INSUFFICIENT_CASH = 10
REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL = 11
REJECT_PARTICIPATION_CAP = 12

REJECTION_ORDER: tuple[str, ...] = (
    "UNKNOWN_SYMBOL",
    "NON_TRADING_DAY",
    "SUSPENDED_OR_NO_PRICE",
    "INVALID_LOT_SIZE",
    "LIMIT_UP_NO_BUY",
    "LIMIT_DOWN_NO_SELL",
    "NO_POSITION",
    "T1_LOCKED",
    "ABOVE_MAX_PRICE",
    "EXCEEDS_PARTICIPATION_CAP",
    "INSUFFICIENT_CASH",
)

REJECT_CODE_TO_NAME: dict[int, str | None] = {
    REJECT_NONE: None,
    REJECT_UNKNOWN_SYMBOL: "UNKNOWN_SYMBOL",
    REJECT_NON_TRADING_DAY: "NON_TRADING_DAY",
    REJECT_SUSPENDED: "SUSPENDED_OR_NO_PRICE",
    REJECT_LOT_SIZE: "INVALID_LOT_SIZE",
    REJECT_LIMIT_UP: "LIMIT_UP_NO_BUY",
    REJECT_LIMIT_DOWN: "LIMIT_DOWN_NO_SELL",
    REJECT_T_PLUS_1: "T1_LOCKED",
    REJECT_NO_POSITION: "NO_POSITION",
    REJECT_MAX_PRICE: "ABOVE_MAX_PRICE",
    REJECT_INSUFFICIENT_CASH: "INSUFFICIENT_CASH",
    REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL: "INSUFFICIENT_CASH_LOCKED_BY_SELL",
    REJECT_PARTICIPATION_CAP: "EXCEEDS_PARTICIPATION_CAP",
}

REJECT_REASON_MAP: dict[str, str] = {
    "UNKNOWN_SYMBOL": "证券代码不在历史标的全集中",
    "NON_TRADING_DAY": "非交易日不可成交",
    "SUSPENDED_OR_NO_PRICE": "标的停牌、零成交量或缺少有效价格，不可成交",
    "INVALID_LOT_SIZE": "不满足 A 股整手（100 股整数倍）或科创板 200 股起步要求",
    "LIMIT_UP_NO_BUY": "触及涨停价，涨停不买",
    "LIMIT_DOWN_NO_SELL": "触及跌停价，跌停不卖",
    "NO_POSITION": "无该标的持仓",
    "T1_LOCKED": "受 A 股 T+1 限卖约束，可卖股数不足",
    "ABOVE_MAX_PRICE": "成交参考价高于最高可接受价",
    "EXCEEDS_PARTICIPATION_CAP": "超出标的当日成交额参与率上限（向下取整不足最低买入股数）",
    "INSUFFICIENT_CASH": "可用资金不足",
    "INSUFFICIENT_CASH_LOCKED_BY_SELL": "资金不足（当日存在跌停/停牌卖单受阻，资金未回笼）",
}

PRICE_SCALE = 1_000_000
RATE_DENOM = 100_000_000
LIMIT_EPS_MICRO = 100
MAX_PRICE_EPS_MICRO = 1

RUST_CORE_DIR = Path(__file__).resolve().parent / "rust_core"
_CACHED_LIB: tuple[Path, ctypes.CDLL] | None = None


class CFeeConfig(ctypes.Structure):
    _fields_ = [
        ("commission_rate_scaled", ctypes.c_int64),
        ("min_commission_cents", ctypes.c_int64),
        ("stamp_tax_sell_scaled", ctypes.c_int64),
        ("slippage_scaled", ctypes.c_int64),
    ]


class CCorpAction(ctypes.Structure):
    _fields_ = [
        ("day_idx", ctypes.c_int32),
        ("sym_idx", ctypes.c_int32),
        ("dividend_micro", ctypes.c_int64),
        ("bonus_micro", ctypes.c_int64),
        ("allotment_ratio_micro", ctypes.c_int64),
        ("allotment_price_micro", ctypes.c_int64),
        ("ref_price_micro", ctypes.c_int64),
        ("prev_close_micro", ctypes.c_int64),
    ]


class COrderInput(ctypes.Structure):
    _fields_ = [
        ("day_idx", ctypes.c_int32),
        ("sym_idx", ctypes.c_int32),
        ("side", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("shares", ctypes.c_int64),
        ("max_price_micro", ctypes.c_int64),
    ]


class COrderOutput(ctypes.Structure):
    _fields_ = [
        ("day_idx", ctypes.c_int32),
        ("sym_idx", ctypes.c_int32),
        ("side", ctypes.c_int32),
        ("reject_code", ctypes.c_int32),
        ("requested_shares", ctypes.c_int64),
        ("filled_shares", ctypes.c_int64),
        ("raw_price_micro", ctypes.c_int64),
        ("gross_cents", ctypes.c_int64),
        ("slippage_cents", ctypes.c_int64),
        ("commission_cents", ctypes.c_int64),
        ("stamp_tax_cents", ctypes.c_int64),
        ("net_cash_delta_cents", ctypes.c_int64),
        ("realized_pnl_delta_cents", ctypes.c_int64),
    ]


class CDailyNav(ctypes.Structure):
    _fields_ = [
        ("day_idx", ctypes.c_int32),
        ("missing_price_count", ctypes.c_int32),
        ("positions_count", ctypes.c_int32),
        ("corp_actions_applied", ctypes.c_int32),
        ("cash_cents", ctypes.c_int64),
        ("market_value_cents", ctypes.c_int64),
        ("equity_cents", ctypes.c_int64),
        ("realized_pnl_cents", ctypes.c_int64),
        ("unrealized_pnl_cents", ctypes.c_int64),
        ("dividend_cash_cents", ctypes.c_int64),
    ]


class CSignalInput(ctypes.Structure):
    _fields_ = [
        ("day_idx", ctypes.c_int32),
        ("sym_idx", ctypes.c_int32),
        ("target_weight_scaled", ctypes.c_int64),
        ("max_price_micro", ctypes.c_int64),
    ]


class CRebalanceConfig(ctypes.Structure):
    _fields_ = [
        ("max_positions", ctypes.c_int32),
        ("sell_not_in_target", ctypes.c_int32),
        ("carry_pending_sells", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("stop_loss_bps", ctypes.c_int64),
        ("take_profit_bps", ctypes.c_int64),
        ("trailing_activate_bps", ctypes.c_int64),
        ("trailing_drawdown_bps", ctypes.c_int64),
        ("max_participation_pct_micro", ctypes.c_int64),
    ]


class CBufferedSignalInput(ctypes.Structure):
    _fields_ = [
        ("day_idx", ctypes.c_int32),
        ("sym_idx", ctypes.c_int32),
        ("rank", ctypes.c_int32),
        ("industry_id", ctypes.c_int32),
        ("target_weight_scaled", ctypes.c_int64),
        ("prev_close_micro", ctypes.c_int64),
        ("max_price_micro", ctypes.c_int64),
    ]


class CBufferedRebalanceConfig(ctypes.Structure):
    _fields_ = [
        ("buffer_size", ctypes.c_int32),
        ("max_per_industry", ctypes.c_int32),
        ("has_min_confirm_gain", ctypes.c_int32),
        ("has_max_confirm_gain", ctypes.c_int32),
        ("carry_pending_sells", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("min_confirm_gain_micro", ctypes.c_int64),
        ("max_confirm_gain_micro", ctypes.c_int64),
        ("stop_loss_bps", ctypes.c_int64),
        ("trailing_activate_bps", ctypes.c_int64),
        ("trailing_drawdown_bps", ctypes.c_int64),
        ("max_participation_pct_micro", ctypes.c_int64),
    ]


class CSymbolMigration(ctypes.Structure):
    _fields_ = [
        ("day_idx", ctypes.c_int32),
        ("old_sym_idx", ctypes.c_int32),
        ("new_sym_idx", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class COrthColumnDiag(ctypes.Structure):
    _fields_ = [
        ("original_variance", ctypes.c_double),
        ("residual_variance", ctypes.c_double),
        ("variance_retained", ctypes.c_double),
        ("r_squared", ctypes.c_double),
        ("is_collinear", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


def to_micro(value: float | None) -> int:
    """将浮点价格或比例精确转换为 10^6 整数微单位（ROUND_HALF_UP）；无效值返回 0。"""
    if value is None or isinstance(value, bool):
        return 0
    num = float(value)
    if not math.isfinite(num) or num <= 0:
        return 0
    return int((Decimal(str(num)) * Decimal(PRICE_SCALE)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def to_signed_micro(value: float | None) -> int:
    """将有符号浮点百分比精确转换为 10^6 有符号整数微单位（ROUND_HALF_UP）；无效值返回 0。"""
    if value is None or isinstance(value, bool):
        return 0
    num = float(value)
    if not math.isfinite(num):
        return 0
    return int((Decimal(str(num)) * Decimal(PRICE_SCALE)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def bps_to_scaled(bps: float) -> int:
    """将基点（bps）精确转换为 10^4 缩放整数（对应 RATE_DENOM=10^8）。"""
    return int((Decimal(str(float(bps))) * Decimal("10000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _round_div_half_up(num: int, den: int) -> int:
    if num >= 0:
        return (num * 2 + den) // (den * 2)
    return -((-num * 2 + den) // (den * 2))


def _compute_raw_gross_cents(price_micro: int, shares: int) -> int:
    return _round_div_half_up(price_micro * shares, 10_000)


def _compute_slipped_gross_cents(price_micro: int, shares: int, slip_scaled: int, is_buy: bool) -> int:
    mult = (RATE_DENOM + slip_scaled) if is_buy else (RATE_DENOM - slip_scaled)
    return _round_div_half_up(price_micro * mult * shares, 1_000_000_000_000)


def _compute_rate_cents(gross_cents: int, rate_scaled: int) -> int:
    return _round_div_half_up(gross_cents * rate_scaled, RATE_DENOM)


def _compute_target_buy_shares(
    equity_cents: int,
    target_weight_scaled: int,
    price_micro: int,
    is_star: bool = False,
) -> int:
    if equity_cents <= 0 or target_weight_scaled <= 0 or price_micro <= 0:
        return 0
    if is_star:
        raw_shares = (equity_cents * target_weight_scaled) // (price_micro * 10_000)
        return raw_shares if raw_shares >= STAR_MIN_SHARES else 0
    lots = (equity_cents * target_weight_scaled) // (price_micro * PRICE_SCALE)
    return max(0, lots) * MAIN_LOT_SHARES


def _compute_participation_cap_shares(
    amount_cents: int,
    pct_micro: int,
    price_micro: int,
    is_star: bool = False,
) -> int:
    if amount_cents <= 0 or pct_micro <= 0 or price_micro <= 0:
        return 0
    return _compute_target_buy_shares(amount_cents, pct_micro, price_micro, is_star=is_star)


def _lib_filename() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return "quant_backtest_core.dll"
    if sys_name == "darwin":
        return "libquant_backtest_core.dylib"
    return "libquant_backtest_core.so"


def find_rust_library() -> Path | None:
    """自动查找已编译的 Rust C-ABI 动态库路径。"""
    env_path = os.environ.get("QUANT_BACKTEST_RUST_LIB", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    name = _lib_filename()
    for profile in ("release", "debug"):
        cand = RUST_CORE_DIR / "target" / profile / name
        if cand.is_file():
            return cand
    return None


def build_rust_kernel(*, release: bool = True, timeout_sec: float = 120.0) -> Path:
    """调用本地 cargo 编译 backtest/rust_core 动态库并返回产物路径。"""
    global _CACHED_LIB
    if not (RUST_CORE_DIR / "Cargo.toml").is_file():
        raise FileNotFoundError(f"未找到 Rust Cargo.toml: {RUST_CORE_DIR / 'Cargo.toml'}")
    cmd = ["cargo", "build"]
    if release:
        cmd.append("--release")
    proc = subprocess.run(
        cmd,
        cwd=str(RUST_CORE_DIR),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Rust 核编译失败 (code={proc.returncode}):\n{proc.stderr.strip()}")
    profile = "release" if release else "debug"
    lib_path = RUST_CORE_DIR / "target" / profile / _lib_filename()
    if not lib_path.is_file():
        raise FileNotFoundError(f"Rust 编译完成但未找到动态库: {lib_path}")
    _CACHED_LIB = None
    return lib_path


def _configure_cdll(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.quant_bt_abi_version.argtypes = []
    lib.quant_bt_abi_version.restype = ctypes.c_uint32

    lib.quant_bt_struct_sizes.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
    lib.quant_bt_struct_sizes.restype = ctypes.c_int32

    lib.quant_bt_run_orders.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(CFeeConfig),
        ctypes.c_int64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(CCorpAction),
        ctypes.c_uint32,
        ctypes.POINTER(CSymbolMigration),
        ctypes.c_uint32,
        ctypes.POINTER(COrderInput),
        ctypes.c_uint32,
        ctypes.POINTER(COrderOutput),
        ctypes.POINTER(CDailyNav),
    ]
    lib.quant_bt_run_orders.restype = ctypes.c_int32

    lib.quant_bt_run_rebalance.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(CFeeConfig),
        ctypes.POINTER(CRebalanceConfig),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(CCorpAction),
        ctypes.c_uint32,
        ctypes.POINTER(CSymbolMigration),
        ctypes.c_uint32,
        ctypes.POINTER(CSignalInput),
        ctypes.c_uint32,
        ctypes.POINTER(COrderOutput),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(CDailyNav),
    ]
    lib.quant_bt_run_rebalance.restype = ctypes.c_int32

    lib.quant_bt_run_buffered_rebalance.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(CFeeConfig),
        ctypes.POINTER(CBufferedRebalanceConfig),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(CCorpAction),
        ctypes.c_uint32,
        ctypes.POINTER(CSymbolMigration),
        ctypes.c_uint32,
        ctypes.POINTER(CBufferedSignalInput),
        ctypes.c_uint32,
        ctypes.POINTER(COrderOutput),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(CDailyNav),
    ]
    lib.quant_bt_run_buffered_rebalance.restype = ctypes.c_int32

    lib.quant_bt_sequential_orthogonalize.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(COrthColumnDiag),
    ]
    lib.quant_bt_sequential_orthogonalize.restype = ctypes.c_int32
    return lib


def load_rust_library() -> ctypes.CDLL | None:
    """加载并校验已编译的 Rust 动态库；未编译或 ABI 不匹配时返回 None。"""
    global _CACHED_LIB
    lib_path = find_rust_library()
    if lib_path is None:
        return None
    if _CACHED_LIB is not None and _CACHED_LIB[0] == lib_path:
        return _CACHED_LIB[1]
    try:
        lib = _configure_cdll(ctypes.CDLL(str(lib_path)))
        if int(lib.quant_bt_abi_version()) != ABI_VERSION:
            return None
        sizes = (ctypes.c_uint32 * 11)()
        if int(lib.quant_bt_struct_sizes(sizes, 11)) != 0:
            return None
        expected = [
            ctypes.sizeof(CFeeConfig),
            ctypes.sizeof(CCorpAction),
            ctypes.sizeof(COrderInput),
            ctypes.sizeof(COrderOutput),
            ctypes.sizeof(CDailyNav),
            ctypes.sizeof(CSignalInput),
            ctypes.sizeof(CRebalanceConfig),
            ctypes.sizeof(CBufferedSignalInput),
            ctypes.sizeof(CBufferedRebalanceConfig),
            ctypes.sizeof(CSymbolMigration),
            ctypes.sizeof(COrthColumnDiag),
        ]
        if list(sizes) != expected:
            return None
        _CACHED_LIB = (lib_path, lib)
        return lib
    except (OSError, AttributeError):
        return None


def is_rust_available() -> bool:
    """判断 Rust C-ABI 动态库当前是否可被 ctypes 加载。"""
    return load_rust_library() is not None


@dataclass
class KernelMarketData:
    """紧凑型按日 CSR 市场行情矩阵（零拷贝共享给 Rust ctypes 与纯 Python 核）。"""

    dates: list[str]
    symbols: list[str]
    day_is_trading: bytearray
    day_bar_offsets: array  # 'I' (uint32)
    bar_sym_idx: array  # 'I' (uint32)
    bar_exec_price_micro: array  # 'q' (int64)
    bar_high_price_micro: array  # 'q' (int64)
    bar_close_price_micro: array  # 'q' (int64)
    bar_limit_up_micro: array  # 'q' (int64)
    bar_limit_down_micro: array  # 'q' (int64)
    bar_suspended: bytearray
    sym_is_star: bytearray = field(default_factory=bytearray)
    bar_amount_cents: array = field(default_factory=lambda: array("q"))

    def __post_init__(self) -> None:
        if self.sym_is_star is None or (len(self.sym_is_star) == 0 and len(self.symbols) > 0):
            self.sym_is_star = bytearray(1 if is_star_board_symbol(s) else 0 for s in self.symbols)
        elif len(self.sym_is_star) != len(self.symbols):
            raise ValueError(
                f"sym_is_star 长度 ({len(self.sym_is_star)}) 必须与 symbols 长度 ({len(self.symbols)}) 一致"
            )
        n_b = len(self.bar_sym_idx)
        if self.bar_amount_cents is None or (len(self.bar_amount_cents) == 0 and n_b > 0):
            self.bar_amount_cents = array("q", [-1] * n_b)
        elif len(self.bar_amount_cents) != n_b:
            raise ValueError(
                f"bar_amount_cents 长度 ({len(self.bar_amount_cents)}) 必须与 bar_sym_idx 长度 ({n_b}) 一致"
            )

    @property
    def n_days(self) -> int:
        return len(self.dates)

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_bars(self) -> int:
        return len(self.bar_sym_idx)

    def is_star(self, sym_idx: int) -> bool:
        return 0 <= sym_idx < len(self.sym_is_star) and self.sym_is_star[sym_idx] != 0

    def get_bar_idx(self, day_idx: int, sym_idx: int) -> int:
        if day_idx < 0 or day_idx >= self.n_days or sym_idx < 0 or sym_idx >= self.n_symbols:
            return -1
        start = self.day_bar_offsets[day_idx]
        end = self.day_bar_offsets[day_idx + 1]
        if start >= end:
            return -1
        pos = bisect_left(self.bar_sym_idx, sym_idx, start, end)
        if pos < end and self.bar_sym_idx[pos] == sym_idx:
            return pos
        return -1


@dataclass(frozen=True)
class KernelOrderSpec:
    """内核订单输入规格。"""

    day_idx: int
    sym_idx: int
    side: str  # "buy" | "sell"
    shares: int
    max_price: float | None = None
    note: str = ""


@dataclass(frozen=True)
class KernelCorpActionSpec:
    """内核除权事件输入规格。"""

    day_idx: int
    sym_idx: int
    dividend_per_share: float = 0.0
    per_share_bonus: float = 0.0
    allotment_ratio: float = 0.0
    allotment_price: float = 0.0
    ref_price: float | None = None
    prev_close: float | None = None


@dataclass(frozen=True)
class KernelSymbolMigrationSpec:
    """内核 1:1 证券代码迁移输入规格（零手续费、零成交额、零分净值漂移）。"""

    day_idx: int
    old_sym_idx: int
    new_sym_idx: int


@dataclass(frozen=True)
class KernelSignalSpec:
    """内核调仓候选信号输入规格（day_idx 为执行交易日）。"""

    day_idx: int
    sym_idx: int
    target_weight_pct: float
    max_price: float | None = None


@dataclass(frozen=True)
class RebalanceRules:
    """向量化面板回测组合调仓与止损止盈规则。"""

    max_positions: int = 5
    sell_not_in_target: bool = True
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    trailing_activate_pct: float | None = None
    trailing_drawdown_pct: float | None = None
    carry_pending_sells: bool = False
    max_daily_amount_participation_pct: float | None = None


@dataclass(frozen=True)
class KernelRunOutput:
    """单次撮合核运行结果（含真实后端标识、逐日净值与成交流水）。"""

    backend: str  # "rust_cdylib" | "python"
    nav_points: list[BacktestNavPoint]
    trades: list[BacktestTradeRecord]
    elapsed_sec: float


def _fee_to_c(fees: FeeConfig) -> CFeeConfig:
    return CFeeConfig(
        commission_rate_scaled=bps_to_scaled(fees.commission_rate_bps),
        min_commission_cents=int(fees.min_commission_cents),
        stamp_tax_sell_scaled=bps_to_scaled(fees.stamp_tax_sell_bps),
        slippage_scaled=bps_to_scaled(fees.slippage_bps),
    )


def _rebal_to_c(cfg: RebalanceRules) -> CRebalanceConfig:
    sl_bps = int(round(cfg.stop_loss_pct * 100)) if cfg.stop_loss_pct is not None else 0
    tp_bps = int(round(cfg.take_profit_pct * 100)) if cfg.take_profit_pct is not None else 0
    ta_bps = int(round(cfg.trailing_activate_pct * 100)) if cfg.trailing_activate_pct is not None else 0
    td_bps = int(round(cfg.trailing_drawdown_pct * 100)) if cfg.trailing_drawdown_pct is not None else 0
    cap_pct = validate_participation_pct(cfg.max_daily_amount_participation_pct)
    cap_micro = to_micro(cap_pct) if cap_pct is not None else 0
    return CRebalanceConfig(
        max_positions=int(cfg.max_positions),
        sell_not_in_target=1 if cfg.sell_not_in_target else 0,
        carry_pending_sells=1 if cfg.carry_pending_sells else 0,
        reserved=0,
        stop_loss_bps=sl_bps,
        take_profit_bps=tp_bps,
        trailing_activate_bps=ta_bps,
        trailing_drawdown_bps=td_bps,
        max_participation_pct_micro=cap_micro,
    )


def _c_order_out_to_record(
    item: COrderOutput,
    dates: list[str],
    symbols: list[str],
    note: str = "",
) -> BacktestTradeRecord:
    d_idx = int(item.day_idx)
    s_idx = int(item.sym_idx)
    day_str = dates[d_idx] if 0 <= d_idx < len(dates) else f"INVALID_DAY({d_idx})"
    sym_str = symbols[s_idx] if 0 <= s_idx < len(symbols) else f"UNKNOWN_SYMBOL({s_idx})"
    side_str = "buy" if int(item.side) == SIDE_BUY else ("sell" if int(item.side) == SIDE_SELL else "unknown")
    rej_code = REJECT_CODE_TO_NAME.get(int(item.reject_code))
    raw_px = round(int(item.raw_price_micro) / PRICE_SCALE, 6) if int(item.raw_price_micro) > 0 else None
    req_sh = int(item.requested_shares)
    fil_sh = int(item.filled_shares)
    eff_note = note
    if rej_code is None and side_str == "buy" and 0 < fil_sh < req_sh:
        shrink_tag = f"[参与率缩量 {req_sh}->{fil_sh}股]"
        eff_note = f"{note} {shrink_tag}".strip()
    return BacktestTradeRecord(
        trading_day=day_str,
        symbol=sym_str,
        side=side_str,
        requested_shares=req_sh,
        filled_shares=fil_sh,
        raw_price=raw_px,
        gross_cents=int(item.gross_cents),
        slippage_cents=int(item.slippage_cents),
        commission_cents=int(item.commission_cents),
        stamp_tax_cents=int(item.stamp_tax_cents),
        net_cash_delta_cents=int(item.net_cash_delta_cents),
        realized_pnl_delta_cents=int(item.realized_pnl_delta_cents),
        reject_code=rej_code,
        reject_reason=REJECT_REASON_MAP.get(rej_code) if rej_code else None,
        note=eff_note,
    )


def _c_nav_to_point(item: CDailyNav, dates: list[str], initial_cash_cents: int) -> BacktestNavPoint:
    eq = int(item.equity_cents)
    ret_pct = round((eq / initial_cash_cents - 1.0) * 100.0, 4) if initial_cash_cents > 0 else 0.0
    return BacktestNavPoint(
        trading_day=dates[int(item.day_idx)],
        cash_cents=int(item.cash_cents),
        market_value_cents=int(item.market_value_cents),
        equity_cents=eq,
        realized_pnl_cents=int(item.realized_pnl_cents),
        unrealized_pnl_cents=int(item.unrealized_pnl_cents),
        total_return_pct=ret_pct,
        positions_count=int(item.positions_count),
        missing_price_count=int(item.missing_price_count),
        corp_actions_applied=int(item.corp_actions_applied),
        dividend_cash_cents=int(item.dividend_cash_cents),
    )


def _market_pointers(market: KernelMarketData):
    sym_is_star_p = (
        (ctypes.c_uint8 * market.n_symbols).from_buffer(market.sym_is_star)
        if market.n_symbols > 0
        else ctypes.POINTER(ctypes.c_uint8)()
    )
    day_is_trading_p = (
        (ctypes.c_uint8 * market.n_days).from_buffer(market.day_is_trading)
        if market.n_days > 0
        else ctypes.POINTER(ctypes.c_uint8)()
    )
    day_offsets_p = (ctypes.c_uint32 * (market.n_days + 1)).from_buffer(market.day_bar_offsets)
    n_bars = market.n_bars
    if n_bars > 0:
        bar_sym_p = (ctypes.c_uint32 * n_bars).from_buffer(market.bar_sym_idx)
        bar_exec_p = (ctypes.c_int64 * n_bars).from_buffer(market.bar_exec_price_micro)
        bar_high_p = (ctypes.c_int64 * n_bars).from_buffer(market.bar_high_price_micro)
        bar_close_p = (ctypes.c_int64 * n_bars).from_buffer(market.bar_close_price_micro)
        bar_lu_p = (ctypes.c_int64 * n_bars).from_buffer(market.bar_limit_up_micro)
        bar_ld_p = (ctypes.c_int64 * n_bars).from_buffer(market.bar_limit_down_micro)
        bar_amt_p = (ctypes.c_int64 * n_bars).from_buffer(market.bar_amount_cents)
        bar_susp_p = (ctypes.c_uint8 * n_bars).from_buffer(market.bar_suspended)
    else:
        bar_sym_p = ctypes.POINTER(ctypes.c_uint32)()
        bar_exec_p = ctypes.POINTER(ctypes.c_int64)()
        bar_high_p = ctypes.POINTER(ctypes.c_int64)()
        bar_close_p = ctypes.POINTER(ctypes.c_int64)()
        bar_lu_p = ctypes.POINTER(ctypes.c_int64)()
        bar_ld_p = ctypes.POINTER(ctypes.c_int64)()
        bar_amt_p = ctypes.POINTER(ctypes.c_int64)()
        bar_susp_p = ctypes.POINTER(ctypes.c_uint8)()
    return (
        sym_is_star_p,
        day_is_trading_p,
        day_offsets_p,
        bar_sym_p,
        bar_exec_p,
        bar_high_p,
        bar_close_p,
        bar_lu_p,
        bar_ld_p,
        bar_amt_p,
        bar_susp_p,
    )


def _pack_corp_actions(corp_actions: Sequence[KernelCorpActionSpec]):
    n = len(corp_actions)
    if n == 0:
        return ctypes.POINTER(CCorpAction)(), 0
    buf = (CCorpAction * n)()
    for i, ca in enumerate(corp_actions):
        buf[i] = CCorpAction(
            day_idx=int(ca.day_idx),
            sym_idx=int(ca.sym_idx),
            dividend_micro=to_micro(ca.dividend_per_share),
            bonus_micro=to_micro(ca.per_share_bonus),
            allotment_ratio_micro=to_micro(ca.allotment_ratio),
            allotment_price_micro=to_micro(ca.allotment_price),
            ref_price_micro=to_micro(ca.ref_price),
            prev_close_micro=to_micro(ca.prev_close),
        )
    return buf, n


def _pack_symbol_migrations(symbol_migrations: Sequence[KernelSymbolMigrationSpec]):
    n = len(symbol_migrations)
    if n == 0:
        return ctypes.POINTER(CSymbolMigration)(), 0
    buf = (CSymbolMigration * n)()
    for i, mig in enumerate(symbol_migrations):
        buf[i] = CSymbolMigration(
            day_idx=int(mig.day_idx),
            old_sym_idx=int(mig.old_sym_idx),
            new_sym_idx=int(mig.new_sym_idx),
            reserved=0,
        )
    return buf, n


class _PyEngineState:
    """与 Rust EngineState 逐行同契约的纯 Python 整数分撮合状态机。"""

    def __init__(self, initial_cash_cents: int, fees: CFeeConfig, n_symbols: int) -> None:
        self.initial_cash_cents = initial_cash_cents
        self.cash_cents = initial_cash_cents
        self.realized_pnl_cents = 0
        self.fees = fees
        self.total_shares = [0] * n_symbols
        self.sellable_shares = [0] * n_symbols
        self.locked_today_shares = [0] * n_symbols
        self.cost_basis_cents = [0] * n_symbols
        self.peak_price_micro = [0] * n_symbols
        self.pending_sell_reason = [0] * n_symbols
        self.active_syms: list[int] = []
        self.in_active = [False] * n_symbols

    def rollover_day(self) -> None:
        for s in self.active_syms:
            self.sellable_shares[s] = self.total_shares[s]
            self.locked_today_shares[s] = 0

    def apply_symbol_migration(self, mig: CSymbolMigration) -> bool:
        old_s = int(mig.old_sym_idx)
        new_s = int(mig.new_sym_idx)
        n = len(self.total_shares)
        if old_s < 0 or new_s < 0 or old_s == new_s or old_s >= n or new_s >= n:
            return False
        old_tot = self.total_shares[old_s]
        if old_tot <= 0:
            return False
        self.total_shares[new_s] += old_tot
        self.sellable_shares[new_s] += self.sellable_shares[old_s]
        self.locked_today_shares[new_s] += self.locked_today_shares[old_s]
        self.cost_basis_cents[new_s] += self.cost_basis_cents[old_s]
        if self.peak_price_micro[old_s] > self.peak_price_micro[new_s]:
            self.peak_price_micro[new_s] = self.peak_price_micro[old_s]
        self.total_shares[old_s] = 0
        self.sellable_shares[old_s] = 0
        self.locked_today_shares[old_s] = 0
        self.cost_basis_cents[old_s] = 0
        self.peak_price_micro[old_s] = 0

        old_pending = self.pending_sell_reason[old_s]
        if old_pending != 0 and self.pending_sell_reason[new_s] == 0:
            self.pending_sell_reason[new_s] = old_pending
        self.pending_sell_reason[old_s] = 0

        self.prune_closed()
        self.add_active(new_s)
        return True

    def add_active(self, s: int) -> None:
        if not self.in_active[s]:
            self.in_active[s] = True
            self.active_syms.append(s)
            self.active_syms.sort()

    def prune_closed(self) -> None:
        kept: list[int] = []
        for s in self.active_syms:
            if self.total_shares[s] > 0:
                kept.append(s)
            else:
                self.in_active[s] = False
        self.active_syms = kept

    def apply_corp_action(self, ca: CCorpAction) -> tuple[bool, int]:
        s = int(ca.sym_idx)
        if s < 0 or s >= len(self.total_shares) or self.total_shares[s] <= 0:
            return False, 0
        shares = self.total_shares[s]
        div_micro = int(ca.dividend_micro)
        bonus_micro = int(ca.bonus_micro)
        ar_micro = int(ca.allotment_ratio_micro)
        ap_micro = int(ca.allotment_price_micro)
        ref_micro = int(ca.ref_price_micro)
        prev_close_micro = int(ca.prev_close_micro)

        div_cash_cents = _round_div_half_up(shares * div_micro, 10_000) if div_micro > 0 else 0
        bonus_shares = 0
        frac_cash_cents = 0
        if bonus_micro > 0:
            exact_micro = shares * bonus_micro
            bonus_shares = exact_micro // PRICE_SCALE
            frac_micro = exact_micro % PRICE_SCALE
            if frac_micro > 0 and ref_micro > 0:
                frac_cash_cents = _round_div_half_up(frac_micro * ref_micro, 10_000_000_000)

        allot_shares = 0
        allot_cost_cents = 0
        total_div_inflow = div_cash_cents + frac_cash_cents
        if ar_micro > 0:
            entitled = (shares * ar_micro) // PRICE_SCALE
            if entitled > 0:
                if ap_micro <= 0:
                    allot_shares = entitled
                else:
                    available = self.cash_cents + total_div_inflow
                    full_cost = _compute_raw_gross_cents(ap_micro, entitled)
                    if full_cost <= available:
                        allot_shares = entitled
                        allot_cost_cents = full_cost
                    elif available > 0:
                        affordable = min(entitled, (available * 10_000) // ap_micro)
                        while affordable > 0 and _compute_raw_gross_cents(ap_micro, affordable) > available:
                            affordable -= 1
                        allot_shares = affordable
                        allot_cost_cents = _compute_raw_gross_cents(ap_micro, affordable) if affordable > 0 else 0

        cost_reduction = min(self.cost_basis_cents[s], total_div_inflow)
        excess_div = total_div_inflow - cost_reduction
        self.cost_basis_cents[s] = self.cost_basis_cents[s] - cost_reduction + allot_cost_cents
        self.realized_pnl_cents += excess_div
        self.cash_cents = self.cash_cents + total_div_inflow - allot_cost_cents
        self.total_shares[s] += bonus_shares + allot_shares
        self.sellable_shares[s] += bonus_shares + allot_shares

        if self.peak_price_micro[s] > 0:
            denom_micro = PRICE_SCALE + bonus_micro + ar_micro
            if prev_close_micro > 0 and ref_micro > 0:
                adj_peak = _round_div_half_up(self.peak_price_micro[s] * ref_micro, prev_close_micro)
                if adj_peak > 0:
                    self.peak_price_micro[s] = adj_peak
            elif denom_micro > 0:
                num = self.peak_price_micro[s] * PRICE_SCALE - div_micro * PRICE_SCALE + ap_micro * ar_micro
                adj_peak = _round_div_half_up(num, denom_micro)
                if adj_peak > 0:
                    self.peak_price_micro[s] = adj_peak
                else:
                    self.peak_price_micro[s] = _round_div_half_up(
                        self.peak_price_micro[s] * PRICE_SCALE, denom_micro
                    )
        return True, total_div_inflow

    def execute_order(
        self,
        mv: KernelMarketData,
        order: COrderInput,
        max_participation_pct_micro: int = 0,
    ) -> COrderOutput:
        d = int(order.day_idx)
        s = int(order.sym_idx)
        side = int(order.side)
        shares = int(order.shares)
        max_px = int(order.max_price_micro)
        out = COrderOutput(day_idx=d, sym_idx=s, side=side, reject_code=REJECT_NONE, requested_shares=shares)

        if s < 0 or s >= mv.n_symbols:
            out.reject_code = REJECT_UNKNOWN_SYMBOL
            return out
        if d < 0 or d >= mv.n_days or mv.day_is_trading[d] == 0:
            out.reject_code = REJECT_NON_TRADING_DAY
            return out

        b_idx = mv.get_bar_idx(d, s)
        if b_idx < 0 or mv.bar_suspended[b_idx] != 0 or mv.bar_exec_price_micro[b_idx] <= 0:
            if b_idx >= 0 and mv.bar_exec_price_micro[b_idx] > 0:
                out.raw_price_micro = mv.bar_exec_price_micro[b_idx]
            out.reject_code = REJECT_SUSPENDED
            return out

        price = int(mv.bar_exec_price_micro[b_idx])
        limit_up = int(mv.bar_limit_up_micro[b_idx])
        limit_down = int(mv.bar_limit_down_micro[b_idx])
        amount_cents = int(mv.bar_amount_cents[b_idx]) if b_idx < len(mv.bar_amount_cents) else -1
        out.raw_price_micro = price
        is_star = mv.is_star(s)

        if side == SIDE_BUY:
            if is_star:
                if shares < STAR_MIN_SHARES:
                    out.reject_code = REJECT_LOT_SIZE
                    return out
            elif shares <= 0 or shares % MAIN_LOT_SHARES != 0:
                out.reject_code = REJECT_LOT_SIZE
                return out
            if limit_up > 0 and price >= limit_up - LIMIT_EPS_MICRO:
                out.reject_code = REJECT_LIMIT_UP
                return out
            if max_px > 0 and price > max_px + MAX_PRICE_EPS_MICRO:
                out.reject_code = REJECT_MAX_PRICE
                return out

            eff_shares = shares
            if max_participation_pct_micro > 0 and amount_cents >= 0:
                cap_shares = _compute_participation_cap_shares(
                    amount_cents, max_participation_pct_micro, price, is_star=is_star
                )
                if eff_shares > cap_shares:
                    min_sh = STAR_MIN_SHARES if is_star else MAIN_LOT_SHARES
                    if cap_shares < min_sh:
                        out.reject_code = REJECT_PARTICIPATION_CAP
                        return out
                    eff_shares = cap_shares

            raw_gross = _compute_raw_gross_cents(price, eff_shares)
            gross = _compute_slipped_gross_cents(price, eff_shares, int(self.fees.slippage_scaled), True)
            slippage = gross - raw_gross
            commission = max(
                int(self.fees.min_commission_cents),
                _compute_rate_cents(gross, int(self.fees.commission_rate_scaled)),
            )
            total_cost = gross + commission
            if total_cost > self.cash_cents:
                out.reject_code = REJECT_INSUFFICIENT_CASH
                return out

            self.cash_cents -= total_cost
            self.total_shares[s] += eff_shares
            self.locked_today_shares[s] += eff_shares
            self.cost_basis_cents[s] += total_cost
            if self.peak_price_micro[s] < price:
                self.peak_price_micro[s] = price
            self.add_active(s)

            out.filled_shares = eff_shares
            out.gross_cents = gross
            out.slippage_cents = slippage
            out.commission_cents = commission
            out.stamp_tax_cents = 0
            out.net_cash_delta_cents = -total_cost
            out.realized_pnl_delta_cents = 0
            return out

        if side == SIDE_SELL:
            tot = self.total_shares[s]
            sellable = self.sellable_shares[s]
            if shares <= 0:
                out.reject_code = REJECT_LOT_SIZE
                return out
            if tot > 0:
                if shares < sellable:
                    if is_star:
                        if shares < STAR_MIN_SHARES:
                            out.reject_code = REJECT_LOT_SIZE
                            return out
                    elif shares % MAIN_LOT_SHARES != 0:
                        out.reject_code = REJECT_LOT_SIZE
                        return out
            elif is_star:
                if shares < STAR_MIN_SHARES:
                    out.reject_code = REJECT_LOT_SIZE
                    return out
            elif shares % MAIN_LOT_SHARES != 0:
                out.reject_code = REJECT_LOT_SIZE
                return out

            if limit_down > 0 and price <= limit_down + LIMIT_EPS_MICRO:
                out.reject_code = REJECT_LIMIT_DOWN
                return out
            if tot <= 0:
                out.reject_code = REJECT_NO_POSITION
                return out
            if shares > sellable:
                out.reject_code = REJECT_T_PLUS_1
                return out

            raw_gross = _compute_raw_gross_cents(price, shares)
            gross = _compute_slipped_gross_cents(price, shares, int(self.fees.slippage_scaled), False)
            slippage = raw_gross - gross
            commission = max(
                int(self.fees.min_commission_cents),
                _compute_rate_cents(gross, int(self.fees.commission_rate_scaled)),
            )
            stamp_tax = _compute_rate_cents(gross, int(self.fees.stamp_tax_sell_scaled))
            net_proceeds = gross - commission - stamp_tax

            if shares == tot:
                released_cost = self.cost_basis_cents[s]
            else:
                released_cost = _round_div_half_up(self.cost_basis_cents[s] * shares, tot)
            pnl_delta = net_proceeds - released_cost

            self.cash_cents += net_proceeds
            self.realized_pnl_cents += pnl_delta
            self.total_shares[s] -= shares
            self.sellable_shares[s] -= shares
            self.cost_basis_cents[s] -= released_cost
            if self.total_shares[s] == 0:
                self.peak_price_micro[s] = 0
                self.pending_sell_reason[s] = 0
                self.prune_closed()

            out.filled_shares = shares
            out.gross_cents = gross
            out.slippage_cents = slippage
            out.commission_cents = commission
            out.stamp_tax_cents = stamp_tax
            out.net_cash_delta_cents = net_proceeds
            out.realized_pnl_delta_cents = pnl_delta
            return out

        out.reject_code = REJECT_LOT_SIZE
        return out

    def compute_equity_with_exec_prices(self, mv: KernelMarketData, day_idx: int) -> int:
        market_value = 0
        for s in self.active_syms:
            tot = self.total_shares[s]
            if tot <= 0:
                continue
            b_idx = mv.get_bar_idx(day_idx, s)
            if b_idx >= 0 and mv.bar_exec_price_micro[b_idx] > 0:
                market_value += _compute_raw_gross_cents(int(mv.bar_exec_price_micro[b_idx]), tot)
            else:
                market_value += self.cost_basis_cents[s]
        return self.cash_cents + market_value

    def update_eod_peaks_and_snapshot(
        self, mv: KernelMarketData, day_idx: int, ca_applied: int, div_cash: int
    ) -> CDailyNav:
        market_value = 0
        missing_count = 0
        pos_count = 0
        for s in self.active_syms:
            tot = self.total_shares[s]
            if tot <= 0:
                continue
            pos_count += 1
            b_idx = mv.get_bar_idx(day_idx, s)
            if b_idx >= 0 and mv.bar_suspended[b_idx] == 0 and mv.bar_close_price_micro[b_idx] > 0:
                close_px = int(mv.bar_close_price_micro[b_idx])
                high_px = int(mv.bar_high_price_micro[b_idx])
                peak_cand = max(high_px, close_px) if high_px > 0 else close_px
                if peak_cand > self.peak_price_micro[s]:
                    self.peak_price_micro[s] = peak_cand
                market_value += _compute_raw_gross_cents(close_px, tot)
            else:
                missing_count += 1
                market_value += self.cost_basis_cents[s]
        equity = self.cash_cents + market_value
        unrealized = equity - self.initial_cash_cents - self.realized_pnl_cents
        return CDailyNav(
            day_idx=day_idx,
            missing_price_count=missing_count,
            positions_count=pos_count,
            corp_actions_applied=ca_applied,
            cash_cents=self.cash_cents,
            market_value_cents=market_value,
            equity_cents=equity,
            realized_pnl_cents=self.realized_pnl_cents,
            unrealized_pnl_cents=unrealized,
            dividend_cash_cents=div_cash,
        )


def _resolve_backend(backend: str) -> tuple[str, ctypes.CDLL | None]:
    norm = backend.strip().lower()
    if norm in ("rust", "rust_cdylib"):
        lib = load_rust_library()
        if lib is None:
            raise RuntimeError(
                "请求使用 Rust 加速核，但动态库尚未编译或无法加载；请先调用 build_rust_kernel() 编译"
            )
        return "rust_cdylib", lib
    if norm == "python":
        return "python", None
    if norm == "auto":
        lib = load_rust_library()
        return ("rust_cdylib", lib) if lib is not None else ("python", None)
    raise ValueError(f"不支持的回测撮合后端: {backend!r}（仅支持 'auto' / 'rust' / 'python'）")


def run_orders_kernel(
    market: KernelMarketData,
    orders: Sequence[KernelOrderSpec],
    *,
    initial_cash_cents: int,
    fees: FeeConfig,
    corp_actions: Sequence[KernelCorpActionSpec] = (),
    symbol_migrations: Sequence[KernelSymbolMigrationSpec] = (),
    backend: str = "auto",
    max_daily_amount_participation_pct: float | None = None,
) -> KernelRunOutput:
    """运行显式订单流整数分撮合核（自动选 Rust C-ABI 或显式回退纯 Python 同契约核）。"""
    t0 = time_mod.monotonic()
    cap_pct = validate_participation_pct(max_daily_amount_participation_pct)
    cap_micro = to_micro(cap_pct) if cap_pct is not None else 0
    actual_backend, lib = _resolve_backend(backend)
    c_fees = _fee_to_c(fees)
    ca_buf, n_ca = _pack_corp_actions(corp_actions)
    mig_buf, n_mig = _pack_symbol_migrations(symbol_migrations)
    n_orders = len(orders)

    c_orders_in = (COrderInput * n_orders)() if n_orders > 0 else ctypes.POINTER(COrderInput)()
    for i, o in enumerate(orders):
        side_i = SIDE_BUY if o.side == "buy" else (SIDE_SELL if o.side == "sell" else 0)
        c_orders_in[i] = COrderInput(
            day_idx=int(o.day_idx),
            sym_idx=int(o.sym_idx),
            side=side_i,
            reserved=0,
            shares=int(o.shares),
            max_price_micro=to_micro(o.max_price),
        )

    if market.n_days == 0:
        zero_day_trades: list[BacktestTradeRecord] = []
        for i in range(n_orders):
            oi = c_orders_in[i]
            code = (
                REJECT_UNKNOWN_SYMBOL
                if (int(oi.sym_idx) < 0 or int(oi.sym_idx) >= market.n_symbols)
                else REJECT_NON_TRADING_DAY
            )
            zero_day_trades.append(
                _c_order_out_to_record(
                    COrderOutput(
                        day_idx=int(oi.day_idx),
                        sym_idx=int(oi.sym_idx),
                        side=int(oi.side),
                        reject_code=code,
                        requested_shares=int(oi.shares),
                    ),
                    market.dates,
                    market.symbols,
                    note=orders[i].note,
                )
            )
        return KernelRunOutput(
            backend=actual_backend,
            nav_points=[],
            trades=zero_day_trades,
            elapsed_sec=round(time_mod.monotonic() - t0, 6),
        )

    if actual_backend == "rust_cdylib" and lib is not None:
        ptrs = _market_pointers(market)
        c_orders_out = (COrderOutput * n_orders)() if n_orders > 0 else ctypes.POINTER(COrderOutput)()
        c_nav_out = (CDailyNav * market.n_days)()
        rc = int(
            lib.quant_bt_run_orders(
                ctypes.c_int64(initial_cash_cents),
                ctypes.byref(c_fees),
                ctypes.c_int64(cap_micro),
                ctypes.c_uint32(market.n_days),
                ctypes.c_uint32(market.n_symbols),
                ptrs[0],
                ptrs[1],
                ptrs[2],
                ctypes.c_uint32(market.n_bars),
                ptrs[3],
                ptrs[4],
                ptrs[5],
                ptrs[6],
                ptrs[7],
                ptrs[8],
                ptrs[9],
                ptrs[10],
                ca_buf,
                ctypes.c_uint32(n_ca),
                mig_buf,
                ctypes.c_uint32(n_mig),
                c_orders_in,
                ctypes.c_uint32(n_orders),
                c_orders_out,
                c_nav_out,
            )
        )
        if rc != 0:
            raise RuntimeError(f"Rust quant_bt_run_orders 执行失败 rc={rc}")
        nav_pts = [_c_nav_to_point(c_nav_out[d], market.dates, initial_cash_cents) for d in range(market.n_days)]
        trade_recs = [
            _c_order_out_to_record(c_orders_out[i], market.dates, market.symbols, note=orders[i].note)
            for i in range(n_orders)
        ]
        return KernelRunOutput(
            backend="rust_cdylib",
            nav_points=nav_pts,
            trades=trade_recs,
            elapsed_sec=round(time_mod.monotonic() - t0, 6),
        )

    # Pure Python identical integer kernel
    ca_by_day: list[list[CCorpAction]] = [[] for _ in range(market.n_days)]
    for i in range(n_ca):
        ca = ca_buf[i]
        if 0 <= int(ca.day_idx) < market.n_days:
            ca_by_day[int(ca.day_idx)].append(ca)

    mig_by_day: list[list[CSymbolMigration]] = [[] for _ in range(market.n_days)]
    for i in range(n_mig):
        mig = mig_buf[i]
        if 0 <= int(mig.day_idx) < market.n_days:
            mig_by_day[int(mig.day_idx)].append(mig)

    orders_by_day: list[list[int]] = [[] for _ in range(market.n_days)]
    py_out: list[COrderOutput | None] = [None] * n_orders
    for i in range(n_orders):
        oi = c_orders_in[i]
        if 0 <= int(oi.day_idx) < market.n_days:
            orders_by_day[int(oi.day_idx)].append(i)
        else:
            code = REJECT_UNKNOWN_SYMBOL if (int(oi.sym_idx) < 0 or int(oi.sym_idx) >= market.n_symbols) else REJECT_NON_TRADING_DAY
            py_out[i] = COrderOutput(
                day_idx=int(oi.day_idx),
                sym_idx=int(oi.sym_idx),
                side=int(oi.side),
                reject_code=code,
                requested_shares=int(oi.shares),
            )

    eng = _PyEngineState(initial_cash_cents, c_fees, market.n_symbols)
    nav_pts_py: list[BacktestNavPoint] = []
    for d in range(market.n_days):
        ca_applied = 0
        div_cash = 0
        if market.day_is_trading[d] != 0:
            eng.rollover_day()
            for mig in mig_by_day[d]:
                eng.apply_symbol_migration(mig)
            for ca in ca_by_day[d]:
                applied, inflow = eng.apply_corp_action(ca)
                if applied:
                    ca_applied += 1
                    div_cash += inflow
        for oi_idx in orders_by_day[d]:
            py_out[oi_idx] = eng.execute_order(market, c_orders_in[oi_idx], cap_micro)
        c_nav = eng.update_eod_peaks_and_snapshot(market, d, ca_applied, div_cash)
        nav_pts_py.append(_c_nav_to_point(c_nav, market.dates, initial_cash_cents))

    trade_recs_py = [
        _c_order_out_to_record(py_out[i], market.dates, market.symbols, note=orders[i].note)  # type: ignore[arg-type]
        for i in range(n_orders)
    ]
    return KernelRunOutput(
        backend="python",
        nav_points=nav_pts_py,
        trades=trade_recs_py,
        elapsed_sec=round(time_mod.monotonic() - t0, 6),
    )


def run_rebalance_kernel(
    market: KernelMarketData,
    signals: Sequence[KernelSignalSpec],
    rules: RebalanceRules,
    *,
    initial_cash_cents: int,
    fees: FeeConfig,
    corp_actions: Sequence[KernelCorpActionSpec] = (),
    symbol_migrations: Sequence[KernelSymbolMigrationSpec] = (),
    backend: str = "auto",
) -> KernelRunOutput:
    """运行多日动态权益调仓整数分撮合核（Rust C-ABI 优先，未编译回退纯 Python 核）。"""
    t0 = time_mod.monotonic()
    actual_backend, lib = _resolve_backend(backend)
    c_fees = _fee_to_c(fees)
    c_rebal = _rebal_to_c(rules)
    ca_buf, n_ca = _pack_corp_actions(corp_actions)
    mig_buf, n_mig = _pack_symbol_migrations(symbol_migrations)
    n_sigs = len(signals)

    c_sigs = (CSignalInput * n_sigs)() if n_sigs > 0 else ctypes.POINTER(CSignalInput)()
    for i, sig in enumerate(signals):
        c_sigs[i] = CSignalInput(
            day_idx=int(sig.day_idx),
            sym_idx=int(sig.sym_idx),
            target_weight_scaled=to_micro(sig.target_weight_pct),
            max_price_micro=to_micro(sig.max_price),
        )

    if market.n_days == 0:
        return KernelRunOutput(
            backend=actual_backend,
            nav_points=[],
            trades=[],
            elapsed_sec=round(time_mod.monotonic() - t0, 6),
        )

    if actual_backend == "rust_cdylib" and lib is not None:
        ptrs = _market_pointers(market)
        cap = max(256, n_sigs * 2 + market.n_days * 2)
        c_nav_out = (CDailyNav * market.n_days)()
        for _ in range(2):
            c_orders_out = (COrderOutput * cap)()
            c_reasons_out = (ctypes.c_int32 * cap)()
            out_count = ctypes.c_uint32(0)
            rc = int(
                lib.quant_bt_run_rebalance(
                    ctypes.c_int64(initial_cash_cents),
                    ctypes.byref(c_fees),
                    ctypes.byref(c_rebal),
                    ctypes.c_uint32(market.n_days),
                    ctypes.c_uint32(market.n_symbols),
                    ptrs[0],
                    ptrs[1],
                    ptrs[2],
                    ctypes.c_uint32(market.n_bars),
                    ptrs[3],
                    ptrs[4],
                    ptrs[5],
                    ptrs[6],
                    ptrs[7],
                    ptrs[8],
                    ptrs[9],
                    ptrs[10],
                    ca_buf,
                    ctypes.c_uint32(n_ca),
                    mig_buf,
                    ctypes.c_uint32(n_mig),
                    c_sigs,
                    ctypes.c_uint32(n_sigs),
                    c_orders_out,
                    c_reasons_out,
                    ctypes.c_uint32(cap),
                    ctypes.byref(out_count),
                    c_nav_out,
                )
            )
            if rc != 0:
                raise RuntimeError(f"Rust quant_bt_run_rebalance 执行失败 rc={rc}")
            actual_n = int(out_count.value)
            if actual_n <= cap:
                nav_pts = [
                    _c_nav_to_point(c_nav_out[d], market.dates, initial_cash_cents)
                    for d in range(market.n_days)
                ]
                trades = [
                    _c_order_out_to_record(
                        c_orders_out[i],
                        market.dates,
                        market.symbols,
                        note=PENDING_SELL_RETRY_NOTE
                        if int(c_reasons_out[i]) == REASON_PENDING_SELL_RETRY
                        else "",
                    )
                    for i in range(actual_n)
                ]
                return KernelRunOutput(
                    backend="rust_cdylib",
                    nav_points=nav_pts,
                    trades=trades,
                    elapsed_sec=round(time_mod.monotonic() - t0, 6),
                )
            cap = actual_n + 64
        raise RuntimeError("Rust quant_bt_run_rebalance 输出缓冲区扩容失败")

    # Pure Python identical integer kernel
    ca_by_day: list[list[CCorpAction]] = [[] for _ in range(market.n_days)]
    for i in range(n_ca):
        ca = ca_buf[i]
        if 0 <= int(ca.day_idx) < market.n_days:
            ca_by_day[int(ca.day_idx)].append(ca)

    mig_by_day: list[list[CSymbolMigration]] = [[] for _ in range(market.n_days)]
    for i in range(n_mig):
        mig = mig_buf[i]
        if 0 <= int(mig.day_idx) < market.n_days:
            mig_by_day[int(mig.day_idx)].append(mig)

    sig_by_day: list[list[CSignalInput]] = [[] for _ in range(market.n_days)]
    for i in range(n_sigs):
        sg = c_sigs[i]
        if 0 <= int(sg.day_idx) < market.n_days:
            sig_by_day[int(sg.day_idx)].append(sg)

    eng = _PyEngineState(initial_cash_cents, c_fees, market.n_symbols)
    nav_pts_py: list[BacktestNavPoint] = []
    emitted_out: list[tuple[COrderOutput, str]] = []

    sl_bps = int(c_rebal.stop_loss_bps)
    tp_bps = int(c_rebal.take_profit_bps)
    ta_bps = int(c_rebal.trailing_activate_bps)
    td_bps = int(c_rebal.trailing_drawdown_bps)
    max_pos = int(c_rebal.max_positions)
    sell_rot = int(c_rebal.sell_not_in_target) != 0
    carry_pending = int(c_rebal.carry_pending_sells) != 0

    def _trunc_div(a: int, b: int) -> int:
        # Match Rust integer division toward zero
        if a >= 0:
            return a // b
        return -((-a) // b)

    for d in range(market.n_days):
        if market.day_is_trading[d] == 0:
            c_nav = eng.update_eod_peaks_and_snapshot(market, d, 0, 0)
            nav_pts_py.append(_c_nav_to_point(c_nav, market.dates, initial_cash_cents))
            continue

        eng.rollover_day()
        for mig in mig_by_day[d]:
            eng.apply_symbol_migration(mig)
        ca_applied = 0
        div_cash = 0
        for ca in ca_by_day[d]:
            applied, inflow = eng.apply_corp_action(ca)
            if applied:
                ca_applied += 1
                div_cash += inflow

        exited_today: set[int] = set()
        attempted_exit_today: set[int] = set()
        had_blocked_sell_today = False

        # 0. Retry carry-over pending sells (ascending sym_idx, after migration + corp actions)
        if carry_pending and eng.active_syms:
            for s in list(eng.active_syms):
                if eng.pending_sell_reason[s] == 0:
                    continue
                if eng.total_shares[s] <= 0:
                    eng.pending_sell_reason[s] = 0
                    continue
                sellable = eng.sellable_shares[s]
                if sellable <= 0:
                    continue
                ord_in = COrderInput(
                    day_idx=d,
                    sym_idx=s,
                    side=SIDE_SELL,
                    reserved=0,
                    shares=sellable,
                    max_price_micro=0,
                )
                res = eng.execute_order(market, ord_in)
                emitted_out.append((res, PENDING_SELL_RETRY_NOTE))
                if int(res.reject_code) == REJECT_NONE and int(res.filled_shares) > 0:
                    if eng.total_shares[s] == 0:
                        eng.pending_sell_reason[s] = 0
                    exited_today.add(s)
                    attempted_exit_today.add(s)
                else:
                    if int(res.reject_code) in (REJECT_LIMIT_DOWN, REJECT_SUSPENDED):
                        had_blocked_sell_today = True
                    attempted_exit_today.add(s)

        day_sigs = sig_by_day[d]
        has_rebal = bool(day_sigs)
        target_set = {
            int(sg.sym_idx) for sg in day_sigs if 0 <= int(sg.sym_idx) < market.n_symbols
        }

        for s in list(eng.active_syms):
            if carry_pending and s in attempted_exit_today:
                continue
            tot = eng.total_shares[s]
            sellable = eng.sellable_shares[s]
            if tot <= 0 or sellable <= 0:
                continue
            should_exit = sell_rot and has_rebal and (s not in target_set)
            if not should_exit:
                b_idx = mv_bar = market.get_bar_idx(d, s)
                if (
                    mv_bar >= 0
                    and market.bar_suspended[b_idx] == 0
                    and market.bar_exec_price_micro[b_idx] > 0
                    and eng.cost_basis_cents[s] > 0
                ):
                    exec_px = int(market.bar_exec_price_micro[b_idx])
                    avg_cost_micro = _round_div_half_up(eng.cost_basis_cents[s] * 10_000, tot)
                    if avg_cost_micro > 0:
                        ret_bps = _trunc_div((exec_px - avg_cost_micro) * 10_000, avg_cost_micro)
                        if sl_bps < 0 and ret_bps <= sl_bps:
                            should_exit = True
                        elif tp_bps > 0 and ret_bps >= tp_bps:
                            should_exit = True
                        elif ta_bps > 0 and td_bps > 0:
                            peak_px = max(eng.peak_price_micro[s], exec_px)
                            if peak_px > 0:
                                peak_gain_bps = _trunc_div((peak_px - avg_cost_micro) * 10_000, avg_cost_micro)
                                dd_bps = _trunc_div((exec_px - peak_px) * 10_000, peak_px)
                                if peak_gain_bps >= ta_bps and dd_bps <= -td_bps:
                                    should_exit = True

            if should_exit:
                ord_in = COrderInput(
                    day_idx=d,
                    sym_idx=s,
                    side=SIDE_SELL,
                    reserved=0,
                    shares=sellable,
                    max_price_micro=0,
                )
                res = eng.execute_order(market, ord_in)
                emitted_out.append((res, ""))
                if int(res.reject_code) == REJECT_NONE and int(res.filled_shares) > 0:
                    if eng.total_shares[s] == 0:
                        eng.pending_sell_reason[s] = 0
                    exited_today.add(s)
                elif int(res.reject_code) in (REJECT_LIMIT_DOWN, REJECT_SUSPENDED):
                    had_blocked_sell_today = True
                    if carry_pending:
                        eng.pending_sell_reason[s] = 1
                        attempted_exit_today.add(s)

        for sg in day_sigs:
            s = int(sg.sym_idx)
            if s < 0 or s >= market.n_symbols:
                continue
            if eng.total_shares[s] > 0 or s in exited_today:
                continue
            if max_pos > 0 and len(eng.active_syms) >= max_pos:
                break
            w_scaled = int(sg.target_weight_scaled)
            if w_scaled <= 0:
                continue
            is_star = market.is_star(s)
            min_sh = STAR_MIN_SHARES if is_star else MAIN_LOT_SHARES
            b_idx = market.get_bar_idx(d, s)
            if b_idx >= 0 and market.bar_suspended[b_idx] == 0 and market.bar_exec_price_micro[b_idx] > 0:
                eq = eng.compute_equity_with_exec_prices(market, d)
                sh = _compute_target_buy_shares(
                    eq, w_scaled, int(market.bar_exec_price_micro[b_idx]), is_star=is_star
                )
                if sh < min_sh:
                    continue
            else:
                sh = min_sh

            ord_in = COrderInput(
                day_idx=d,
                sym_idx=s,
                side=SIDE_BUY,
                reserved=0,
                shares=sh,
                max_price_micro=int(sg.max_price_micro),
            )
            res = eng.execute_order(market, ord_in, int(c_rebal.max_participation_pct_micro))
            if int(res.reject_code) == REJECT_INSUFFICIENT_CASH and had_blocked_sell_today:
                res.reject_code = REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL
            emitted_out.append((res, ""))

        c_nav = eng.update_eod_peaks_and_snapshot(market, d, ca_applied, div_cash)
        nav_pts_py.append(_c_nav_to_point(c_nav, market.dates, initial_cash_cents))

    trades_py = [
        _c_order_out_to_record(o, market.dates, market.symbols, note=note)
        for o, note in emitted_out
    ]
    return KernelRunOutput(
        backend="python",
        nav_points=nav_pts_py,
        trades=trades_py,
        elapsed_sec=round(time_mod.monotonic() - t0, 6),
    )


def _buffered_reason_note(reason_code: int, buffer_size: int, max_per_industry: int) -> str:
    if reason_code == BUF_REASON_STOP_LOSS:
        return "硬止损退出"
    if reason_code == BUF_REASON_TRAILING_STOP:
        return "移动止盈退出"
    if reason_code == BUF_REASON_FLAT_EXIT:
        return "择时空仓清仓退出"
    if reason_code == BUF_REASON_BUFFER_EXIT:
        return f"跌出前 {buffer_size} 名缓冲区退出"
    if reason_code == BUF_REASON_INDUSTRY_EXIT:
        return f"超出单行业上限 {max_per_industry} 只退出"
    if reason_code == REASON_PENDING_SELL_RETRY:
        return PENDING_SELL_RETRY_NOTE
    if reason_code >= BUF_REASON_BUY_RANK_BASE:
        return f"缓冲区第{reason_code - BUF_REASON_BUY_RANK_BASE}名买入"
    return ""


def run_buffered_rebalance_rust(
    lib: ctypes.CDLL,
    market: KernelMarketData,
    c_sigs: Any,
    n_sigs: int,
    day_max_positions: Sequence[int],
    c_cfg: CBufferedRebalanceConfig,
    *,
    initial_cash_cents: int,
    c_fees: CFeeConfig,
    ca_buf: Any,
    n_ca: int,
    mig_buf: Any = None,
    n_mig: int = 0,
    t0: float,
) -> KernelRunOutput:
    """调用已加载的 Rust C-ABI `quant_bt_run_buffered_rebalance` 核并还原标准净值与成交记录。"""
    if market.n_days == 0:
        return KernelRunOutput(
            backend="rust_cdylib",
            nav_points=[],
            trades=[],
            elapsed_sec=round(time_mod.monotonic() - t0, 6),
        )

    ptrs = _market_pointers(market)
    day_max_buf = (ctypes.c_int32 * market.n_days)(*(int(x) for x in day_max_positions))
    c_nav_out = (CDailyNav * market.n_days)()
    eff_mig_buf = mig_buf if (mig_buf is not None and n_mig > 0) else ctypes.POINTER(CSymbolMigration)()
    eff_n_mig = int(n_mig) if (mig_buf is not None and n_mig > 0) else 0
    cap = max(256, n_sigs * 2 + market.n_days * 4)
    buf_n = max(1, int(c_cfg.buffer_size))
    max_ind = max(0, int(c_cfg.max_per_industry))

    for _ in range(2):
        c_orders_out = (COrderOutput * cap)()
        c_reasons_out = (ctypes.c_int32 * cap)()
        out_count = ctypes.c_uint32(0)
        rc = int(
            lib.quant_bt_run_buffered_rebalance(
                ctypes.c_int64(initial_cash_cents),
                ctypes.byref(c_fees),
                ctypes.byref(c_cfg),
                ctypes.c_uint32(market.n_days),
                ctypes.c_uint32(market.n_symbols),
                ptrs[0],
                ptrs[1],
                day_max_buf,
                ptrs[2],
                ctypes.c_uint32(market.n_bars),
                ptrs[3],
                ptrs[4],
                ptrs[5],
                ptrs[6],
                ptrs[7],
                ptrs[8],
                ptrs[9],
                ptrs[10],
                ca_buf,
                ctypes.c_uint32(n_ca),
                eff_mig_buf,
                ctypes.c_uint32(eff_n_mig),
                c_sigs,
                ctypes.c_uint32(n_sigs),
                c_orders_out,
                c_reasons_out,
                ctypes.c_uint32(cap),
                ctypes.byref(out_count),
                c_nav_out,
            )
        )
        if rc != 0:
            raise RuntimeError(f"Rust quant_bt_run_buffered_rebalance 执行失败 rc={rc}")
        actual_n = int(out_count.value)
        if actual_n <= cap:
            nav_pts = [
                _c_nav_to_point(c_nav_out[d], market.dates, initial_cash_cents)
                for d in range(market.n_days)
            ]
            trades = [
                _c_order_out_to_record(
                    c_orders_out[i],
                    market.dates,
                    market.symbols,
                    note=_buffered_reason_note(int(c_reasons_out[i]), buf_n, max_ind),
                )
                for i in range(actual_n)
            ]
            return KernelRunOutput(
                backend="rust_cdylib",
                nav_points=nav_pts,
                trades=trades,
                elapsed_sec=round(time_mod.monotonic() - t0, 6),
            )
        cap = actual_n + 64
    raise RuntimeError("Rust quant_bt_run_buffered_rebalance 输出缓冲区扩容失败")


def sequential_orthogonalize(
    matrix: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-10,
    backend: str = "auto",
) -> tuple[list[list[float]], list[dict[str, Any]], str]:
    """对有限浮点矩阵按列顺序正交化（含截距项；Rust C-ABI 优先，同契约纯 Python 回退）。"""
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(float(tolerance))
        or float(tolerance) < 0.0
    ):
        raise ValueError(f"tolerance 必须为非负有限浮点数: {tolerance!r}")
    tol = float(tolerance)

    actual_backend, lib = _resolve_backend(backend)
    n = len(matrix)
    if n == 0:
        return [], [], actual_backend
    k = len(matrix[0])
    for row_idx, row in enumerate(matrix):
        if len(row) != k:
            raise ValueError(f"matrix 第 {row_idx} 行长度 ({len(row)}) 与首行长度 ({k}) 不一致")
    if k == 0:
        return [[] for _ in range(n)], [], actual_backend

    if actual_backend == "rust_cdylib" and lib is not None:
        try:
            flat_in = array("d", chain.from_iterable(matrix))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"matrix 包含非数值元素: {exc}") from exc

        total = n * k
        flat_out = array("d", [0.0]) * total
        in_p = (ctypes.c_double * total).from_buffer(flat_in)
        out_p = (ctypes.c_double * total).from_buffer(flat_out)
        diag_buf = (COrthColumnDiag * k)()

        rc = int(
            lib.quant_bt_sequential_orthogonalize(
                ctypes.c_uint32(n),
                ctypes.c_uint32(k),
                in_p,
                ctypes.c_double(tol),
                out_p,
                diag_buf,
            )
        )
        if rc == -3:
            raise ValueError("matrix 存在非有限值（NaN/Inf）")
        if rc != 0:
            raise RuntimeError(f"Rust quant_bt_sequential_orthogonalize 执行失败 rc={rc}")

        flat_list = flat_out.tolist()
        orth_rows = [flat_list[i * k : (i + 1) * k] for i in range(n)]
        diags = [
            {
                "col_idx": j,
                "original_variance": float(diag_buf[j].original_variance),
                "residual_variance": float(diag_buf[j].residual_variance),
                "variance_retained": float(diag_buf[j].variance_retained),
                "r_squared": float(diag_buf[j].r_squared),
                "is_collinear": int(diag_buf[j].is_collinear) != 0,
            }
            for j in range(k)
        ]
        return orth_rows, diags, "rust_cdylib"

    orth_rows, diags = _sequential_orthogonalize_py(matrix, tolerance=tol)
    return orth_rows, diags, "python"
