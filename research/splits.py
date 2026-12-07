"""严格时序三段切分（Train / Valid / Test(OOS)）与净化隔离带（embargo_days）防泄漏校验。

本模块仅提供严格时间升序切分，绝不提供随机 K-Fold 切分，纯标准库零 polars 导入。
"""

from __future__ import annotations

from datetime import date
from typing import Sequence

from data.fields import parse_iso_date
from research.models import ResearchError, SplitWindow, TemporalSplit


def _normalize_trading_days(trading_days: Sequence[str | date]) -> list[str]:
    if not trading_days:
        raise ResearchError("trading_days 不能为空，无法构建时序切分")
    parsed: list[str] = []
    seen: set[str] = set()
    for raw in trading_days:
        iso = parse_iso_date(raw, "trading_day").isoformat()
        if iso not in seen:
            seen.add(iso)
            parsed.append(iso)
    parsed.sort()
    return parsed


def _validate_positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ResearchError(f"{name} 必须为 >= {minimum} 的整数，收到: {value!r}")
    return value


def build_temporal_split(
    trading_days: Sequence[str | date],
    *,
    forward_horizon: int = 5,
    embargo_days: int | None = None,
    train_ratio: float = 0.60,
    valid_ratio: float = 0.20,
    test_ratio: float = 0.20,
    train_start: str | date | None = None,
    train_end: str | date | None = None,
    valid_start: str | date | None = None,
    valid_end: str | date | None = None,
    test_start: str | date | None = None,
    test_end: str | date | None = None,
    min_split_days: int | None = None,
) -> TemporalSplit:
    """构建严格时间升序、互不重叠且插入净化隔离带的 Train / Valid / Test(OOS) 切分。

    支持两种模式：
    1. 显式日期模式（提供 `train_end` 或 `valid_start`/`valid_end`/`test_start`）：
       - 强制校验日期升序无重叠；
       - 若显式给出 `valid_start` / `test_start`，强制校验相邻切分间至少隔开 `embargo_days` 个交易日；
       - 若仅给出 `train_end` 与 `valid_end`，则自动跳过 `embargo_days` 个交易日确定下一段起点。
    2. 交易日比例模式（默认 `0.60 / 0.20 / 0.20`）：
       - 先扣除两段 `embargo_days` 隔离带，再按比例分配交易日，确保零边界泄漏。
    """
    horizon = _validate_positive_int(forward_horizon, "forward_horizon", minimum=1)
    embargo = horizon if embargo_days is None else _validate_positive_int(embargo_days, "embargo_days", minimum=1)
    if embargo < horizon:
        raise ResearchError(
            f"隔离带 embargo_days ({embargo}) 必须 >= forward_horizon ({horizon})，"
            "否则前向收益标签会跨切分边界泄漏未来收益"
        )

    days = _normalize_trading_days(trading_days)
    min_days = (
        _validate_positive_int(min_split_days, "min_split_days", minimum=horizon + 1)
        if min_split_days is not None
        else max(horizon + 2, 10)
    )

    explicit_args = (train_start, train_end, valid_start, valid_end, test_start, test_end)
    if any(arg is not None for arg in explicit_args):
        split = _build_explicit_split(
            days,
            horizon=horizon,
            embargo=embargo,
            min_days=min_days,
            train_start=train_start,
            train_end=train_end,
            valid_start=valid_start,
            valid_end=valid_end,
            test_start=test_start,
            test_end=test_end,
        )
    else:
        split = _build_ratio_split(
            days,
            horizon=horizon,
            embargo=embargo,
            min_days=min_days,
            train_ratio=train_ratio,
            valid_ratio=valid_ratio,
            test_ratio=test_ratio,
        )

    validate_temporal_split(split, days)
    return split


def _build_ratio_split(
    days: list[str],
    *,
    horizon: int,
    embargo: int,
    min_days: int,
    train_ratio: float,
    valid_ratio: float,
    test_ratio: float,
) -> TemporalSplit:
    for name, val in (
        ("train_ratio", train_ratio),
        ("valid_ratio", valid_ratio),
        ("test_ratio", test_ratio),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) <= 0:
            raise ResearchError(f"{name} 必须为正数，收到: {val!r}")
    ratio_sum = float(train_ratio) + float(valid_ratio) + float(test_ratio)
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ResearchError(f"train_ratio + valid_ratio + test_ratio 必须等于 1.0，当前之和为 {ratio_sum:.6f}")

    n_total = len(days)
    required_total = 3 * min_days + 2 * embargo
    if n_total < required_total:
        raise ResearchError(
            f"样本交易日数不足：当前 {n_total} 日，三段切分（每段至少 {min_days} 日）"
            f"加两段隔离带（2 × {embargo} 日）至少需要 {required_total} 个交易日"
        )

    usable = n_total - 2 * embargo
    n_train = max(min_days, int(round(usable * float(train_ratio))))
    n_valid = max(min_days, int(round(usable * float(valid_ratio))))
    n_test = usable - n_train - n_valid

    if n_test < min_days:
        deficit = min_days - n_test
        # 优先从最长的分段回拨，保证每段均满足 min_days
        for _ in range(deficit):
            if n_train >= n_valid and n_train > min_days:
                n_train -= 1
                n_test += 1
            elif n_valid > min_days:
                n_valid -= 1
                n_test += 1
            else:
                raise ResearchError(f"无法在满足每段 >= {min_days} 日与隔离带 {embargo} 日的约束下切分样本")

    p1 = n_train
    p2 = p1 + embargo
    p3 = p2 + n_valid
    p4 = p3 + embargo

    train_days = tuple(days[0:p1])
    emb_tv = tuple(days[p1:p2])
    valid_days = tuple(days[p2:p3])
    emb_vt = tuple(days[p3:p4])
    test_days = tuple(days[p4:])

    return TemporalSplit(
        train=SplitWindow(
            name="train",
            start_date=train_days[0],
            end_date=train_days[-1],
            trading_days=train_days,
        ),
        valid=SplitWindow(
            name="valid",
            start_date=valid_days[0],
            end_date=valid_days[-1],
            trading_days=valid_days,
        ),
        test=SplitWindow(
            name="test",
            start_date=test_days[0],
            end_date=test_days[-1],
            trading_days=test_days,
        ),
        forward_horizon=horizon,
        embargo_days=embargo,
        train_valid_embargo=emb_tv,
        valid_test_embargo=emb_vt,
        total_trading_days=n_total,
    )


def _parse_opt_date(val: str | date | None, field_name: str) -> str | None:
    if val is None:
        return None
    return parse_iso_date(val, field_name).isoformat()


def _build_explicit_split(
    days: list[str],
    *,
    horizon: int,
    embargo: int,
    min_days: int,
    train_start: str | date | None,
    train_end: str | date | None,
    valid_start: str | date | None,
    valid_end: str | date | None,
    test_start: str | date | None,
    test_end: str | date | None,
) -> TemporalSplit:
    tr_s = _parse_opt_date(train_start, "train_start") or days[0]
    tr_e = _parse_opt_date(train_end, "train_end")
    va_s = _parse_opt_date(valid_start, "valid_start")
    va_e = _parse_opt_date(valid_end, "valid_end")
    te_s = _parse_opt_date(test_start, "test_start")
    te_e = _parse_opt_date(test_end, "test_end") or days[-1]

    if tr_e is None or va_e is None:
        raise ResearchError("显式日期切分模式至少须提供 train_end 与 valid_end")

    # 先对已提供的显式边界做严格顺序与非重叠校验
    if tr_s > tr_e:
        raise ResearchError(f"Train 起止日期倒置: {tr_s} > {tr_e}")
    if va_s is not None:
        if tr_e >= va_s:
            raise ResearchError(f"Train 与 Valid 存在重叠或倒置: train_end={tr_e} >= valid_start={va_s}")
        if va_s > va_e:
            raise ResearchError(f"Valid 起止日期倒置: {va_s} > {va_e}")
    if tr_e >= va_e:
        raise ResearchError(f"Train 结束日不能晚于或等于 Valid 结束日: {tr_e} >= {va_e}")
    if te_s is not None:
        if va_e >= te_s:
            raise ResearchError(f"Valid 与 Test 存在重叠或倒置: valid_end={va_e} >= test_start={te_s}")
        if te_s > te_e:
            raise ResearchError(f"Test 起止日期倒置: {te_s} > {te_e}")
    if va_e >= te_e:
        raise ResearchError(f"Valid 结束日不能晚于或等于 Test 结束日: {va_e} >= {te_e}")

    day_to_idx = {d: i for i, d in enumerate(days)}

    train_days = [d for d in days if tr_s <= d <= tr_e]
    if len(train_days) < min_days:
        raise ResearchError(f"Train 窗口交易日不足：仅 {len(train_days)} 日，至少需要 {min_days} 日")
    tr_end_idx = day_to_idx[train_days[-1]]

    if va_s is None:
        va_start_idx = tr_end_idx + embargo + 1
        if va_start_idx >= len(days):
            raise ResearchError("Train 结束后扣除隔离带已无剩余交易日供 Valid/Test 使用")
        va_s_eff = days[va_start_idx]
    else:
        va_s_eff = va_s

    valid_days = [d for d in days if va_s_eff <= d <= va_e]
    if len(valid_days) < min_days:
        raise ResearchError(f"Valid 窗口交易日不足：仅 {len(valid_days)} 日，至少需要 {min_days} 日")

    va_first_idx = day_to_idx[valid_days[0]]
    gap_tv = va_first_idx - tr_end_idx - 1
    if gap_tv < embargo:
        raise ResearchError(
            f"Train({train_days[-1]}) 与 Valid({valid_days[0]}) 间隔仅 {gap_tv} 个交易日，"
            f"小于强制隔离带 embargo_days={embargo}，存在前向收益跨界泄漏风险"
        )
    emb_tv = tuple(days[tr_end_idx + 1 : va_first_idx])

    va_end_idx = day_to_idx[valid_days[-1]]
    if te_s is None:
        te_start_idx = va_end_idx + embargo + 1
        if te_start_idx >= len(days):
            raise ResearchError("Valid 结束后扣除隔离带已无剩余交易日供 Test(OOS) 使用")
        te_s_eff = days[te_start_idx]
    else:
        te_s_eff = te_s

    test_days = [d for d in days if te_s_eff <= d <= te_e]
    if len(test_days) < min_days:
        raise ResearchError(f"Test(OOS) 窗口交易日不足：仅 {len(test_days)} 日，至少需要 {min_days} 日")

    te_first_idx = day_to_idx[test_days[0]]
    gap_vt = te_first_idx - va_end_idx - 1
    if gap_vt < embargo:
        raise ResearchError(
            f"Valid({valid_days[-1]}) 与 Test({test_days[0]}) 间隔仅 {gap_vt} 个交易日，"
            f"小于强制隔离带 embargo_days={embargo}，存在前向收益跨界泄漏风险"
        )
    emb_vt = tuple(days[va_end_idx + 1 : te_first_idx])

    return TemporalSplit(
        train=SplitWindow(
            name="train",
            start_date=train_days[0],
            end_date=train_days[-1],
            trading_days=tuple(train_days),
        ),
        valid=SplitWindow(
            name="valid",
            start_date=valid_days[0],
            end_date=valid_days[-1],
            trading_days=tuple(valid_days),
        ),
        test=SplitWindow(
            name="test",
            start_date=test_days[0],
            end_date=test_days[-1],
            trading_days=tuple(test_days),
        ),
        forward_horizon=horizon,
        embargo_days=embargo,
        train_valid_embargo=emb_tv,
        valid_test_embargo=emb_vt,
        total_trading_days=len(days),
    )


def validate_temporal_split(
    split: TemporalSplit,
    trading_days: Sequence[str | date] | None = None,
) -> None:
    """二次强校验 TemporalSplit：严防手工构造重叠、倒置、隔离带不足或跨界泄漏。"""
    if split.forward_horizon < 1:
        raise ResearchError(f"forward_horizon 必须 >= 1: {split.forward_horizon}")
    if split.embargo_days < split.forward_horizon:
        raise ResearchError(
            f"embargo_days ({split.embargo_days}) 必须 >= forward_horizon ({split.forward_horizon})"
        )

    for win in (split.train, split.valid, split.test):
        if len(win.trading_days) <= split.forward_horizon:
            raise ResearchError(
                f"{win.name} 窗口仅 {len(win.trading_days)} 个交易日，"
                f"必须大于 forward_horizon={split.forward_horizon}"
            )
        if list(win.trading_days) != sorted(set(win.trading_days)):
            raise ResearchError(f"{win.name} 交易日序列必须严格升序且无重复")
        if win.start_date != win.trading_days[0] or win.end_date != win.trading_days[-1]:
            raise ResearchError(f"{win.name} 起止日期与 trading_days 端点不一致")

    if split.train.end_date >= split.valid.start_date:
        raise ResearchError("Train 与 Valid 日期重叠或倒置")
    if split.valid.end_date >= split.test.start_date:
        raise ResearchError("Valid 与 Test(OOS) 日期重叠或倒置")

    set_tr = set(split.train.trading_days)
    set_va = set(split.valid.trading_days)
    set_te = set(split.test.trading_days)
    set_emb_tv = set(split.train_valid_embargo)
    set_emb_vt = set(split.valid_test_embargo)

    if set_tr & set_va or set_va & set_te or set_tr & set_te:
        raise ResearchError("Train / Valid / Test 之间存在重复交易日")
    if len(split.train_valid_embargo) < split.embargo_days:
        raise ResearchError(
            f"Train-Valid 隔离带长度 {len(split.train_valid_embargo)} 小于 embargo_days={split.embargo_days}"
        )
    if len(split.valid_test_embargo) < split.embargo_days:
        raise ResearchError(
            f"Valid-Test 隔离带长度 {len(split.valid_test_embargo)} 小于 embargo_days={split.embargo_days}"
        )
    if set_emb_tv & (set_tr | set_va | set_te) or set_emb_vt & (set_tr | set_va | set_te):
        raise ResearchError("隔离带交易日与 Train/Valid/Test 存在重叠")
    if not (split.train.end_date < split.train_valid_embargo[0] and split.train_valid_embargo[-1] < split.valid.start_date):
        raise ResearchError("Train-Valid 隔离带未严格位于 Train 与 Valid 之间")
    if not (split.valid.end_date < split.valid_test_embargo[0] and split.valid_test_embargo[-1] < split.test.start_date):
        raise ResearchError("Valid-Test 隔离带未严格位于 Valid 与 Test 之间")

    if trading_days is not None:
        all_days = _normalize_trading_days(trading_days)
        idx_map = {d: i for i, d in enumerate(all_days)}
        for d in (split.train.end_date, split.valid.start_date, split.valid.end_date, split.test.start_date):
            if d not in idx_map:
                raise ResearchError(f"切分端点 {d} 不在历史交易日历中")
        if idx_map[split.valid.start_date] - idx_map[split.train.end_date] - 1 < split.embargo_days:
            raise ResearchError("Train 与 Valid 在历史日历中的间隔小于 embargo_days")
        if idx_map[split.test.start_date] - idx_map[split.valid.end_date] - 1 < split.embargo_days:
            raise ResearchError("Valid 与 Test 在历史日历中的间隔小于 embargo_days")
