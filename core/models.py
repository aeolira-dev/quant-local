"""核心数据结果、数据缺口与渠道尝试记录契约。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
import math
from typing import Any, Mapping

from core.market import normalize_symbol

GAP_CODES: dict[str, str] = {
    "MISSING_CREDENTIAL": "缺少数据源凭据",
    "ACCESS_DENIED": "数据源拒绝访问，请检查凭据或接口权限",
    "RATE_LIMITED": "数据源限制了请求频率",
    "TIMEOUT": "数据源请求超时",
    "SOURCE_UNAVAILABLE": "数据源暂时不可用",
    "SOURCE_RESPONSE": "数据源返回内容不符合接口约定",
    "INVALID_REQUEST": "请求参数不符合数据源要求",
    "FIELD_NOT_PROVIDED": "当前数据源未提供该标准字段",
    "NO_DATA": "未获取到有效数据",
    "CAPABILITY_UNAVAILABLE": "当前数据源不支持该查询能力",
    "STALE_FALLBACK": "实时源不可用，已回退至历史成功快照",
    "CALENDAR_COVERAGE": "交易日历查询范围超出数据源覆盖边界",
    "POSSIBLY_TRUNCATED": "返回结果可能因数据源行数上限而截断",
    "HISTORY_COVERAGE": "本地历史库未覆盖请求区间",
}


@dataclass(frozen=True)
class Gap:
    """数据缺口记录。"""

    code: str
    message: str
    source: str | None = None
    field: str | None = None
    symbol: str | None = None

    def __post_init__(self) -> None:
        if self.code not in GAP_CODES:
            raise ValueError(f"未知缺口代码: {self.code!r}")


@dataclass(frozen=True)
class SourceAttempt:
    """单次数据源尝试或跳过记录。"""

    source: str
    ok: bool
    duration_sec: float
    error_code: str | None = None
    skipped_reason: str | None = None


def _parse_optional_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


@dataclass
class DataResult:
    """标准化多源数据返回对象。"""

    dataset: str
    source: str | None
    endpoint: str | None
    requested_at: datetime
    received_at: datetime | None = None
    as_of: datetime | None = None
    units: dict[str, str] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    attempts: list[SourceAttempt] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    stale: bool = False

    @property
    def status(self) -> str:
        """基于记录与缺口/过期状态返回 ok / partial / error。"""
        if not self.records:
            return "error"
        if self.gaps or self.stale:
            return "partial"
        return "ok"

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典（时间转 ISO 字符串）。"""
        return {
            "dataset": self.dataset,
            "source": self.source,
            "endpoint": self.endpoint,
            "requested_at": self.requested_at.isoformat(),
            "received_at": self.received_at.isoformat() if self.received_at else None,
            "as_of": self.as_of.isoformat() if self.as_of else None,
            "units": dict(self.units),
            "records": [dict(row) for row in self.records],
            "gaps": [asdict(gap) for gap in self.gaps],
            "attempts": [asdict(attempt) for attempt in self.attempts],
            "notes": list(self.notes),
            "stale": self.stale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataResult:
        """从序列化字典还原 DataResult。"""
        return cls(
            dataset=str(data["dataset"]),
            source=data.get("source"),
            endpoint=data.get("endpoint"),
            requested_at=datetime.fromisoformat(str(data["requested_at"])),
            received_at=_parse_optional_dt(data.get("received_at")),
            as_of=_parse_optional_dt(data.get("as_of")),
            units=dict(data.get("units") or {}),
            records=[dict(row) for row in (data.get("records") or [])],
            gaps=[Gap(**g) for g in (data.get("gaps") or [])],
            attempts=[SourceAttempt(**a) for a in (data.get("attempts") or [])],
            notes=[str(n) for n in (data.get("notes") or [])],
            stale=bool(data.get("stale", False)),
        )


_OBJ_NEW = object.__new__
_OBJ_SETATTR = object.__setattr__


@dataclass(frozen=True)
class FactorValue:
    """单个标的单因子的标准化计算结果或显式缺数说明。"""

    value: float | None
    unit: str
    as_of: datetime | None = None
    missing_reason: str | None = None
    source: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("FactorValue.unit 必须为非空字符串")
        if self.value is not None:
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                raise ValueError(f"FactorValue.value 必须为有限数值或 None，收到: {self.value!r}")
            num = float(self.value)
            if not math.isfinite(num):
                raise ValueError(f"FactorValue.value 不能为 NaN 或 Inf: {self.value!r}")
            object.__setattr__(self, "value", num)
        else:
            if not isinstance(self.missing_reason, str) or not self.missing_reason.strip():
                raise ValueError("FactorValue.value 为 None 时必须提供非空 missing_reason")
        if not isinstance(self.details, dict):
            raise ValueError("FactorValue.details 必须为字典")

    @classmethod
    def from_trusted(
        cls,
        value: float,
        unit: str,
        *,
        as_of: datetime | None = None,
        source: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> FactorValue:
        """为已校验的有限浮点因子值提供轻量快速构造入口（跳过重复类型校验）。"""
        obj = _OBJ_NEW(cls)
        _OBJ_SETATTR(
            obj,
            "__dict__",
            {
                "value": value if value.__class__ is float else float(value),
                "unit": unit,
                "as_of": as_of,
                "missing_reason": None,
                "source": source,
                "details": details if details is not None else {},
            },
        )
        return obj

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典（时间转 ISO 字符串）。"""
        return {
            "value": self.value,
            "unit": self.unit,
            "as_of": self.as_of.isoformat() if self.as_of else None,
            "missing_reason": self.missing_reason,
            "source": self.source,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorValue:
        """从序列化字典还原 FactorValue。"""
        return cls(
            value=data.get("value"),
            unit=str(data["unit"]),
            as_of=_parse_optional_dt(data.get("as_of")),
            missing_reason=data.get("missing_reason"),
            source=data.get("source"),
            details=dict(data.get("details") or {}),
        )


CHECK_STATUSES = ("passed", "failed", "missing")
ACTION_TYPES = ("consider", "watch", "skip", "insufficient_evidence")
EXIT_ACTIONS = ("hold", "exit", "reduce", "insufficient_evidence")
PLAN_STAGES = ("draft", "confirm")
REBALANCE_MODES = ("standard", "buffered_top_n")
TEXT_SENTIMENTS = ("positive", "negative", "neutral", "unknown")

NATIVE_MULTIFACTOR_CATEGORY = "multifactor"
DEFAULT_STRATEGY_CATEGORY = "other"
BUILTIN_STRATEGY_CATEGORIES: tuple[str, ...] = (
    NATIVE_MULTIFACTOR_CATEGORY,
    DEFAULT_STRATEGY_CATEGORY,
)
STRATEGY_CATEGORY_LABELS: dict[str, tuple[str, str]] = {
    NATIVE_MULTIFACTOR_CATEGORY: ("多因子策略", "引擎原生单/多因子截面研究、合成打分与缓冲调仓组合"),
    DEFAULT_STRATEGY_CATEGORY: ("其他 / 未分类", "尚未声明 category 的历史策略与回测归档"),
}


def normalize_strategy_category(raw: Any) -> str | None:
    """校验并规范化开放式策略主分类字符串（允许任意非空单行标识或中文分类名，禁止路径分隔符与控制字符）。"""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"策略 category 必须为非空字符串或 None，收到: {raw!r}")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("策略 category 不能为空字符串")
    if len(cleaned) > 64:
        raise ValueError(f"策略 category 长度不能超过 64 个字符: {raw!r}")
    if any(ch in cleaned for ch in ("/", "\\", "\r", "\n", "\t")) or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError(f"策略 category 不能包含路径分隔符或控制字符: {raw!r}")
    if cleaned.lower() in (NATIVE_MULTIFACTOR_CATEGORY, DEFAULT_STRATEGY_CATEGORY):
        return cleaned.lower()
    return cleaned


def _check_finite_number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为有限数值，收到: {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} 不能为 NaN 或 Inf: {value!r}")
    if positive and num <= 0:
        raise ValueError(f"{name} 必须 > 0，收到: {value!r}")
    return num


@dataclass(frozen=True)
class CheckEvidence:
    """策略逐条条件判定与证据说明。"""

    name: str
    status: str
    actual: float | str | None
    threshold: str
    unit: str
    reason: str
    source: str | None = None
    as_of: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("CheckEvidence.name 不能为空")
        if self.status not in CHECK_STATUSES:
            raise ValueError(f"CheckEvidence.status 非法: {self.status!r}")
        if self.actual is not None:
            if isinstance(self.actual, bool):
                raise ValueError("CheckEvidence.actual 不能为布尔值")
            if isinstance(self.actual, (int, float)):
                object.__setattr__(
                    self,
                    "actual",
                    _check_finite_number(self.actual, "CheckEvidence.actual"),
                )
            elif not isinstance(self.actual, str):
                raise ValueError(f"CheckEvidence.actual 类型非法: {type(self.actual).__name__}")
        if not isinstance(self.threshold, str):
            raise ValueError("CheckEvidence.threshold 必须为字符串")
        if not isinstance(self.unit, str):
            raise ValueError("CheckEvidence.unit 必须为字符串")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("CheckEvidence.reason 不能为空")

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "name": self.name,
            "status": self.status,
            "actual": self.actual,
            "threshold": self.threshold,
            "unit": self.unit,
            "reason": self.reason,
            "source": self.source,
            "as_of": self.as_of.isoformat() if self.as_of else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckEvidence:
        """从字典还原 CheckEvidence。"""
        return cls(
            name=str(data["name"]),
            status=str(data["status"]),
            actual=data.get("actual"),
            threshold=str(data["threshold"]),
            unit=str(data["unit"]),
            reason=str(data["reason"]),
            source=data.get("source"),
            as_of=_parse_optional_dt(data.get("as_of")),
        )


@dataclass(frozen=True)
class TextEvidence:
    """AI 非结构化文本证据提取契约（保留原文出处与发布/接收时间）。"""

    topic: str
    summary: str
    sentiment: str
    source: str
    quote: str
    published_at: datetime | None
    received_at: datetime
    symbol: str | None = None

    def __post_init__(self) -> None:
        for attr in ("topic", "summary", "source", "quote"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"TextEvidence.{attr} 不能为空")
        if self.sentiment not in TEXT_SENTIMENTS:
            raise ValueError(f"TextEvidence.sentiment 非法: {self.sentiment!r}")
        if not isinstance(self.received_at, datetime):
            raise ValueError("TextEvidence.received_at 必须为 datetime")
        if self.published_at is not None and not isinstance(self.published_at, datetime):
            raise ValueError("TextEvidence.published_at 必须为 datetime 或 None")
        if self.symbol is not None:
            object.__setattr__(self, "symbol", normalize_symbol(self.symbol))

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "topic": self.topic,
            "summary": self.summary,
            "sentiment": self.sentiment,
            "source": self.source,
            "quote": self.quote,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "received_at": self.received_at.isoformat(),
            "symbol": self.symbol,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextEvidence:
        """从字典还原 TextEvidence。"""
        return cls(
            topic=str(data["topic"]),
            summary=str(data["summary"]),
            sentiment=str(data["sentiment"]),
            source=str(data["source"]),
            quote=str(data["quote"]),
            published_at=_parse_optional_dt(data.get("published_at")),
            received_at=datetime.fromisoformat(str(data["received_at"])),
            symbol=data.get("symbol"),
        )


@dataclass(frozen=True)
class CandidateItem:
    """单只候选股的计划或复核行动建议。"""

    symbol: str
    name: str | None
    action: str
    score: float | None
    summary: str
    checks: tuple[CheckEvidence, ...]
    entry_condition: str | None = None
    max_entry_price: float | None = None
    target_weight_pct: float | None = None
    exit_rules: tuple[str, ...] = ()
    reference_price: float | None = None
    rank: int | None = None
    industry: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        if self.action not in ACTION_TYPES:
            raise ValueError(f"CandidateItem.action 非法: {self.action!r}")
        if self.score is not None:
            object.__setattr__(self, "score", _check_finite_number(self.score, "CandidateItem.score"))
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("CandidateItem.summary 不能为空")
        object.__setattr__(self, "checks", tuple(self.checks))
        if not all(isinstance(c, CheckEvidence) for c in self.checks):
            raise ValueError("CandidateItem.checks 元素必须为 CheckEvidence")
        for attr in ("max_entry_price", "target_weight_pct", "reference_price"):
            val = getattr(self, attr)
            if val is not None:
                object.__setattr__(self, attr, _check_finite_number(val, f"CandidateItem.{attr}"))
        if self.rank is not None:
            if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
                raise ValueError(f"CandidateItem.rank 必须为正整数或 None: {self.rank!r}")
        if self.industry is not None:
            ind_txt = str(self.industry).strip()
            object.__setattr__(self, "industry", ind_txt or None)
        object.__setattr__(self, "exit_rules", tuple(str(r) for r in self.exit_rules))

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        out: dict[str, Any] = {
            "symbol": self.symbol,
            "name": self.name,
            "action": self.action,
            "score": self.score,
            "summary": self.summary,
            "checks": [c.to_dict() for c in self.checks],
            "entry_condition": self.entry_condition,
            "max_entry_price": self.max_entry_price,
            "target_weight_pct": self.target_weight_pct,
            "exit_rules": list(self.exit_rules),
            "reference_price": self.reference_price,
        }
        if self.rank is not None:
            out["rank"] = self.rank
        if self.industry is not None:
            out["industry"] = self.industry
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateItem:
        """从字典还原 CandidateItem。"""
        raw_rank = data.get("rank")
        if raw_rank is not None and isinstance(raw_rank, bool):
            raise ValueError(f"CandidateItem.rank 不能为布尔值: {raw_rank!r}")
        return cls(
            symbol=str(data["symbol"]),
            name=data.get("name"),
            action=str(data["action"]),
            score=data.get("score"),
            summary=str(data["summary"]),
            checks=tuple(CheckEvidence.from_dict(c) for c in (data.get("checks") or ())),
            entry_condition=data.get("entry_condition"),
            max_entry_price=data.get("max_entry_price"),
            target_weight_pct=data.get("target_weight_pct"),
            exit_rules=tuple(data.get("exit_rules") or ()),
            reference_price=data.get("reference_price"),
            rank=int(raw_rank) if raw_rank is not None else None,
            industry=data.get("industry"),
        )


@dataclass(frozen=True)
class RejectedSummary:
    """按淘汰原因聚合的淘汰摘要。"""

    reason: str
    count: int
    sample_symbols: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("RejectedSummary.reason 不能为空")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise ValueError(f"RejectedSummary.count 必须为非负整数: {self.count!r}")
        object.__setattr__(
            self,
            "sample_symbols",
            tuple(normalize_symbol(s) for s in self.sample_symbols),
        )

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "reason": self.reason,
            "count": self.count,
            "sample_symbols": list(self.sample_symbols),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RejectedSummary:
        """从字典还原 RejectedSummary。"""
        return cls(
            reason=str(data["reason"]),
            count=int(data["count"]),
            sample_symbols=tuple(data.get("sample_symbols") or ()),
        )


@dataclass
class PlanResult:
    """盘后初选（draft）或交易前复核（confirm）的标准计划输出。"""

    strategy_id: str
    strategy_name: str
    strategy_version: str
    strategy_sha256: str | None
    stage: str
    as_of_date: str
    generated_at: datetime
    params: dict[str, Any]
    universe_count: int
    candidates: list[CandidateItem]
    rejected_summary: list[RejectedSummary]
    data_sources: dict[str, str | None]
    gaps: list[Gap] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ai_calls: int = 0
    source_draft_date: str | None = None
    market_context: dict[str, Any] | None = None
    max_positions: int | None = None
    rebalance_mode: str | None = None
    buffer_size: int | None = None
    max_per_industry: int | None = None
    param_labels: dict[str, tuple[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.stage not in PLAN_STAGES:
            raise ValueError(f"PlanResult.stage 非法: {self.stage!r}")
        date.fromisoformat(self.as_of_date)
        if self.source_draft_date is not None:
            date.fromisoformat(self.source_draft_date)
        if isinstance(self.universe_count, bool) or not isinstance(self.universe_count, int) or self.universe_count < 0:
            raise ValueError(f"PlanResult.universe_count 必须为非负整数: {self.universe_count!r}")
        if isinstance(self.ai_calls, bool) or not isinstance(self.ai_calls, int) or self.ai_calls < 0:
            raise ValueError(f"PlanResult.ai_calls 必须为非负整数: {self.ai_calls!r}")
        if self.max_positions is not None:
            if (
                isinstance(self.max_positions, bool)
                or not isinstance(self.max_positions, int)
                or self.max_positions < 0
            ):
                raise ValueError(f"PlanResult.max_positions 必须为非负整数或 None: {self.max_positions!r}")
        if self.rebalance_mode is not None and self.rebalance_mode not in REBALANCE_MODES:
            raise ValueError(f"PlanResult.rebalance_mode 非法: {self.rebalance_mode!r}")
        for attr in ("buffer_size", "max_per_industry"):
            val = getattr(self, attr)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ValueError(f"PlanResult.{attr} 必须为非负整数或 None: {val!r}")
        self.param_labels = normalize_param_labels(self.param_labels)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        out: dict[str, Any] = {
            "strategy_id": self.strategy_id,
            "strategy_name": self.strategy_name,
            "strategy_version": self.strategy_version,
            "strategy_sha256": self.strategy_sha256,
            "stage": self.stage,
            "as_of_date": self.as_of_date,
            "generated_at": self.generated_at.isoformat(),
            "params": dict(self.params),
            "universe_count": self.universe_count,
            "candidates": [c.to_dict() for c in self.candidates],
            "rejected_summary": [r.to_dict() for r in self.rejected_summary],
            "data_sources": dict(self.data_sources),
            "gaps": [asdict(g) for g in self.gaps],
            "notes": list(self.notes),
            "ai_calls": self.ai_calls,
            "source_draft_date": self.source_draft_date,
            "market_context": dict(self.market_context) if self.market_context is not None else None,
            "max_positions": self.max_positions,
        }
        if self.rebalance_mode is not None:
            out["rebalance_mode"] = self.rebalance_mode
        if self.buffer_size is not None:
            out["buffer_size"] = self.buffer_size
        if self.max_per_industry is not None:
            out["max_per_industry"] = self.max_per_industry
        if self.param_labels:
            out["param_labels"] = {k: [v[0], v[1]] for k, v in self.param_labels.items()}
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanResult:
        """从字典还原 PlanResult。"""
        raw_max_pos = data.get("max_positions")
        if raw_max_pos is not None and isinstance(raw_max_pos, bool):
            raise ValueError(f"PlanResult.max_positions 不能为布尔值: {raw_max_pos!r}")
        max_pos_val = int(raw_max_pos) if raw_max_pos is not None else None

        raw_buf = data.get("buffer_size")
        if raw_buf is not None and isinstance(raw_buf, bool):
            raise ValueError(f"PlanResult.buffer_size 不能为布尔值: {raw_buf!r}")
        raw_mpi = data.get("max_per_industry")
        if raw_mpi is not None and isinstance(raw_mpi, bool):
            raise ValueError(f"PlanResult.max_per_industry 不能为布尔值: {raw_mpi!r}")

        return cls(
            strategy_id=str(data["strategy_id"]),
            strategy_name=str(data["strategy_name"]),
            strategy_version=str(data["strategy_version"]),
            strategy_sha256=data.get("strategy_sha256"),
            stage=str(data["stage"]),
            as_of_date=str(data["as_of_date"]),
            generated_at=datetime.fromisoformat(str(data["generated_at"])),
            params=dict(data.get("params") or {}),
            universe_count=int(data["universe_count"]),
            candidates=[CandidateItem.from_dict(c) for c in (data.get("candidates") or [])],
            rejected_summary=[RejectedSummary.from_dict(r) for r in (data.get("rejected_summary") or [])],
            data_sources=dict(data.get("data_sources") or {}),
            gaps=[Gap(**g) for g in (data.get("gaps") or [])],
            notes=[str(n) for n in (data.get("notes") or [])],
            ai_calls=int(data.get("ai_calls", 0)),
            source_draft_date=data.get("source_draft_date"),
            market_context=dict(data["market_context"]) if isinstance(data.get("market_context"), dict) else None,
            max_positions=max_pos_val,
            rebalance_mode=data.get("rebalance_mode"),
            buffer_size=int(raw_buf) if raw_buf is not None else None,
            max_per_industry=int(raw_mpi) if raw_mpi is not None else None,
            param_labels=normalize_param_labels(data.get("param_labels")),
        )


def normalize_param_labels(raw: Any) -> dict[str, tuple[str, str]]:
    """标准化可选参数中文标签映射：{param_key: (中文说明, 单位或格式)}。"""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("param_labels 必须为字典")
    out: dict[str, tuple[str, str]] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"param_labels 键必须为非空字符串: {k!r}")
        key = k.strip()
        if isinstance(v, str):
            lbl = v.strip()
            if not lbl:
                raise ValueError(f"param_labels[{key!r}] 标签不能为空字符串")
            out[key] = (lbl, "")
        elif isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, str) for x in v):
            lbl = v[0].strip()
            unit = v[1].strip()
            if not lbl:
                raise ValueError(f"param_labels[{key!r}] 标签不能为空字符串")
            out[key] = (lbl, unit)
        else:
            raise ValueError(
                f"param_labels[{key!r}] 必须为非空字符串或 (中文名, 单位) 二元组: {v!r}"
            )
    return out


def resolve_plan_max_positions(
    plan: PlanResult | None,
    params: Mapping[str, Any] | None = None,
) -> int | None:
    """按统一优先级解析当日有效最大持仓只数（0 表示空仓禁开，None 表示未设上限）。

    优先级：plan.max_positions -> params['max_positions'] -> params['full_max_positions'] -> params['max_picks']。
    """
    if plan is not None and plan.max_positions is not None:
        return int(plan.max_positions)
    if params:
        for key in ("max_positions", "full_max_positions", "max_picks"):
            raw = params.get(key)
            if raw is not None and not isinstance(raw, bool):
                val = int(raw)
                if val >= 0:
                    return val
    return None


def resolve_plan_rebalance_config(
    plan: PlanResult | None,
    params: Mapping[str, Any] | None = None,
    *,
    spec_rebalance_mode: str | None = None,
) -> dict[str, Any]:
    """统一解析当日调仓模式、最大持仓数、缓冲区大小与单行业持仓上限。"""
    mode = (
        (plan.rebalance_mode if plan is not None and plan.rebalance_mode else None)
        or spec_rebalance_mode
        or (str(params["rebalance_mode"]) if params and params.get("rebalance_mode") else None)
        or "standard"
    )
    max_pos = resolve_plan_max_positions(plan, params)

    buf_size: int | None = None
    if plan is not None and plan.buffer_size is not None:
        buf_size = int(plan.buffer_size)
    elif params:
        for key in ("buffer_size", "buffer_top_n"):
            raw = params.get(key)
            if raw is not None and not isinstance(raw, bool):
                buf_size = int(raw)
                break
    if buf_size is None and mode == "buffered_top_n":
        buf_size = 30

    max_per_ind: int | None = None
    if plan is not None and plan.max_per_industry is not None:
        max_per_ind = int(plan.max_per_industry)
    elif params:
        raw_mpi = params.get("max_per_industry")
        if raw_mpi is not None and not isinstance(raw_mpi, bool):
            max_per_ind = int(raw_mpi)

    return {
        "rebalance_mode": mode,
        "max_positions": max_pos,
        "buffer_size": buf_size,
        "max_per_industry": max_per_ind,
    }


def select_buffered_rebalance_exits(
    held_symbols: list[str] | tuple[str, ...],
    plan: PlanResult,
    *,
    buffer_size: int = 30,
    max_per_industry: int | None = None,
    held_industries: Mapping[str, str | None] | None = None,
) -> list[tuple[str, str]]:
    """根据前 N 名缓冲池与单行业持仓上限，计算应调仓卖出的现有持仓（纯函数，无账本副作用）。

    规则：
    - 若当日计划无任何有效缓冲池且 max_positions == 0，则清仓卖出；
    - 持仓不在前 `buffer_size` 名缓冲池内（或当日 `insufficient_evidence` 停牌/缺数）触发卖出；
    - 留在缓冲池内的持仓按排名升序优先保留，若单行业超过 `max_per_industry` 上限则卖出排名靠后者。
    """
    if not held_symbols:
        return []

    buffer_pool: dict[str, tuple[int, str | None]] = {}
    for idx, cand in enumerate(plan.candidates, start=1):
        rk = cand.rank if cand.rank is not None else idx
        if rk <= buffer_size and cand.action in ("consider", "watch", "skip"):
            buffer_pool[cand.symbol] = (rk, cand.industry)

    exits: list[tuple[str, str]] = []
    in_buffer: list[tuple[int, str, str | None]] = []

    for sym in sorted(held_symbols):
        norm = normalize_symbol(sym)
        if norm not in buffer_pool:
            exits.append((norm, f"跌出前 {buffer_size} 名缓冲区或停牌/缺数，触发缓冲区调仓卖出"))
        else:
            rk, ind = buffer_pool[norm]
            eff_ind = ind or ((held_industries or {}).get(norm))
            in_buffer.append((rk, norm, eff_ind))

    if max_per_industry is not None and max_per_industry > 0:
        in_buffer.sort(key=lambda item: (item[0], item[1]))
        ind_counts: dict[str, int] = {}
        for rk, norm, eff_ind in in_buffer:
            if eff_ind is not None and ind_counts.get(eff_ind, 0) >= max_per_industry:
                exits.append(
                    (
                        norm,
                        f"所属行业【{eff_ind}】持仓数超过上限 {max_per_industry} 只（缓冲排名第 {rk} 名），触发调仓卖出",
                    )
                )
            elif eff_ind is not None:
                ind_counts[eff_ind] = ind_counts.get(eff_ind, 0) + 1

    return exits


def ordered_buffered_buy_candidates(
    plan: PlanResult,
    *,
    buffer_size: int = 30,
) -> list[CandidateItem]:
    """按“前 N 名 consider 优先 -> 11~buffer_size 名 watch 顺延”返回缓冲区补位候选队列。"""
    primary: list[tuple[int, float, str, CandidateItem]] = []
    spillover: list[tuple[int, float, str, CandidateItem]] = []
    for idx, cand in enumerate(plan.candidates, start=1):
        rk = cand.rank if cand.rank is not None else idx
        sc = float(cand.score) if cand.score is not None else 0.0
        if cand.action == "consider":
            primary.append((rk, -sc, cand.symbol, cand))
        elif cand.action == "watch" and rk <= buffer_size:
            spillover.append((rk, -sc, cand.symbol, cand))
    primary.sort(key=lambda item: (item[0], item[1], item[2]))
    spillover.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in primary] + [item[3] for item in spillover]


@dataclass(frozen=True)
class PositionInput:
    """退出检查所需的标准化持仓输入。"""

    symbol: str
    entry_date: str
    entry_price: float
    shares: int
    highest_price: float | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        parsed = date.fromisoformat(self.entry_date)
        if parsed.isoformat() != self.entry_date:
            raise ValueError(f"PositionInput.entry_date 格式必须为 YYYY-MM-DD: {self.entry_date!r}")
        object.__setattr__(
            self,
            "entry_price",
            _check_finite_number(self.entry_price, "PositionInput.entry_price", positive=True),
        )
        if isinstance(self.shares, bool) or not isinstance(self.shares, int) or self.shares <= 0:
            raise ValueError(f"PositionInput.shares 必须为正整数: {self.shares!r}")
        if self.highest_price is not None:
            object.__setattr__(
                self,
                "highest_price",
                _check_finite_number(self.highest_price, "PositionInput.highest_price", positive=True),
            )

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "symbol": self.symbol,
            "entry_date": self.entry_date,
            "entry_price": self.entry_price,
            "shares": self.shares,
            "highest_price": self.highest_price,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PositionInput:
        """从字典还原 PositionInput。"""
        return cls(
            symbol=str(data["symbol"]),
            entry_date=str(data["entry_date"]),
            entry_price=data["entry_price"],
            shares=data["shares"],
            highest_price=data.get("highest_price"),
            name=data.get("name"),
        )


@dataclass(frozen=True)
class ExitAdvice:
    """持仓退出或继续持有建议。"""

    symbol: str
    name: str | None
    action: str
    reason: str
    current_price: float | None
    return_pct: float | None
    checks: tuple[CheckEvidence, ...]
    as_of: datetime | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        if self.action not in EXIT_ACTIONS:
            raise ValueError(f"ExitAdvice.action 非法: {self.action!r}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("ExitAdvice.reason 不能为空")
        if self.current_price is not None:
            object.__setattr__(
                self,
                "current_price",
                _check_finite_number(self.current_price, "ExitAdvice.current_price"),
            )
        if self.return_pct is not None:
            object.__setattr__(
                self,
                "return_pct",
                _check_finite_number(self.return_pct, "ExitAdvice.return_pct"),
            )
        object.__setattr__(self, "checks", tuple(self.checks))
        if not all(isinstance(c, CheckEvidence) for c in self.checks):
            raise ValueError("ExitAdvice.checks 元素必须为 CheckEvidence")

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "symbol": self.symbol,
            "name": self.name,
            "action": self.action,
            "reason": self.reason,
            "current_price": self.current_price,
            "return_pct": self.return_pct,
            "checks": [c.to_dict() for c in self.checks],
            "as_of": self.as_of.isoformat() if self.as_of else None,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExitAdvice:
        """从字典还原 ExitAdvice。"""
        return cls(
            symbol=str(data["symbol"]),
            name=data.get("name"),
            action=str(data["action"]),
            reason=str(data["reason"]),
            current_price=data.get("current_price"),
            return_pct=data.get("return_pct"),
            checks=tuple(CheckEvidence.from_dict(c) for c in (data.get("checks") or ())),
            as_of=_parse_optional_dt(data.get("as_of")),
            source=data.get("source"),
        )
