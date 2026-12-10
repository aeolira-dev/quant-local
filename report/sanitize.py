"""报告脱敏引擎与本机路径/凭据/个人资金防泄漏校验（纯标准库）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Iterable

from core.config import SOURCE_ROOT, Settings, parse_env_file

_SECRET_KEY_RE = re.compile(
    r"(?i)(?:API_?KEY|TOKEN|SECRET|PASS(?:WORD|WD)?|CREDENTIAL|PRIVATE_?KEY|AUTH_?KEY|COOKIE|WEBHOOK)"
)
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._\-]{12,}")
_ASSIGNED_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|passwd|authorization)\s*([:=])\s*['\"]?[A-Za-z0-9._\-/+]{8,}['\"]?"
)
_KNOWN_TOKEN_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,})\b")

_FILE_URI_RE = re.compile(r"file:///[^\s\"'<>|,;，。；：）\)\]\}]*")
_WIN_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:\\+(?:[^\\\s\"'<>|,;，。；：）\)\]\}]*\\+)*[^\\\s\"'<>|,;，。；：）\)\]\}]*"
)
_WIN_FWD_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:/(?!/)(?:[^/\s\"'<>|,;，。；：）\)\]\}]*/+)*[^/\s\"'<>|,;，。；：）\)\]\}]*"
)
_UNC_PATH_RE = re.compile(
    r"(?<!\\)\\\\[A-Za-z0-9_.\-]+\\+[^\s\"'<>|,;，。；：）\)\]\}]*"
)
_UNIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9:/])(?:/Users/|/home/|/root/|/var/|/tmp/|/etc/|~/)[A-Za-z0-9_.\-/~]+"
)

_CENTS_RE = re.compile(r"\d[\d,]*\s*分")
_SHARES_RE = re.compile(r"(?<!\d)(?!100(?=\s*股))\d[\d,]*\s*股")
_CAPITAL_RE = re.compile(
    r"((?:初始资金|可用资金|本金|余额|净值|持仓市值|盈亏)\s*[:：]?\s*)(?:¥|￥|CNY|RMB)?\s*[+-]?\d[\d,]*(?:\.\d+)?(?:\s*(?:万元|亿元|元|分))?"
)

_FORBIDDEN_AMOUNT_KEYS = (
    "initial_cash_cents",
    "cash_cents",
    "market_value_cents",
    "equity_cents",
    "cost_basis_cents",
    "gross_cents",
    "net_cash_delta_cents",
    "realized_pnl_cents",
    "unrealized_pnl_cents",
)

_PATH_SUFFIX_PATTERN = r"(?:[\\/]+[^\s\"'<>|,;，。；：）\)\]\}]*)*"


class ReportError(Exception):
    """报告组装、一致性校验或脱敏检查失败。"""


@dataclass(frozen=True)
class SanitizeContext:
    """脱敏上下文：汇集待剥离凭据、本机路径与资金脱敏开关。"""

    secret_values: tuple[str, ...] = ()
    local_paths: tuple[str, ...] = ()
    include_account_amounts: bool = False
    _local_paths_re: re.Pattern[str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.local_paths:
            ordered = sorted(
                (p for p in self.local_paths if p),
                key=lambda s: (-len(s), s),
            )
            if ordered:
                joined = "|".join(re.escape(p) for p in ordered)
                compiled = re.compile(f"(?:{joined}){_PATH_SUFFIX_PATTERN}", re.IGNORECASE)
                object.__setattr__(self, "_local_paths_re", compiled)


def _is_valid_path_literal(candidate: str) -> bool:
    cleaned = candidate.strip()
    if len(cleaned) < 4:
        return False
    if re.fullmatch(r"[A-Za-z]:[/\\]*", cleaned):
        return False
    return True


def _expand_path_variants(raw: str | Path) -> list[str]:
    raw_str = str(raw).strip()
    if not raw_str:
        return []
    candidates: list[str] = [
        raw_str,
        raw_str.replace("\\", "/"),
        raw_str.replace("/", "\\"),
    ]
    p = Path(raw_str)
    candidates.append(str(p))
    try:
        candidates.append(p.as_posix())
    except ValueError:
        pass
    try:
        resolved = p.expanduser().resolve()
        candidates.extend(
            [
                str(resolved),
                resolved.as_posix(),
                str(resolved).replace("/", "\\"),
                resolved.as_uri(),
                f"file:///{resolved.as_posix().lstrip('/')}",
            ]
        )
    except (OSError, RuntimeError, ValueError):
        pass
    return [c for c in candidates if _is_valid_path_literal(c)]


def build_sanitize_context(
    settings: Settings | None = None,
    *,
    extra_secrets: Iterable[str] = (),
    extra_paths: Iterable[str | Path] = (),
    include_account_amounts: bool = False,
) -> SanitizeContext:
    """从配置、.env 及本机目录构建强脱敏上下文。"""
    secrets: set[str] = set()
    if settings is not None:
        env_creds = parse_env_file(settings.root / ".env")
        for val in env_creds.values():
            cleaned = str(val).strip()
            if len(cleaned) >= 6:
                secrets.add(cleaned)
        raw_creds = getattr(settings, "_credentials", {}) or {}
        for key, val in raw_creds.items():
            if _SECRET_KEY_RE.search(str(key)):
                cleaned = str(val).strip()
                if len(cleaned) >= 6:
                    secrets.add(cleaned)

    for item in extra_secrets:
        cleaned = str(item).strip()
        if len(cleaned) >= 6:
            secrets.add(cleaned)

    path_variants: set[str] = set()
    for base in (SOURCE_ROOT, Path.home()):
        path_variants.update(_expand_path_variants(base))
    if settings is not None:
        path_variants.update(_expand_path_variants(settings.root))
    for extra in extra_paths:
        path_variants.update(_expand_path_variants(extra))

    sorted_secrets = tuple(sorted(secrets, key=lambda s: (-len(s), s)))
    sorted_paths = tuple(sorted(path_variants, key=lambda s: (-len(s), s)))
    return SanitizeContext(
        secret_values=sorted_secrets,
        local_paths=sorted_paths,
        include_account_amounts=include_account_amounts,
    )


def sanitize_text(text: str, ctx: SanitizeContext) -> str:
    """剥离文本中的全部密钥与本机路径。"""
    if not text:
        return text
    out = text

    for secret in ctx.secret_values:
        if secret in out:
            out = out.replace(secret, "[密钥已脱敏]")

    if ctx._local_paths_re is not None:
        out = ctx._local_paths_re.sub("[本地路径已脱敏]", out)

    out = _BEARER_RE.sub("Bearer [密钥已脱敏]", out)
    out = _ASSIGNED_SECRET_RE.sub(r"\1\2[密钥已脱敏]", out)
    out = _KNOWN_TOKEN_RE.sub("[密钥已脱敏]", out)

    out = _FILE_URI_RE.sub("[本地路径已脱敏]", out)
    out = _UNC_PATH_RE.sub("[本地路径已脱敏]", out)
    out = _WIN_PATH_RE.sub("[本地路径已脱敏]", out)
    out = _WIN_FWD_PATH_RE.sub("[本地路径已脱敏]", out)
    out = _UNIX_PATH_RE.sub("[本地路径已脱敏]", out)
    return out


def sanitize_data(obj: Any, ctx: SanitizeContext) -> Any:
    """递归清洗字典、列表与字符串中的敏感信息。"""
    if isinstance(obj, str):
        return sanitize_text(obj, ctx)
    if isinstance(obj, dict):
        return {
            (sanitize_text(k, ctx) if isinstance(k, str) else k): sanitize_data(v, ctx)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [sanitize_data(item, ctx) for item in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_data(item, ctx) for item in obj)
    return obj


def sanitize_account_event_text(
    event_type: str,
    reject_code: str | None,
    text: str | None,
    ctx: SanitizeContext,
) -> str | None:
    """在默认脱敏模式下剥离模拟账户流水中的个人资金与股数。"""
    if text is None:
        return None
    if not ctx.include_account_amounts:
        if event_type == "init":
            return "前向模拟账户初始化（初始本金已脱敏）"
        if reject_code == "INSUFFICIENT_CASH":
            return "可用资金不足以支付该笔订单（具体金额已脱敏）"
        if reject_code == "T1_LOCKED":
            return "T+1 可卖数量不足（含当日锁仓份额，具体股数已脱敏）"
        if reject_code == "INVALID_LOT_SIZE":
            return "不符合 A 股 100 股整数倍规则（具体委托股数已脱敏）"
        cleaned = _CENTS_RE.sub("[金额已脱敏]", text)
        cleaned = _SHARES_RE.sub("[股数已脱敏]", cleaned)
        cleaned = _CAPITAL_RE.sub(r"\1[金额已脱敏]", cleaned)
        return sanitize_text(cleaned, ctx)
    return sanitize_text(text, ctx)


def find_leaks(
    text: str,
    ctx: SanitizeContext,
    *,
    forbidden_literals: Iterable[str] = (),
) -> list[str]:
    """扫描输出文本是否仍残留密钥、本机路径或未脱敏个人资金字段。"""
    leaks: list[str] = []
    lower_text = text.lower()

    for idx, secret in enumerate(ctx.secret_values):
        if secret in text:
            leaks.append(f"检测到残留凭据密钥 #{idx + 1}（长度 {len(secret)}）")

    for path_lit in ctx.local_paths:
        if path_lit.lower() in lower_text:
            leaks.append(f"检测到残留本机路径前缀（长度 {len(path_lit)}）")
            break

    for label, pat in (
        ("file:// 本地 URI", _FILE_URI_RE),
        ("UNC 网络路径", _UNC_PATH_RE),
        ("Windows 盘符路径", _WIN_PATH_RE),
        ("Windows 正斜杠路径", _WIN_FWD_PATH_RE),
        ("Unix 本机绝对或家目录路径", _UNIX_PATH_RE),
        ("Bearer 凭据", _BEARER_RE),
        ("明文密钥赋值", _ASSIGNED_SECRET_RE),
        ("已知令牌前缀", _KNOWN_TOKEN_RE),
    ):
        if pat.search(text):
            leaks.append(f"检测到疑似未脱敏内容: {label}")

    if not ctx.include_account_amounts:
        for key_name in _FORBIDDEN_AMOUNT_KEYS:
            if key_name in text:
                leaks.append(f"检测到未脱敏个人账本绝对金额字段: {key_name}")

    for idx, lit in enumerate(forbidden_literals):
        val = str(lit)
        if val and val in text:
            leaks.append(f"检测到禁止出现的敏感字面量 #{idx + 1}")

    return leaks
