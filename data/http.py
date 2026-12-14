"""纯标准库 HTTP 抓取（按主机最小间隔限流、429 单次重试、禁止重定向）与 JSON/JSONP 解码。"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from core.market import now_shanghai

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

_HOST_LOCK = threading.Lock()
_HOST_LAST_REQUEST: dict[str, float] = {}
_LOG_LOCK = threading.Lock()
_REQUEST_LOG_DIR: ContextVar[Path | None] = ContextVar("_REQUEST_LOG_DIR", default=None)
_ACTIVE_SETTINGS: ContextVar[Any | None] = ContextVar("_ACTIVE_SETTINGS", default=None)
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(?:api[_-]?key|token|secret|pass(?:word|wd)?|credential|auth|cookie|webhook|sign)"
)

_VAR_WRAPPER_RE = re.compile(
    r"^\s*(?:/\*.*?\*/\s*)?var\s+[A-Za-z_$][\w$]*\s*=\s*\((.*)\)\s*;?\s*$",
    re.DOTALL,
)
_JSONP_WRAPPER_RE = re.compile(
    r"^\s*(?:/\*.*?\*/\s*)?[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*\s*\((.*)\)\s*;?\s*$",
    re.DOTALL,
)


class SourceError(Exception):
    """标准化数据源请求与响应异常。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after = retry_after


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, D401
        return None


def _parse_retry_after(value: str | None) -> float | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.isdigit():
        return float(int(text))
    try:
        dt = parsedate_to_datetime(text)
    except (ValueError, TypeError, OverflowError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())


def _wait_host_interval(host: str, min_interval: float) -> None:
    if min_interval <= 0 or not host:
        return
    with _HOST_LOCK:
        now = time.monotonic()
        last = _HOST_LAST_REQUEST.get(host)
        target = now if last is None or now >= last + min_interval else last + min_interval
        _HOST_LAST_REQUEST[host] = target
    sleep_for = target - time.monotonic()
    if sleep_for > 0:
        time.sleep(sleep_for)


def _map_http_status(status: int) -> str:
    if status in (401, 403):
        return "ACCESS_DENIED"
    if status == 429:
        return "RATE_LIMITED"
    if status in (408, 504):
        return "TIMEOUT"
    if status >= 500:
        return "SOURCE_UNAVAILABLE"
    return "SOURCE_RESPONSE"


@contextmanager
def request_log_scope(log_dir: Path | str | None, *, settings: Any | None = None) -> Iterator[None]:
    """在当前上下文内启用脱敏 HTTP 请求日志落盘并挂载可选 Settings 以供服务端点解析。"""
    target = Path(log_dir) if log_dir is not None else None
    token = _REQUEST_LOG_DIR.set(target)
    st_token = _ACTIVE_SETTINGS.set(settings) if settings is not None else None
    try:
        yield
    finally:
        if st_token is not None:
            _ACTIVE_SETTINGS.reset(st_token)
        _REQUEST_LOG_DIR.reset(token)


def resolve_service_endpoint(
    key: str,
    env_var: str,
    current_constant: str,
    official_default: str,
    *,
    settings: Any | None = None,
) -> str:
    """解析数据源或消息通道服务基址（兼容模块常量 monkeypatch、环境变量/.env 与 config.toml 端点覆盖）。"""
    if current_constant != official_default:
        return current_constant.rstrip("/")
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val.rstrip("/")
    eff_settings = settings if settings is not None else _ACTIVE_SETTINGS.get()
    if eff_settings is not None and hasattr(eff_settings, "endpoint_url"):
        return str(eff_settings.endpoint_url(key, env_var, current_constant))
    return current_constant.rstrip("/")


def _sanitize_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in mapping.items():
        k_str = str(key)
        if _SENSITIVE_KEY_RE.search(k_str):
            out[k_str] = "***"
        elif isinstance(val, dict):
            out[k_str] = _sanitize_mapping(val)
        else:
            out[k_str] = val
    return out


def _sanitize_request_meta(url: str, body: bytes | None) -> dict[str, Any]:
    parsed = urlsplit(url)
    meta: dict[str, Any] = {
        "host": parsed.netloc.lower(),
        "path": parsed.path or "/",
    }
    if parsed.query:
        q_items = parse_qsl(parsed.query, keep_blank_values=True)
        q_dict: dict[str, Any] = {}
        for k, v in q_items:
            q_dict[k] = "***" if _SENSITIVE_KEY_RE.search(k) else v
        meta["query"] = q_dict
    if body:
        try:
            decoded = json.loads(body.decode("utf-8"))
            if isinstance(decoded, dict):
                if isinstance(decoded.get("api_name"), str):
                    meta["api_name"] = decoded["api_name"]
                if isinstance(decoded.get("params"), dict):
                    meta["body_params"] = _sanitize_mapping(decoded["params"])
        except (UnicodeDecodeError, ValueError, TypeError):
            pass
    return meta


def append_request_log(entry: dict[str, Any], *, log_dir: Path | None = None) -> None:
    """将单条脱敏请求或拉取事件安全追加至每日 JSONL 日志（静默容错磁盘故障）。"""
    target_dir = log_dir if log_dir is not None else _REQUEST_LOG_DIR.get()
    if target_dir is None:
        return
    now_dt = now_shanghai()
    payload = {"ts": now_dt.isoformat(), **entry}
    log_path = target_dir / f"requests_{now_dt.strftime('%Y-%m-%d')}.jsonl"
    try:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with _LOG_LOCK:
            target_dir.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fp:
                fp.write(line)
    except OSError:
        pass


def fetch(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 15,
    min_interval: float = 0.0,
    opener: Callable[..., Any] | None = None,
) -> tuple[bytes, datetime]:
    """发起 HTTP 请求并返回 `(原始字节, 上海接收时间)`；429 最多重试 1 次。"""
    merged_headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/json",
    }
    if headers:
        merged_headers.update(headers)

    open_fn = build_opener(_NoRedirect()).open if opener is None else opener
    host = urlsplit(url).netloc.lower()
    req_meta = _sanitize_request_meta(url, body) if _REQUEST_LOG_DIR.get() is not None else None

    for attempt in range(2):
        _wait_host_interval(host, min_interval)
        request = Request(url, data=body, headers=merged_headers, method=method)
        t0 = time.monotonic()
        http_status: int | None = None
        err_code: str | None = None
        resp_bytes = 0
        try:
            with open_fn(request, timeout=timeout) as response:
                raw = response.read()
                http_status = getattr(response, "status", 200)
                resp_bytes = len(raw)
                return raw, now_shanghai()
        except HTTPError as exc:
            status = exc.code
            http_status = status
            retry_after = (
                _parse_retry_after(exc.headers.get("Retry-After"))
                if status == 429 and exc.headers
                else None
            )
            exc.close()
            code = _map_http_status(status)
            err_code = code
            if code == "RATE_LIMITED" and attempt == 0:
                delay = min(10.0, max(2.0, retry_after or 0.0))
                time.sleep(delay)
                continue
            raise SourceError(
                code,
                f"HTTP {status} 请求失败",
                retry_after=retry_after,
            ) from None
        except TimeoutError:
            err_code = "TIMEOUT"
            raise SourceError("TIMEOUT", "数据源请求超时") from None
        except URLError as exc:
            err_code = "TIMEOUT" if isinstance(exc.reason, TimeoutError) else "SOURCE_UNAVAILABLE"
            if isinstance(exc.reason, TimeoutError):
                raise SourceError("TIMEOUT", "数据源请求超时") from None
            raise SourceError("SOURCE_UNAVAILABLE", f"网络连接失败: {exc.reason}") from None
        except (OSError, HTTPException) as exc:
            err_code = "SOURCE_UNAVAILABLE"
            raise SourceError("SOURCE_UNAVAILABLE", f"网络传输异常: {exc}") from None
        except ValueError as exc:
            err_code = "SOURCE_RESPONSE"
            raise SourceError("SOURCE_RESPONSE", f"请求或响应参数无效: {exc}") from None
        finally:
            if req_meta is not None:
                append_request_log(
                    {
                        "event": "http",
                        "method": method,
                        **req_meta,
                        "attempt": attempt + 1,
                        "status": http_status,
                        "error_code": err_code,
                        "response_bytes": resp_bytes,
                        "duration_sec": round(time.monotonic() - t0, 4),
                    }
                )

    raise SourceError("RATE_LIMITED", "请求被限流且重试耗尽")


def decode_json(text: str | bytes) -> Any:
    """先尝试标准 JSON 解码，失败后再剥离 `var x=(...)` 或 `callback(...)` 外壳。"""
    if isinstance(text, bytes):
        try:
            decoded_text = text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SourceError("SOURCE_RESPONSE", "响应字节无法按 UTF-8 解码") from exc
    elif isinstance(text, str):
        decoded_text = text
    else:
        raise SourceError("SOURCE_RESPONSE", f"预期文本或字节，收到: {type(text).__name__}")

    stripped = decoded_text.strip()
    if not stripped:
        raise SourceError("SOURCE_RESPONSE", "响应内容为空")

    try:
        return json.loads(stripped)
    except ValueError:
        pass

    for pattern in (_VAR_WRAPPER_RE, _JSONP_WRAPPER_RE):
        match = pattern.match(stripped)
        if match is not None:
            try:
                return json.loads(match.group(1))
            except ValueError:
                break

    raise SourceError("SOURCE_RESPONSE", "响应不是有效的 JSON 或 JSONP 格式")


_CHUNK_SIZE = 1024 * 1024


def _content_length(response: Any) -> int | None:
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("Content-Length")
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    return None


def download_to_file(
    url: str,
    dest: str | Path,
    *,
    timeout: float = 60,
    opener: Callable[..., Any] | None = None,
) -> int:
    """流式分块下载文件到目标旁路临时文件并原子替换；校验 Content-Length 并支持断点续传；异常信息绝不含 url。"""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    open_fn = build_opener(_NoRedirect()).open if opener is None else opener

    total_bytes = 0
    expected_len: int | None = None
    try:
        for attempt in range(3):
            req_headers = {"User-Agent": DEFAULT_USER_AGENT}
            if attempt > 0:
                req_headers["Range"] = f"bytes={total_bytes}-"
            request = Request(url, headers=req_headers, method="GET")
            with open_fn(request, timeout=timeout) as response:
                if attempt == 0:
                    expected_len = _content_length(response)
                    mode = "wb"
                else:
                    status = getattr(response, "status", 206)
                    if status != 206:
                        raise SourceError(
                            "SOURCE_UNAVAILABLE",
                            f"下载中断且服务端不支持续传 ({total_bytes}/{expected_len} 字节)",
                        )
                    mode = "ab"
                with tmp_path.open(mode) as fp:
                    while True:
                        chunk = response.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        fp.write(chunk)
                        total_bytes += len(chunk)
            if expected_len is None or total_bytes >= expected_len:
                break
        if expected_len is not None and total_bytes != expected_len:
            raise SourceError(
                "SOURCE_UNAVAILABLE",
                f"下载文件不完整 ({total_bytes}/{expected_len} 字节)",
            )
        os.replace(tmp_path, dest_path)
        return total_bytes
    except SourceError:
        raise
    except HTTPError as exc:
        status = exc.code
        exc.close()
        raise SourceError(_map_http_status(status), f"文件下载失败 HTTP {status}") from None
    except TimeoutError:
        raise SourceError("TIMEOUT", "文件下载请求超时") from None
    except URLError:
        raise SourceError("SOURCE_UNAVAILABLE", "文件下载网络连接失败") from None
    except (OSError, HTTPException):
        raise SourceError("SOURCE_UNAVAILABLE", "文件下载读写或传输异常") from None
    except ValueError:
        raise SourceError("SOURCE_RESPONSE", "文件下载请求参数无效") from None
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
