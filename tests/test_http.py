"""data.http 单元测试（全离线假 opener）。"""

from __future__ import annotations

from email.message import Message
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from data.http import SourceError, _HOST_LAST_REQUEST, decode_json, download_to_file, fetch


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


def _make_http_error(code: int, headers: dict[str, str] | None = None) -> HTTPError:
    msg = Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return HTTPError("https://example.test", code, "err", msg, io.BytesIO(b""))


class HttpTests(unittest.TestCase):
    def setUp(self) -> None:
        _HOST_LAST_REQUEST.clear()

    def test_http_429_retries_once_and_maps_other_statuses(self) -> None:
        calls = 0

        def opener_429_then_ok(req, timeout=15):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _make_http_error(429, {"Retry-After": "3"})
            return _FakeResponse(b'{"ok":true}')

        with patch("data.http.time.sleep") as sleep_mock:
            body, received = fetch("https://host-a.test/api", opener=opener_429_then_ok)

        self.assertEqual(body, b'{"ok":true}')
        self.assertIsNotNone(received.tzinfo)
        self.assertEqual(calls, 2)
        sleep_mock.assert_called_once_with(3.0)

        def opener_always_429(req, timeout=15):
            raise _make_http_error(429, {"Retry-After": "30"})

        with patch("data.http.time.sleep") as sleep_mock:
            with self.assertRaises(SourceError) as ctx:
                fetch("https://host-b.test/api", opener=opener_always_429)
        self.assertEqual(ctx.exception.code, "RATE_LIMITED")
        sleep_mock.assert_called_once_with(10.0)

        for status, expected_code in [
            (401, "ACCESS_DENIED"),
            (403, "ACCESS_DENIED"),
            (408, "TIMEOUT"),
            (504, "TIMEOUT"),
            (500, "SOURCE_UNAVAILABLE"),
            (502, "SOURCE_UNAVAILABLE"),
            (404, "SOURCE_RESPONSE"),
        ]:
            def opener_status(req, timeout=15, _s=status):
                raise _make_http_error(_s)

            with self.subTest(status=status):
                with self.assertRaises(SourceError) as ctx:
                    fetch("https://host-c.test/api", opener=opener_status)
                self.assertEqual(ctx.exception.code, expected_code)

        def opener_url_err(req, timeout=15):
            raise URLError("refused")

        with self.assertRaises(SourceError) as ctx:
            fetch("https://host-d.test/api", opener=opener_url_err)
        self.assertEqual(ctx.exception.code, "SOURCE_UNAVAILABLE")

        def opener_timeout_url_err(req, timeout=15):
            raise URLError(TimeoutError("timed out"))

        with self.assertRaises(SourceError) as ctx:
            fetch("https://host-e.test/api", opener=opener_timeout_url_err)
        self.assertEqual(ctx.exception.code, "TIMEOUT")

    def test_host_min_interval_paces_requests(self) -> None:
        clock = [100.0]

        def fake_monotonic() -> float:
            return clock[0]

        def fake_sleep(sec: float) -> None:
            clock[0] += sec

        def ok_opener(req, timeout=15):
            return _FakeResponse(b"{}")

        with patch("data.http.time.monotonic", side_effect=fake_monotonic):
            with patch("data.http.time.sleep", side_effect=fake_sleep) as sleep_mock:
                fetch("https://throttled.test/1", min_interval=0.2, opener=ok_opener)
                fetch("https://throttled.test/2", min_interval=0.2, opener=ok_opener)

        sleep_mock.assert_called_once()
        self.assertAlmostEqual(sleep_mock.call_args[0][0], 0.2, places=6)

    def test_decode_json_and_jsonp(self) -> None:
        self.assertEqual(decode_json('{"a": 1, "s": "x(1)"}'), {"a": 1, "s": "x(1)"})
        self.assertEqual(decode_json(b'[{"k": 2}]'), [{"k": 2}])
        self.assertEqual(decode_json("/* comment */var result=([1, 2]);"), [1, 2])
        self.assertEqual(decode_json('cb({"ok": true});'), {"ok": True})

        for bad in ("", "not json", "cb(bad json)", 123):
            with self.subTest(bad=bad):
                with self.assertRaises(SourceError) as ctx:
                    decode_json(bad)  # type: ignore[arg-type]
                self.assertEqual(ctx.exception.code, "SOURCE_RESPONSE")

    def test_download_to_file_atomic_and_redacts_url_in_errors(self) -> None:
        secret_url = "https://s3.example.test/bucket/dump.parquet?X-Amz-Signature=supersecret"
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "sub" / "file.parquet"
            chunks = [b"PAR1", b"data", b""]

            class _StreamResp:
                def read(self, n: int = -1) -> bytes:
                    return chunks.pop(0) if chunks else b""

                def __enter__(self):
                    return self

                def __exit__(self, *args) -> None:
                    return None

            def ok_opener(req, timeout=60):
                self.assertNotIn("X-api-key", req.headers)
                return _StreamResp()

            written = download_to_file(secret_url, dest, opener=ok_opener)
            self.assertEqual(written, 8)
            self.assertEqual(dest.read_bytes(), b"PAR1data")
            self.assertEqual(list(dest.parent.iterdir()), [dest])

            def fail_opener(req, timeout=60):
                raise _make_http_error(403)

            with self.assertRaises(SourceError) as ctx:
                download_to_file(secret_url, dest, opener=fail_opener)
            self.assertEqual(ctx.exception.code, "ACCESS_DENIED")
            self.assertNotIn("supersecret", str(ctx.exception))
            self.assertNotIn("s3.example.test", str(ctx.exception))
            self.assertEqual(dest.read_bytes(), b"PAR1data")

            class _PartialResp:
                def __init__(self, body: bytes, *, headers: dict[str, str] | None = None, status: int = 200) -> None:
                    self._chunks = [body, b""]
                    self.headers = headers or {}
                    self.status = status

                def read(self, n: int = -1) -> bytes:
                    return self._chunks.pop(0) if self._chunks else b""

                def __enter__(self):
                    return self

                def __exit__(self, *args) -> None:
                    return None

            resume_calls: list[str | None] = []

            def resume_opener(req, timeout=60):
                rng = req.headers.get("Range")
                resume_calls.append(rng)
                if rng is None:
                    return _PartialResp(b"PAR1", headers={"Content-Length": "8"}, status=200)
                self.assertEqual(rng, "bytes=4-")
                return _PartialResp(b"data", headers={"Content-Length": "4"}, status=206)

            resumed_bytes = download_to_file(secret_url, dest, opener=resume_opener)
            self.assertEqual(resumed_bytes, 8)
            self.assertEqual(resume_calls, [None, "bytes=4-"])
            self.assertEqual(dest.read_bytes(), b"PAR1data")

            def always_short_opener(req, timeout=60):
                return _PartialResp(b"ab", headers={"Content-Length": "10"}, status=200 if "Range" not in req.headers else 206)

            with self.assertRaises(SourceError) as ctx_short:
                download_to_file(secret_url, dest, opener=always_short_opener)
            self.assertEqual(ctx_short.exception.code, "SOURCE_UNAVAILABLE")
            self.assertNotIn("supersecret", str(ctx_short.exception))


if __name__ == "__main__":
    unittest.main()
