"""Concrete OKX V5 REST transport: HMAC signing, Demo/Live flag, fail-soft error dicts.

Implements the ``OkxTransport`` protocol of ``subsystems.execution.okx_exec``. Every
error (HTTP, network, JSON) is returned as ``{"code": ..., "msg": ..., "data": []}``;
this module never raises out of ``request`` / ``public_request``. Standard library only.
"""

import base64
import hashlib
import hmac
import http.client
import json
import math
import os
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

JsonBody = dict[str, Any] | list[dict[str, Any]] | None
# ``(method, url, headers, data, timeout) -> (http_status, raw_body)``; raises on network errors.
HttpFn = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]

DEFAULT_BASE_URL = "https://www.okx.com"
_PLACEHOLDER = "YOUR_"


def _urllib_http(method: str, url: str, headers: dict[str, str], data: bytes | None,
                 timeout: float) -> tuple[int, bytes]:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https url: {url}")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as e:
        return int(e.code), e.read()


ConnFactory = Callable[[str, int, float], http.client.HTTPConnection]
# Idle keep-alive socket closed by the peer: safe to reconnect and resend an idempotent GET.
_STALE_ERRORS: tuple[type[BaseException], ...] = (
    http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError,
)


def _https_conn(host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    return http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())


class KeepAliveHttp:
    """``HttpFn`` over a thread-local pool of persistent ``HTTPSConnection`` s (one per host/thread).

    A stale idle socket is reconnected and retried ONCE for ``GET``; a non-idempotent ``POST`` is
    retried only on ``CannotSendRequest`` (raised before any byte is written), otherwise the error
    propagates (fail closed: the order may exist, it is never sent twice). Any timeout / TLS error
    or a ``will_close`` response closes the socket.
    """

    def __init__(self, conn_factory: ConnFactory | None = None) -> None:
        self.conn_factory: ConnFactory = conn_factory or _https_conn
        self._local = threading.local()

    def _pool(self) -> dict[tuple[str, int], http.client.HTTPConnection]:
        pool: dict[tuple[str, int], http.client.HTTPConnection] | None = getattr(self._local, "pool", None)
        if pool is None:
            pool = self._local.pool = {}
        return pool

    def _drop(self, key: tuple[str, int]) -> None:
        conn = self._pool().pop(key, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001, S110 - closing a broken socket is best-effort
                pass

    def _once(self, key: tuple[str, int], method: str, target: str, headers: dict[str, str],
              data: bytes | None, timeout: float) -> tuple[int, bytes]:
        pool = self._pool()
        conn = pool.get(key)
        if conn is None:
            conn = pool[key] = self.conn_factory(key[0], key[1], timeout)
        conn.request(method, target, body=data, headers={**headers, "Connection": "keep-alive"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.will_close:
            self._drop(key)
        return int(resp.status), raw

    def __call__(self, method: str, url: str, headers: dict[str, str], data: bytes | None,
                 timeout: float) -> tuple[int, bytes]:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise ValueError(f"refusing non-https url: {url}")
        key = (parts.hostname, parts.port or 443)
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        idempotent = method.upper() == "GET"
        for attempt in range(2):
            try:
                return self._once(key, method, target, headers, data, timeout)
            except http.client.CannotSendRequest:
                self._drop(key)
                if attempt:
                    raise
            except _STALE_ERRORS:
                self._drop(key)
                if attempt or not idempotent:
                    raise
            except (OSError, http.client.HTTPException):  # timeout / TLS / reset: never reuse
                self._drop(key)
                raise
        raise RuntimeError("unreachable")  # pragma: no cover


def utc_timestamp(now: datetime | None = None) -> str:
    """OKX ``OK-ACCESS-TIMESTAMP``: UTC ISO-8601 with milliseconds and a ``Z`` suffix."""
    dt = now or datetime.now(timezone.utc)  # noqa: UP017 - 3.10 compat
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"  # noqa: UP017


def sign(secret_key: str, timestamp: str, method: str, request_path: str, body: str = "") -> str:
    """base64(HMAC-SHA256(secret, ts + METHOD + path_with_query + body))."""
    msg = timestamp + method.upper() + request_path + body
    mac = hmac.new(secret_key.encode("utf-8"), msg.encode("utf-8"), digestmod=hashlib.sha256)
    return base64.b64encode(mac.digest()).decode("utf-8")


def path_with_query(path: str, params: Mapping[str, Any] | None) -> str:
    """``path?k=v`` with keys sorted (deterministic signature input); ``None`` values dropped."""
    if not params:
        return path
    items = sorted((str(k), str(v)) for k, v in params.items() if v is not None)
    return f"{path}?{urllib.parse.urlencode(items)}" if items else path


def _error(code: str, msg: str) -> dict[str, Any]:
    return {"code": code, "msg": msg, "data": []}


class OkxRestTransport:
    """Signed OKX V5 REST client. ``flag`` is ``"1"`` (Demo) or ``"0"`` (Live)."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        passphrase: str,
        flag: str = "1",
        base_url: str = DEFAULT_BASE_URL,
        timeout_sec: float = 10.0,
        http: HttpFn | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if str(flag) not in ("0", "1"):
            raise ValueError(f"flag must be '0' (live) or '1' (demo), got {flag!r}")
        self.api_key = api_key
        self.secret_key = secret_key
        self.passphrase = passphrase
        self.flag = str(flag)
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.http: HttpFn = http or KeepAliveHttp()
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc))  # noqa: UP017
        # ``server - local`` clock offset (sec) applied to the signing timestamp.
        self.time_offset_sec: float = 0.0

    # ------------------------------------------------------------------ plumbing
    def _send(self, method: str, full_path: str, body_str: str, headers: dict[str, str]) -> dict[str, Any]:
        data = body_str.encode("utf-8") if body_str else None
        try:
            status, raw = self.http(method, self.base_url + full_path, headers, data, self.timeout_sec)
        except Exception as e:  # noqa: BLE001 - network failure: unknown outcome, never raise
            return _error("-1", f"network error: {e!r}")
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace")) if raw else None
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and status < 400:
            parsed.setdefault("data", [])
            parsed["code"] = str(parsed.get("code", "-1"))
            return parsed
        if isinstance(parsed, dict) and parsed.get("code") not in (None, "", "0"):
            # OKX error envelopes on HTTP 4xx/5xx still carry the business code (e.g. 50011).
            out = dict(parsed)
            out["code"] = str(parsed.get("code"))
            out.setdefault("data", [])
            return out
        if status >= 400:
            return _error(str(status), raw[:300].decode("utf-8", errors="replace"))
        return _error("-1", "malformed JSON response")

    # ---------------------------------------------------------------- interface
    def request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        body: JsonBody = None,
    ) -> dict[str, Any]:
        """Authenticated call (adds ``x-simulated-trading`` = ``flag``)."""
        method = method.upper()
        full_path = path_with_query(path, params)
        body_str = json.dumps(body, separators=(",", ":")) if body is not None else ""
        now = self.now_fn()
        if self.time_offset_sec != 0.0:
            now = now + timedelta(seconds=self.time_offset_sec)
        ts = utc_timestamp(now)
        headers = {
            "Content-Type": "application/json",
            "OK-ACCESS-KEY": self.api_key,
            "OK-ACCESS-SIGN": sign(self.secret_key, ts, method, full_path, body_str),
            "OK-ACCESS-TIMESTAMP": ts,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            "x-simulated-trading": self.flag,
        }
        return self._send(method, full_path, body_str, headers)

    def public_request(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Unauthenticated GET without ``x-simulated-trading``: always real live market data."""
        return self._send("GET", path_with_query(path, params), "", {"Content-Type": "application/json"})

    def sync_server_time(self) -> float | None:
        """Set ``time_offset_sec`` from ``/public/time`` (``server - local``); ``None`` (unchanged) on error."""
        try:
            res = self.public_request("/api/v5/public/time")
            if str(res.get("code")) != "0":
                return None
            server_sec = int(res["data"][0]["ts"]) / 1000.0
            offset = server_sec - self.now_fn().timestamp()
        except Exception:  # noqa: BLE001 - network / parse failure keeps the previous offset
            return None
        if not math.isfinite(offset):
            return None
        self.time_offset_sec = offset
        return self.time_offset_sec


# ------------------------------------------------------------------- credentials
def _clean(val: object) -> str:
    s = str(val or "").strip()
    return "" if not s or s.startswith(_PLACEHOLDER) else s


def _from_mapping(raw: Mapping[str, Any]) -> dict[str, str] | None:
    out = {
        "API_KEY": _clean(raw.get("API_KEY")),
        "SECRET_KEY": _clean(raw.get("SECRET_KEY")),
        "PASSPHRASE": _clean(raw.get("PASSPHRASE")),
        "FLAG": str(raw.get("FLAG") if raw.get("FLAG") is not None else "").strip(),
    }
    if not (out["API_KEY"] and out["SECRET_KEY"] and out["PASSPHRASE"]):
        return None
    return out


def load_okx_credentials(
    keys_path: str | None,
    expected_flag: str,
    env: Mapping[str, str] | None = None,
    search_paths: tuple[str, ...] = (),
) -> dict[str, str]:
    """``{API_KEY, SECRET_KEY, PASSPHRASE, FLAG}`` from the environment.

    Reads ``OKX_API_KEY`` / ``OKX_SECRET_KEY`` / ``OKX_PASSPHRASE`` / ``OKX_FLAG``. No file is
    ever read unless the caller explicitly passes ``keys_path`` or ``search_paths``.

    Raises ``ValueError`` if nothing usable is found, an explicit ``keys_path`` is
    unreadable, or the credentials' ``FLAG`` differs from ``expected_flag`` (a missing
    ``FLAG`` is a mismatch: Demo keys must never be mistaken for Live ones or vice versa).
    """
    env = os.environ if env is None else env
    candidates: list[str] = []
    if keys_path:
        if not os.path.isfile(keys_path):
            raise ValueError(f"keys file not found: {keys_path}")
        candidates.append(keys_path)
    candidates.extend(p for p in search_paths if p not in candidates)
    creds: dict[str, str] | None = None
    source = ""
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError) as e:
            if path == keys_path:
                raise ValueError(f"cannot read keys file {path}: {e}") from e
            continue
        creds = _from_mapping(raw) if isinstance(raw, dict) else None
        if creds is not None:
            source = path
            break
        if path == keys_path:
            raise ValueError(f"keys file {path} lacks API_KEY / SECRET_KEY / PASSPHRASE")
    if creds is None:
        creds = _from_mapping({
            "API_KEY": env.get("OKX_API_KEY"), "SECRET_KEY": env.get("OKX_SECRET_KEY"),
            "PASSPHRASE": env.get("OKX_PASSPHRASE"), "FLAG": env.get("OKX_FLAG"),
        })
        source = "env"
    if creds is None:
        raise ValueError("no OKX credentials found (set OKX_API_KEY / OKX_SECRET_KEY / OKX_PASSPHRASE / OKX_FLAG)")
    if creds["FLAG"] != str(expected_flag):
        raise ValueError(
            f"credential FLAG mismatch ({source}): credentials FLAG={creds['FLAG']!r}, "
            f"expected {str(expected_flag)!r}; refusing to start"
        )
    return creds
