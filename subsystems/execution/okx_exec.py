"""Sole OKX V5 executor: WAL-before-send, rate limiting, leverage cache, fail-closed results.

Net mode only (``posSide="net"``). Standard library only.
"""

import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal, Protocol

from core.kernel import ExchangeStop, StopDirective
from core.netting_book import ExecMode
from core.state import _ALGO_GONE_CODES, record_pending_order
from core.types import OrderResult, OrderStatus, parse_finite_float

_CL_ID_RE = re.compile(r"^[A-Za-z0-9]{1,32}$")
_RATE_LIMIT_CODES = frozenset({"429", "50011"})
_UNCERTAIN_CODES = frozenset({"524", "51603", "50001", "50004", "50013", "50026"})
_TERMINAL = ("filled", "partial", "canceled", "rejected")
_CANCEL_ALGOS_BATCH = 10  # OKX V5 cancel-algos accepts at most 10 orders per request
_ALGO_CONFIRMED = ("0", "51400")  # explicit per-row codes that mean the algo is gone
# Smart Maker: explicit rejects (never swept) and unknown-state codes (never swept, fail closed).
_SM_REJECT_CODES = frozenset({
    "429", "50011", "51000", "51006", "51008", "51009", "51010", "51016", "51020", "51169", "51170",
})
_UNKNOWN_STATE_CODES = frozenset({
    "-1", "408", "500", "502", "503", "504", "520", "522", "524", "50001", "50004", "50013", "50026",
})
# OKX API key / passphrase / signature / timestamp-skew errors: rejected at the gateway, before matching.
_AUTH_REJECT_CODES = frozenset({"50101", "50102", "50103", "50104", "50105", "50111", "50113"})
_ORDER_ABSENT = "51603"
SWEEP_CODE_PREFIX = "sweep:"  # raw_code of a parent result whose taker sweep is uncertain
_MAX_CANCEL_ROUNDS = 3
_ABSENT_CONFIRMATIONS = 3
_LEV_PROBE = (5, 3, 2, 1)
_LEV_FAIL_COOLDOWN_SEC = 60.0
_IOC_EXTRA_POLLS = 2
_IOC_POLL_SEC = 0.2
_SEQ_RE = re.compile(r"(\d+)$")
# A pending stop within this distance of the wanted trigger is adopted on ``51088``.
_ADOPT_STOP_BPS = 50.0

JsonBody = dict[str, Any] | list[dict[str, Any]] | None


class OkxTransport(Protocol):
    def request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        body: JsonBody = None,
    ) -> dict[str, Any]: ...


class TokenBucket:
    """Shared REST token bucket; blocks (via ``sleeper``) until tokens are available."""

    def __init__(
        self,
        rate_per_sec: float,
        capacity: float,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        if rate_per_sec <= 0 or capacity <= 0:
            raise ValueError("rate_per_sec and capacity must be positive")
        self.rate = float(rate_per_sec)
        self.capacity = float(capacity)
        self.clock = clock or time.monotonic
        self.sleeper = sleeper or time.sleep
        self._tokens = self.capacity
        self._last = self.clock()

    def _refill(self) -> None:
        now = self.clock()
        self._tokens = min(self.capacity, self._tokens + max(0.0, now - self._last) * self.rate)
        self._last = now

    def acquire(self, tokens: float = 1.0) -> None:
        if tokens > self.capacity:
            raise ValueError(f"cannot acquire {tokens} tokens from capacity {self.capacity}")
        self._refill()
        while self._tokens < tokens:
            wait = (tokens - self._tokens) / self.rate
            self.sleeper(wait)
            before = self._tokens
            self._refill()
            if self._tokens <= before:  # clock did not advance (fake clock): credit the wait
                self._tokens = min(self.capacity, before + wait * self.rate)
        self._tokens -= tokens


def _code(res: object) -> str:
    return str(res.get("code", "-1")) if isinstance(res, dict) else "-1"


def _first_row(res: object) -> dict[str, Any]:
    if isinstance(res, dict):
        data = res.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data[0]
    return {}


def _fmt(val: float) -> str:
    # 12 significant digits via Decimal: keeps sub-cent precision without printing
    # IEEE-754 binary noise on large prices, e.g. 41327.4 -> "41327.400000000001".
    if not math.isfinite(val):
        raise ValueError(f"non-finite value: {val!r}")
    if abs(val) < 1e-12:
        return "0"
    s = format(Decimal(f"{val:.12g}").normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def is_unknown_state_code(code: str) -> bool:
    """OKX / HTTP codes after which an order's existence and fill are unknown."""
    return code in _UNKNOWN_STATE_CODES or (len(code) == 3 and code.isdigit() and code.startswith("5"))


def is_explicit_maker_reject(code: str) -> bool:
    """Codes proving a post-only order never rested: ``_SM_REJECT_CODES`` or ``51xxx`` not unknown-state.

    Every other non-zero code (``50000``, ``50014``, 5xx, unlisted) is treated as unknown (fail closed).
    """
    if code in _SM_REJECT_CODES or code in _AUTH_REJECT_CODES:
        return True
    return code.startswith("51") and code not in _UNCERTAIN_CODES and not is_unknown_state_code(code)


def _pos_finite(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0


def maker_price(
    side: Literal["buy", "sell"],
    limit_px: float | None,
    best_bid: float | None,
    best_ask: float | None,
    tick_sz: float = 0.0,
    offset_bps: float = 0.0,
) -> float | None:
    """Post-only price: join ``best_bid`` (buy) / ``best_ask`` (sell) on the tick grid, else ``limit_px``.

    Buys round down and sells round up, so the order never crosses the touch. With
    ``offset_bps > 0`` the price is placed ``offset_bps`` PASSIVELY away from the touch (buy below
    the bid, sell above the ask; falls back to ``limit_px`` as the base when the quote is missing).
    """
    if (not isinstance(offset_bps, (int, float)) or isinstance(offset_bps, bool)
            or not math.isfinite(offset_bps) or offset_bps < 0.0):
        raise ValueError(f"invalid offset_bps {offset_bps!r}")
    quote = best_bid if side == "buy" else best_ask
    if offset_bps > 0.0:
        if quote is not None and _pos_finite(quote):
            base = float(quote)
        elif limit_px is not None and _pos_finite(limit_px):
            base = float(limit_px)
        else:
            return None
        if side == "buy":
            raw = base * (1.0 - offset_bps / 1e4)
            px = math.floor(raw / tick_sz + 1e-9) * tick_sz if _pos_finite(tick_sz) else raw
        else:
            raw = base * (1.0 + offset_bps / 1e4)
            px = math.ceil(raw / tick_sz - 1e-9) * tick_sz if _pos_finite(tick_sz) else raw
        return px if _pos_finite(px) else None
    if quote is None or not _pos_finite(quote):
        return limit_px
    if not _pos_finite(tick_sz):
        return float(quote)
    if side == "buy":
        return math.floor(quote / tick_sz + 1e-9) * tick_sz
    return math.ceil(quote / tick_sz - 1e-9) * tick_sz


def sweep_cl_ord_id(cl_ord_id: str) -> str:
    """Deterministic child clOrdId for the taker sweep of ``cl_ord_id`` (alphanumeric, <= 32)."""
    return f"{cl_ord_id[:31]}S"


@dataclass(frozen=True)
class MakerOrder:
    """One ``SMART_MAKER`` leg of ``OkxExecutor.execute_batch_smart_maker``."""

    cl_ord_id: str
    inst_id: str
    side: Literal["buy", "sell"]
    sz: float
    reduce_only: bool = False
    limit_px: float | None = None
    best_bid: float | None = None
    best_ask: float | None = None
    tick_sz: float = 0.0
    max_spread_bps: float = 25.0
    spread_bps: float = 0.0
    ttl_sec: float = 0.0
    offset_bps: float = 0.0


@dataclass
class _MakerLeg:
    order: MakerOrder
    ord_id: str = ""
    state: str = "live"  # live | filled | canceled | absent | uncertain
    filled: float = 0.0
    avg_px: float = 0.0
    absent: int = 0
    code: str = ""
    # Exchange-initiated cancel (e.g. a crossing ``post_only`` auto-canceled by the matching engine)
    # observed during the wait window, BEFORE any cancel of ours.
    exchange_canceled: bool = False
    # Fill already reported through ``on_leg_progress`` while the leg was still resting.
    reported_fill: float = 0.0

    @property
    def terminal(self) -> bool:
        return self.state in ("filled", "canceled", "absent")


LegFilledCallback = Callable[[int, OrderResult], None]
# ``(k, post_only_canceled_result) -> replacement MakerOrder | None``: in-window requote of an auto-cancel.
LegCanceledCallback = Callable[[int, OrderResult], "MakerOrder | None"]
# ``(k, cumulative_filled)``: a still-resting leg got (more) partial fill.
LegProgressCallback = Callable[[int, float], None]
POST_ONLY_CANCELED = "post_only_canceled"


class OkxExecutor:
    """The only component allowed to talk to OKX trade/account endpoints."""

    # ``execute_batch_smart_maker`` accepts ``on_leg_filled`` (per-fill callbacks inside the TTL window).
    supports_on_leg_filled: bool = True
    # ... and ``on_leg_canceled`` (in-window requote) / ``on_leg_progress`` (partial-fill) callbacks.
    supports_leg_callbacks: bool = True
    # ... and ``on_leg_rejected`` (a leg refused at the post never waits for the window).
    supports_on_leg_rejected: bool = True

    def __init__(
        self,
        transport: OkxTransport,
        wal_path: str,
        bucket: TokenBucket,
        leverage: int = 5,
        max_429_retries: int = 4,
        default_maker_ttl_sec: float = 8.0,
        enable_taker_sweep: bool = False,
        should_abort: Callable[[], bool] | None = None,
    ) -> None:
        self.transport = transport
        self.wal_path = wal_path
        self.bucket = bucket
        self.leverage = int(leverage)
        self.max_429_retries = int(max_429_retries)
        self.backoff_base_sec = 0.2
        self.backoff_cap_sec = 5.0
        self._lev_cache: dict[tuple[str, str], int] = {}
        self._lev_max_cache: dict[str, int] = {}
        self._lev_fail_until: dict[tuple[str, str], float] = {}
        self.should_abort = should_abort
        self.last_wait_aborted = False
        # algoId of the stop placed by the last successful ``sync_stop_order`` ("" if none).
        self.last_synced_algo_id: str = ""
        # Every clOrdId (incl. a compaction checkpoint's max) seen by the last ``replay_wal``.
        self.wal_seen_cl_ord_ids: set[str] = set()
        self._failed_algo_cancels: dict[str, list[str]] = {}
        self.default_maker_ttl_sec = float(default_maker_ttl_sec)
        self.enable_taker_sweep = bool(enable_taker_sweep)
        self.maker_poll_sec = 1.0
        self.cancel_retry_sec = 0.25
        # OKX ``acctLv`` of the last successful ``/account/config`` ("" until verified): ``"2"`` (single-currency
        # margin) never counts ``USDG`` as USDT-swap collateral.
        self.acct_lv: str = ""
        # ``algoId -> side`` of every stop known live (placed here / sniffed from pending algos);
        # a ``replace`` whose new side differs never amends across the flip.
        self._stop_sides: dict[str, str] = {}
        # ``inst_id -> leverage`` actually set when the fallback clamped below ``leverage``.
        self.clamped_leverage: dict[str, float] = {}

    # --------------------------------------------------------------- plumbing
    def request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        body: JsonBody = None,
    ) -> dict[str, Any]:
        """Rate-limited REST call with bounded exponential backoff on 429 / 50011."""
        res = self._request(method, path, params=params, body=body)
        if (method.upper() == "GET" and path.startswith("/api/v5/trade/orders-algo-pending")
                and _code(res) == "0"):
            self._sniff_stop_sides(res)
        return res

    def _sniff_stop_sides(self, res: dict[str, Any]) -> None:
        data = res.get("data")
        if not isinstance(data, list):
            return
        for row in data:
            if not isinstance(row, dict):
                continue
            algo_id = str(row.get("algoId") or "").strip()
            side = str(row.get("side") or "").strip()
            if algo_id and side in ("buy", "sell"):
                self._stop_sides[algo_id] = side

    def record_known_stops(self, stops: Mapping[str, Sequence[ExchangeStop]]) -> None:
        """Record the side of every known live exchange stop (``algoId -> side``)."""
        for rows in stops.values():
            for stop in rows:
                if stop.algo_id and stop.side in ("buy", "sell"):
                    self._stop_sides[stop.algo_id] = stop.side

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        body: JsonBody = None,
    ) -> dict[str, Any]:
        attempt = 0
        while True:
            self.bucket.acquire()
            rate_limited = False
            try:
                res = self.transport.request(method, path, params=params, body=body)
            except Exception as e:
                if getattr(e, "status", None) != 429 or attempt >= self.max_429_retries:
                    raise
                rate_limited = True
                res = {"code": "429", "msg": str(e), "data": []}
            if not rate_limited and _code(res) not in _RATE_LIMIT_CODES:
                return res
            if attempt >= self.max_429_retries:
                return res
            self.bucket.sleeper(min(self.backoff_cap_sec, self.backoff_base_sec * (2**attempt)))
            attempt += 1

    def _wal_append(self, rec: dict[str, Any]) -> None:
        parent = os.path.dirname(os.path.abspath(self.wal_path))
        os.makedirs(parent, exist_ok=True)
        line = json.dumps(rec, sort_keys=True, allow_nan=False)
        fd = os.open(self.wal_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    # ---------------------------------------------------------------- account
    def verify_account_mode(self, expected_flag: str) -> tuple[bool, str]:
        flag = getattr(self.transport, "flag", None)
        if flag is None or str(flag) != str(expected_flag):
            return False, f"flag mismatch: transport={flag!r} expected={expected_flag!r}"
        try:
            res = self.request("GET", "/api/v5/account/config")
        except Exception as e:  # noqa: BLE001 - fail closed on any error
            return False, f"account config error: {e!r}"
        if _code(res) != "0":
            return False, f"account config code {_code(res)}"
        row = _first_row(res)
        acct_lv = str(row.get("acctLv") or "").strip()
        self.acct_lv = acct_lv
        pos_mode = str(row.get("posMode") or "")
        if pos_mode != "net_mode":
            return False, f"posMode must be net_mode, got {pos_mode!r}"
        if acct_lv and acct_lv not in ("2", "3"):
            # Simple ("1") cannot trade swaps cross; Portfolio Margin ("4") rejects closeFraction stops (51332).
            return False, f"acctLv must be '2' or '3', got {acct_lv!r}"
        return True, "ok"

    def _set_leverage(self, inst_id: str, mgn_mode: str, lev: int) -> str:
        """POST set-leverage; the response code (``"-1"`` on a transport exception)."""
        body = {"instId": inst_id, "lever": str(lev), "mgnMode": mgn_mode}
        try:
            res = self.request("POST", "/api/v5/account/set-leverage", body=body)
        except Exception:  # noqa: BLE001 - leverage unknown: refuse to trade
            return "-1"
        return _code(res)

    def _max_leverage(self, inst_id: str) -> int | None:
        """Instrument max leverage from ``/public/instruments`` (``lever``), if available."""
        try:
            res = self.request("GET", "/api/v5/public/instruments", params={"instType": "SWAP", "instId": inst_id})
        except Exception:  # noqa: BLE001 - fall back to probing
            return None
        if _code(res) != "0":
            return None
        lev = parse_finite_float(_first_row(res).get("lever"))
        return int(lev) if lev is not None and lev >= 1.0 else None

    def ensure_leverage(self, inst_id: str, mgn_mode: str = "cross") -> bool:
        key = (inst_id, mgn_mode)
        target = self._lev_max_cache.get(inst_id, self.leverage)
        if self._lev_cache.get(key) == target:
            return True
        if self._lev_fail_until.get(key, -math.inf) > self.bucket.clock():
            return False
        code = self._set_leverage(inst_id, mgn_mode, target)
        if code == "0":
            self._lev_cache[key] = target
            return True
        if not code.startswith("51"):
            return False  # network / auth / unknown: leverage unconfirmed, refuse (no clamp)
        # Explicit leverage reject (e.g. above the instrument max): clamp down.
        max_lev = self._max_leverage(inst_id)
        if max_lev is not None:
            candidates = [min(target, max_lev)] if min(target, max_lev) < target else []
        else:
            candidates = sorted({min(self.leverage, p) for p in _LEV_PROBE if p < target}, reverse=True)
        for lev in candidates:
            c = self._set_leverage(inst_id, mgn_mode, lev)
            if c == "0":
                self._lev_max_cache[inst_id] = lev
                self._lev_cache[key] = lev
                if lev < self.leverage:
                    self.clamped_leverage[inst_id] = float(lev)
                return True
            if not c.startswith("51"):
                return False
        self._lev_fail_until[key] = self.bucket.clock() + _LEV_FAIL_COOLDOWN_SEC
        return False

    # ----------------------------------------------------------------- orders
    def _result(
        self, status: OrderStatus, cl: str, inst_id: str, side: Literal["buy", "sell"], sz: float,
        filled: float = 0.0, avg_px: float = 0.0, ord_id: str = "", code: str = "", msg: str = "",
    ) -> OrderResult:
        if status in _TERMINAL or status == "uncertain":
            self._wal_append({"type": "result", "cl_ord_id": cl, "status": status, "filled_sz": filled})
        return OrderResult(status, inst_id, side, sz, filled, avg_px, cl, ord_id, code, msg)

    def _query(self, inst_id: str, cl: str) -> dict[str, Any] | None:
        try:
            res = self.request("GET", "/api/v5/trade/order", params={"instId": inst_id, "clOrdId": cl})
        except Exception:  # noqa: BLE001 - query failure means unknown state
            return None
        if _code(res) != "0":
            return None
        row = _first_row(res)
        return row or None

    def _cancel(self, inst_id: str, cl: str) -> None:
        try:
            self.request("POST", "/api/v5/trade/cancel-order", body={"instId": inst_id, "clOrdId": cl})
        except Exception:  # noqa: BLE001 - the follow-up query decides the outcome
            return

    def execute_order(
        self,
        cl_ord_id: str,
        inst_id: str,
        side: Literal["buy", "sell"],
        sz: float,
        mode: ExecMode,
        reduce_only: bool = False,
        limit_px: float | None = None,
        ttl_sec: float = 0.0,
        max_spread_bps: float = 25.0,
        spread_bps: float = 0.0,
        now_ts: float = 0.0,
        best_bid: float | None = None,
        best_ask: float | None = None,
        tick_sz: float = 0.0,
        maker_offset_bps: float = 0.0,
    ) -> OrderResult:
        if not isinstance(cl_ord_id, str) or not _CL_ID_RE.fullmatch(cl_ord_id):
            raise ValueError(f"invalid clOrdId {cl_ord_id!r}")
        if not (isinstance(sz, (int, float)) and math.isfinite(sz) and sz > 0):
            raise ValueError(f"invalid size {sz!r}")
        if not reduce_only and (not math.isfinite(spread_bps) or spread_bps > max_spread_bps):
            # Every mode: never open / add risk into a wide or unknown book (reduce-only exits are exempt).
            return OrderResult("rejected", inst_id, side, sz, 0.0, 0.0, cl_ord_id, "", "spread",
                               f"spread {spread_bps} > {max_spread_bps} bps")
        if mode == "SMART_MAKER":
            raw_limit_px = limit_px
            limit_px = maker_price(side, limit_px, best_bid, best_ask, tick_sz, maker_offset_bps)
            if self.enable_taker_sweep:
                if maker_offset_bps > 0.0:
                    # The leg prices itself from the raw inputs: the offset is applied exactly once.
                    order = MakerOrder(cl_ord_id, inst_id, side, float(sz), reduce_only, raw_limit_px,
                                       best_bid, best_ask, tick_sz, max_spread_bps=max_spread_bps,
                                       spread_bps=spread_bps, ttl_sec=ttl_sec, offset_bps=maker_offset_bps)
                else:
                    order = MakerOrder(cl_ord_id, inst_id, side, float(sz), reduce_only, limit_px,
                                       max_spread_bps=max_spread_bps, spread_bps=spread_bps, ttl_sec=ttl_sec)
                return self.execute_batch_smart_maker([order], now_ts)[0]

        def reject(code: str, msg: str) -> OrderResult:
            return OrderResult("rejected", inst_id, side, sz, 0.0, 0.0, cl_ord_id, "", code, msg)

        body: dict[str, Any] = {
            "instId": inst_id,
            "tdMode": "cross",
            "side": side,
            "posSide": "net",
            "clOrdId": cl_ord_id,
            "sz": _fmt(sz),
            "reduceOnly": "true" if reduce_only else "false",
        }
        if mode == "SMART_MAKER":
            if limit_px is None or not math.isfinite(limit_px) or limit_px <= 0:
                return reject("px", "post-only order needs limit_px")
            body.update(ordType="post_only", px=_fmt(limit_px))
        elif mode == "LIMIT_TTL":
            if limit_px is None or not math.isfinite(limit_px) or limit_px <= 0:
                return reject("px", "limit order needs limit_px")
            body.update(ordType="limit", px=_fmt(limit_px))
        elif limit_px is not None and math.isfinite(limit_px) and limit_px > 0:
            body.update(ordType="ioc", px=_fmt(limit_px))
        else:
            body["ordType"] = "market"
        if not reduce_only and not self.ensure_leverage(inst_id):
            return reject("leverage", "could not confirm leverage")

        self._wal_append({
            "type": "intent", "cl_ord_id": cl_ord_id, "inst_id": inst_id, "side": side, "sz": sz,
            "mode": mode, "reduce_only": reduce_only, "ts": now_ts,
        })
        try:
            res = self.request("POST", "/api/v5/trade/order", body=body)
        except Exception as e:  # noqa: BLE001 - timeout / transport error: order may exist
            return self._result("uncertain", cl_ord_id, inst_id, side, sz, msg=repr(e))
        code = _code(res)
        row = _first_row(res)
        raw_s_code = row.get("sCode")
        if code == "1" and raw_s_code is None:
            # Batch-style failure without a per-order code: the order may still exist.
            return self._result("uncertain", cl_ord_id, inst_id, side, sz, code=code,
                                msg=str(res.get("msg") or ""))
        s_code = code if raw_s_code is None else str(raw_s_code)
        if code != "0" or s_code not in ("", "0"):
            if code in _RATE_LIMIT_CODES or (code == "1" and s_code not in _UNCERTAIN_CODES):
                return self._result("rejected", cl_ord_id, inst_id, side, sz, code=s_code,
                                    msg=str(row.get("sMsg") or res.get("msg") or ""))
            if (code.startswith("51") and code not in _UNCERTAIN_CODES) or code in _AUTH_REJECT_CODES:
                return self._result("rejected", cl_ord_id, inst_id, side, sz, code=code,
                                    msg=str(res.get("msg") or ""))
            if s_code in _AUTH_REJECT_CODES:
                return self._result("rejected", cl_ord_id, inst_id, side, sz, code=s_code,
                                    msg=str(row.get("sMsg") or res.get("msg") or ""))
            return self._result("uncertain", cl_ord_id, inst_id, side, sz, code=code,
                                msg=str(res.get("msg") or ""))
        ord_id = str(row.get("ordId") or "")

        q = self._query(inst_id, cl_ord_id)
        if mode == "IMMEDIATE_MARKET":
            # Bounded re-poll: replica lag (51603) or a market / IOC order still settling.
            for _ in range(_IOC_EXTRA_POLLS):
                if q is not None and str(q.get("state")) not in ("live", "partially_filled"):
                    break
                self.bucket.sleeper(_IOC_POLL_SEC)
                q = self._query(inst_id, cl_ord_id)
        if q is not None and str(q.get("state")) in ("live", "partially_filled"):
            if mode != "IMMEDIATE_MARKET" and ttl_sec > 0:
                self.bucket.sleeper(ttl_sec)
                q = self._query(inst_id, cl_ord_id)
            if q is not None and str(q.get("state")) in ("live", "partially_filled"):
                self._cancel(inst_id, cl_ord_id)
                q = self._query(inst_id, cl_ord_id)
        if q is None:
            return self._result("uncertain", cl_ord_id, inst_id, side, sz, ord_id=ord_id, code="query")
        state = str(q.get("state") or "")
        filled = max(0.0, parse_finite_float(q.get("accFillSz"), 0.0) or 0.0)
        avg_px = max(0.0, parse_finite_float(q.get("avgPx"), 0.0) or 0.0)
        ord_id = str(q.get("ordId") or ord_id)
        if state == "filled":
            return self._result("filled", cl_ord_id, inst_id, side, sz, filled, avg_px, ord_id)
        if state in ("canceled", "mmp_canceled"):
            status: OrderStatus = "partial" if filled > 0 else "canceled"
            return self._result(status, cl_ord_id, inst_id, side, sz, filled, avg_px, ord_id)
        return self._result("uncertain", cl_ord_id, inst_id, side, sz, filled, avg_px, ord_id, code=state)

    # ------------------------------------------------------------ smart maker
    def _maker_reject(self, o: MakerOrder, code: str, msg: str) -> OrderResult:
        return OrderResult("rejected", o.inst_id, o.side, o.sz, 0.0, 0.0, o.cl_ord_id, "", code, msg)

    def _post_maker(self, o: MakerOrder, now_ts: float) -> OrderResult | _MakerLeg:
        """Post one ``post_only`` leg: a terminal ``OrderResult`` (reject / unknown) or a live leg."""
        if not isinstance(o.cl_ord_id, str) or not _CL_ID_RE.fullmatch(o.cl_ord_id):
            raise ValueError(f"invalid clOrdId {o.cl_ord_id!r}")
        if not _pos_finite(o.sz):
            raise ValueError(f"invalid size {o.sz!r}")
        if not o.reduce_only and (not math.isfinite(o.spread_bps) or o.spread_bps > o.max_spread_bps):
            return self._maker_reject(o, "spread", f"spread {o.spread_bps} > {o.max_spread_bps} bps")
        px = maker_price(o.side, o.limit_px, o.best_bid, o.best_ask, o.tick_sz, o.offset_bps)
        if px is None or not _pos_finite(px):
            if o.reduce_only:
                # Never strand a risk-reducing exit as terminal: "canceled" lets a taker sweep close it.
                return OrderResult("canceled", o.inst_id, o.side, o.sz, 0.0, 0.0, o.cl_ord_id, "", "px",
                                   "reduce-only maker leg has no price")
            return self._maker_reject(o, "px", "post-only order needs a price")
        if not o.reduce_only and not self.ensure_leverage(o.inst_id):
            return self._maker_reject(o, "leverage", "could not confirm leverage")
        body: dict[str, Any] = {
            "instId": o.inst_id, "tdMode": "cross", "side": o.side, "posSide": "net", "clOrdId": o.cl_ord_id,
            "sz": _fmt(o.sz), "reduceOnly": "true" if o.reduce_only else "false", "ordType": "post_only",
            "px": _fmt(px),
        }
        self._wal_append({
            "type": "intent", "cl_ord_id": o.cl_ord_id, "inst_id": o.inst_id, "side": o.side, "sz": o.sz,
            "mode": "SMART_MAKER", "reduce_only": o.reduce_only, "ts": now_ts,
        })
        try:
            res = self.request("POST", "/api/v5/trade/order", body=body)
        except Exception as e:  # noqa: BLE001 - timeout / transport error: order may exist
            return self._result("uncertain", o.cl_ord_id, o.inst_id, o.side, o.sz, msg=repr(e))
        code = _code(res)
        row = _first_row(res)
        raw_s = row.get("sCode")
        s_code = "" if raw_s is None else str(raw_s)
        msg = str(row.get("sMsg") or (res.get("msg") if isinstance(res, dict) else "") or "")
        if code == "0" and s_code in ("", "0"):
            return _MakerLeg(o, ord_id=str(row.get("ordId") or ""))
        if code == "1" and raw_s is None:
            return self._result("uncertain", o.cl_ord_id, o.inst_id, o.side, o.sz, code=code, msg=msg)
        # Per-order code for "0" / "1" envelopes, else the top-level code.
        eff = (s_code or code) if code in ("0", "1") else code
        if is_explicit_maker_reject(eff):
            # Explicit reject (incl. 429 / 50011 after bounded backoff): the order never rested.
            return self._result("rejected", o.cl_ord_id, o.inst_id, o.side, o.sz, code=eff, msg=msg)
        # Anything else (unknown 500xx, 5xx, unlisted codes): existence unknown -> fail closed.
        return self._result("uncertain", o.cl_ord_id, o.inst_id, o.side, o.sz, code=eff, msg=msg)

    def _lookup(self, inst_id: str, cl: str) -> tuple[str, dict[str, Any]]:
        """``("ok", row)``, ``("absent", {})`` on ``51603`` or ``("unknown", {})``."""
        try:
            res = self.request("GET", "/api/v5/trade/order", params={"instId": inst_id, "clOrdId": cl})
        except Exception:  # noqa: BLE001 - lookup failure means unknown state
            return "unknown", {}
        code = _code(res)
        row = _first_row(res)
        if code == "0" and row:
            return "ok", row
        if code == _ORDER_ABSENT or str(row.get("sCode") or "") == _ORDER_ABSENT:
            return "absent", {}
        return "unknown", {}

    @staticmethod
    def _apply_row(leg: _MakerLeg, row: dict[str, Any]) -> None:
        leg.filled = max(leg.filled, parse_finite_float(row.get("accFillSz"), 0.0) or 0.0)
        avg = parse_finite_float(row.get("avgPx"), 0.0) or 0.0
        if avg > 0.0:
            leg.avg_px = avg
        leg.ord_id = str(row.get("ordId") or leg.ord_id)
        state = str(row.get("state") or "")
        leg.absent = 0
        if state == "filled":
            leg.state = "filled"
        elif state in ("canceled", "mmp_canceled"):
            leg.state = "canceled"
        else:
            leg.state = "live"

    def _aborted(self) -> bool:
        if self.should_abort is None:
            return False
        try:
            return bool(self.should_abort())
        except Exception:  # noqa: BLE001 - a faulty abort probe never aborts
            return False

    def _await_fills(
        self, legs: list[tuple[int, _MakerLeg]], ttl_sec: float, *,
        on_leg_filled: LegFilledCallback | None = None,
        on_leg_canceled: LegCanceledCallback | None = None,
        on_leg_progress: LegProgressCallback | None = None,
        on_leg_rejected: LegFilledCallback | None = None,
        now_ts: float = 0.0,
    ) -> dict[int, OrderResult]:
        """ONE shared wait window: poll every live leg until filled / canceled or ``ttl_sec`` elapses.

        ``legs`` pairs each leg with the caller's index ``k``. A leg reaching terminal ``filled`` is
        finished at once and reported to ``on_leg_filled(k, result)`` (at most once per leg); those
        results are returned so the caller never re-finishes them. A leg the EXCHANGE canceled with
        zero fill is tagged ``exchange_canceled`` and, with ``on_leg_canceled``, may be requoted at
        once: a live replacement takes the leg's slot in ``legs`` (in place) for the rest of the window.
        ``on_leg_progress(k, filled)`` reports partial fills of a still-resting leg;
        ``on_leg_rejected(k, result)`` a replacement OKX refused.

        The window is bounded by BOTH the slept time and the bucket clock (lookup latency counts), and
        ends early when ``should_abort()`` is true (``last_wait_aborted``).
        """
        notified: dict[int, OrderResult] = {}
        clk = self.bucket.clock
        start = clk()
        waited = 0.0
        self.last_wait_aborted = False

        def spent() -> float:
            return max(waited, clk() - start)

        while spent() < ttl_sec - 1e-9 and any(leg.state == "live" for _, leg in legs):
            if self._aborted():
                self.last_wait_aborted = True
                break
            left = ttl_sec - spent()
            step = min(self.maker_poll_sec, left) if self.maker_poll_sec > 0 else left
            self.bucket.sleeper(step)
            waited += step
            for pos in range(len(legs)):
                k, leg = legs[pos]
                if self._aborted():
                    self.last_wait_aborted = True
                    break
                if leg.state != "live":
                    continue
                status, row = self._lookup(leg.order.inst_id, leg.order.cl_ord_id)
                if status != "ok":
                    continue
                self._apply_row(leg, row)
                if leg.state == "live" and leg.filled > leg.reported_fill + 1e-12:
                    leg.reported_fill = leg.filled
                    if on_leg_progress is not None:
                        try:
                            on_leg_progress(k, leg.filled)
                        except Exception:  # noqa: BLE001, S110 - a caller fault must never strand live legs
                            pass
                if leg.state == "canceled" and leg.filled <= 0.0:
                    leg.exchange_canceled = True
                    if on_leg_canceled is not None and k not in notified:
                        res = self._finish(leg, None)
                        try:
                            replacement = on_leg_canceled(k, res)
                        except Exception:  # noqa: BLE001 - a caller fault keeps the plain cancel
                            replacement = None
                        if replacement is None:
                            notified[k] = res
                            continue
                        posted = self._post_maker(replacement, now_ts)
                        if isinstance(posted, OrderResult):
                            notified[k] = posted
                            self._report_rejected(k, posted, on_leg_rejected)
                        else:
                            legs[pos] = (k, posted)
                elif leg.state == "filled" and k not in notified:
                    notified[k] = res = self._finish(leg, None)
                    if on_leg_filled is not None:
                        try:
                            on_leg_filled(k, res)
                        except Exception:  # noqa: BLE001, S110 - a caller fault must never strand live legs
                            pass
        return notified

    @staticmethod
    def _report_rejected(k: int, res: OrderResult, callback: LegFilledCallback | None) -> None:
        if callback is None or res.status != "rejected":
            return
        try:
            callback(k, res)
        except Exception:  # noqa: BLE001, S110 - a caller fault must never strand live legs
            pass

    def _cancel_until_terminal(self, leg: _MakerLeg) -> None:
        """Cancel + lookup (up to 3 rounds) until filled / canceled / 3x absent; else ``uncertain``."""
        o = leg.order
        for attempt in range(_MAX_CANCEL_ROUNDS):
            if leg.terminal:
                return
            if attempt:
                self.bucket.sleeper(self.cancel_retry_sec)
            self._cancel(o.inst_id, o.cl_ord_id)
            status, row = self._lookup(o.inst_id, o.cl_ord_id)
            if status == "ok":
                self._apply_row(leg, row)
            elif status == "absent":
                leg.absent += 1
                if leg.absent >= _ABSENT_CONFIRMATIONS:
                    leg.state = "absent"
            else:
                leg.code = "lookup"
        if not leg.terminal:
            leg.state = "uncertain"
            leg.code = leg.code or "cancel"

    def _sweep(self, leg: _MakerLeg, now_ts: float, sweep: bool) -> OrderResult | None:
        """Market-sweep the exact unfilled remainder of a CONFIRMED terminal leg (anti-overfill)."""
        o = leg.order
        if not sweep or leg.state not in ("canceled", "absent"):
            return None
        remainder = round(o.sz - leg.filled, 12)
        if remainder <= 1e-9 * max(1.0, o.sz):
            return None
        try:
            return self.execute_order(sweep_cl_ord_id(o.cl_ord_id), o.inst_id, o.side, remainder,
                                      "IMMEDIATE_MARKET", reduce_only=o.reduce_only, now_ts=now_ts)
        except Exception as e:  # noqa: BLE001 - sweep fate unknown: fail closed
            return OrderResult("uncertain", o.inst_id, o.side, remainder, 0.0, 0.0, sweep_cl_ord_id(o.cl_ord_id),
                               raw_msg=repr(e))

    def _finish(self, leg: _MakerLeg, sweep: OrderResult | None) -> OrderResult:
        o = leg.order
        filled, notional = leg.filled, leg.filled * leg.avg_px
        # An uncertain sweep's fill is NOT folded into the parent: it is reconciled under its own clOrdId.
        if sweep is not None and sweep.status != "uncertain":
            filled += max(0.0, sweep.filled_sz)
            notional += max(0.0, sweep.filled_sz) * max(0.0, sweep.avg_px)
        avg = notional / filled if filled > 0.0 else 0.0
        args = (o.cl_ord_id, o.inst_id, o.side, o.sz, filled, avg, leg.ord_id)
        if leg.state == "uncertain":
            return self._result("uncertain", *args, code=leg.code)
        if sweep is not None and sweep.status == "uncertain":
            # Keep the child clOrdId traceable: WAL link record + ``sweep:<child>`` code, so the
            # caller can track the sweep as its own pending order (never silently cleared).
            self._wal_append({"type": "sweep_link", "cl_ord_id": sweep.cl_ord_id, "parent": o.cl_ord_id,
                              "inst_id": o.inst_id, "side": o.side, "sz": sweep.requested_sz,
                              "filled_sz": max(0.0, sweep.filled_sz)})
            return self._result("uncertain", *args, code=f"{SWEEP_CODE_PREFIX}{sweep.cl_ord_id}",
                                msg=f"{sweep.raw_code} {sweep.raw_msg}".strip())
        if leg.state == "filled" or filled >= o.sz - 1e-9 * max(1.0, o.sz):
            return self._result("filled", *args)
        if sweep is None and leg.exchange_canceled and leg.state == "canceled" and filled <= 0.0:
            return self._result("canceled", *args, code=POST_ONLY_CANCELED, msg="post_only auto-canceled")
        return self._result("partial" if filled > 0.0 else "canceled", *args)

    def execute_batch_smart_maker(
        self, orders: Sequence[MakerOrder], now_ts: float = 0.0, sweep: bool | None = None, *,
        on_leg_filled: LegFilledCallback | None = None,
        on_leg_canceled: LegCanceledCallback | None = None,
        on_leg_progress: LegProgressCallback | None = None,
        on_leg_rejected: LegFilledCallback | None = None,
    ) -> list[OrderResult]:
        """Post every ``post_only`` leg first, wait ONE shared TTL window, then cancel / confirm each leg
        and (with ``sweep``, default ``enable_taker_sweep``) market-sweep only CONFIRMED unfilled remainders.

        ``sweep=False`` is phase 1 of a two-phase caller that sends each remainder as its own
        first-class order. A 15-20 leg rebalance costs one TTL, not one TTL per leg. Results follow ``orders``.
        ``on_leg_filled(k, result)`` fires inside the window as soon as ``orders[k]`` is fully filled.
        ``on_leg_canceled`` / ``on_leg_progress``: see ``_await_fills``. ``on_leg_rejected(k, result)`` fires
        for every leg refused at the post, once all legs are posted and BEFORE the wait. When
        ``should_abort()`` fires mid-window, every resting leg is canceled and no sweep runs.
        """
        do_sweep = self.enable_taker_sweep if sweep is None else bool(sweep)
        results: list[OrderResult | None] = [None] * len(orders)
        legs: list[tuple[int, _MakerLeg]] = []
        for k, o in enumerate(orders):
            posted = self._post_maker(o, now_ts)
            if isinstance(posted, OrderResult):
                results[k] = posted
            else:
                legs.append((k, posted))
        for k, early in enumerate(list(results)):
            if early is not None:
                self._report_rejected(k, early, on_leg_rejected)
        if legs:
            ttl = max(leg.order.ttl_sec if leg.order.ttl_sec > 0 else self.default_maker_ttl_sec
                      for _, leg in legs)
            done = self._await_fills(legs, ttl, on_leg_filled=on_leg_filled, on_leg_canceled=on_leg_canceled,
                                     on_leg_progress=on_leg_progress, on_leg_rejected=on_leg_rejected,
                                     now_ts=now_ts)
            if self.last_wait_aborted:
                do_sweep = False
            for _, leg in legs:
                if leg.state == "live":
                    self._cancel_until_terminal(leg)
            for k, leg in legs:
                results[k] = done[k] if k in done else self._finish(leg, self._sweep(leg, now_ts, do_sweep))
        return [r for r in results if r is not None]

    # ------------------------------------------------------------------ stops
    def _cancel_algo_batches(self, inst_id: str, algo_ids: list[str]) -> list[tuple[list[str], dict[str, Any]]]:
        """POST cancel-algos as top-level JSON arrays of at most 10 items (OKX V5)."""
        out: list[tuple[list[str], dict[str, Any]]] = []
        for i in range(0, len(algo_ids), _CANCEL_ALGOS_BATCH):
            chunk = algo_ids[i : i + _CANCEL_ALGOS_BATCH]
            items: list[dict[str, Any]] = [{"algoId": a, "instId": inst_id} for a in chunk]
            try:
                res = self.request("POST", "/api/v5/trade/cancel-algos", body=items)
            except Exception as e:  # noqa: BLE001 - reported as a failed batch
                res = {"code": "-1", "msg": repr(e), "data": []}
            out.append((chunk, res if isinstance(res, dict) else {}))
        return out

    def cancel_algos(self, inst_id: str, algo_ids: list[str]) -> dict[str, Any]:
        """Cancel ``algo_ids``; ``code`` is ``"0"`` only if every batch was accepted."""
        code = "0"
        rows: list[Any] = []
        msgs: list[str] = []
        for _chunk, res in self._cancel_algo_batches(inst_id, list(algo_ids)):
            c = _code(res)
            data = res.get("data")
            if isinstance(data, list):
                rows.extend(data)
            if c != "0":
                code = c if code == "0" else code
                msgs.append(str(res.get("msg") or ""))
        return {"code": code, "msg": "; ".join(msgs), "data": rows}

    def get_pending_algos(self, inst_id: str) -> dict[str, Any]:
        params = {"instId": inst_id, "ordType": "conditional"}
        return self.request("GET", "/api/v5/trade/orders-algo-pending", params=params)

    @staticmethod
    def _gone_ids(res: dict[str, Any]) -> set[str]:
        data = res.get("data")
        ok = _code(res) == "0"
        gone: set[str] = set()
        for r in data if isinstance(data, list) else []:
            if not isinstance(r, dict) or not r.get("algoId"):
                continue
            s_code = r.get("sCode")
            if (ok and s_code in _ALGO_GONE_CODES) or (s_code is not None and str(s_code) in _ALGO_CONFIRMED):
                gone.add(str(r["algoId"]))
        return gone

    def _cancel_algo_ids(self, inst_id: str, ids: tuple[str, ...]) -> bool:
        if not ids:
            return True
        gone: set[str] = set()
        for _chunk, res in self._cancel_algo_batches(inst_id, list(ids)):
            gone |= self._gone_ids(res)
        for algo_id in gone:
            self._stop_sides.pop(algo_id, None)
        left = [a for a in ids if a not in gone]
        if left:
            bucket = self._failed_algo_cancels.setdefault(inst_id, [])
            bucket.extend(a for a in left if a not in bucket)
            return False
        return True

    def pop_failed_algo_cancels(self) -> dict[str, list[str]]:
        out, self._failed_algo_cancels = self._failed_algo_cancels, {}
        return out

    def sync_stop_order(self, directive: StopDirective, cl_algo_id: str) -> bool:
        """Place the new stop before cancelling old ones, so a position is never naked."""
        self.last_synced_algo_id = ""
        if not _CL_ID_RE.fullmatch(cl_algo_id):
            raise ValueError(f"invalid algoClOrdId {cl_algo_id!r}")
        if directive.action == "cancel":
            return self._cancel_algo_ids(directive.inst_id, directive.cancel_algo_ids)
        if not (math.isfinite(directive.trigger_px) and directive.trigger_px > 0):
            return False
        known_side = (self._stop_sides.get(directive.cancel_algo_ids[0])
                      if directive.action == "replace" and directive.cancel_algo_ids else None)
        flip = known_side is not None and known_side != directive.side
        # Never amend across a stop side flip: amend-algos only moves the trigger, never the side.
        if directive.action == "replace" and directive.cancel_algo_ids and not flip:
            amended = self._amend_stop(directive)
            if amended:
                self.last_synced_algo_id = amended
                self._stop_sides[amended] = directive.side
                self._cancel_algo_ids(directive.inst_id, directive.cancel_algo_ids[1:])
                return True
        body = {
            "instId": directive.inst_id,
            "tdMode": "cross",
            "side": directive.side,
            "posSide": "net",
            "ordType": "conditional",
            "slTriggerPx": _fmt(directive.trigger_px),
            "slOrdPx": "-1",
            "slTriggerPxType": "mark",
            "closeFraction": "1",
            "reduceOnly": "true",
            "algoClOrdId": cl_algo_id,
        }
        placed, s_code = self._place_stop(body)
        if not placed and s_code == "51088" and directive.cancel_algo_ids:
            # OKX allows one closeFraction="1" stop per position: clear the old one (only once its
            # cancel is confirmed) and retry once, e.g. on a side flip that amend cannot express.
            if not self._cancel_algo_ids(directive.inst_id, directive.cancel_algo_ids):
                return False
            placed, _ = self._place_stop(body)
            if not placed:
                return False
            self.last_synced_algo_id = placed
            return True
        if not placed and s_code == "51088":
            return self._resolve_orphan_stop(directive, body)
        if not placed:
            return False
        self.last_synced_algo_id = placed
        self._cancel_algo_ids(directive.inst_id, directive.cancel_algo_ids)
        return True

    def _resolve_orphan_stop(self, directive: StopDirective, body: dict[str, Any]) -> bool:
        """``51088`` on a plain ``place`` means a stop we do not track already guards the
        position (e.g. state lost on restart). Adopt a same-side one within ``_ADOPT_STOP_BPS`` of the wanted
        trigger (cancelling duplicates); otherwise cancel the discovered stops and, only once every cancel
        is confirmed, retry the placement once."""
        inst_id = directive.inst_id
        try:
            res = self.request("GET", "/api/v5/trade/orders-algo-pending", params={
                "instType": "SWAP", "ordType": "conditional", "instId": inst_id})
        except Exception:  # noqa: BLE001 - unknown exchange state: caller freezes
            return False
        if _code(res) != "0":
            return False
        data = res.get("data")
        found: list[tuple[str, str, float | None]] = []
        for row in data if isinstance(data, list) else []:
            if not isinstance(row, dict) or str(row.get("instId") or "") != inst_id:
                continue
            algo_id = str(row.get("algoId") or "").strip()
            if not algo_id:
                continue
            trig = parse_finite_float(row.get("slTriggerPx"))
            if trig is None or trig <= 0.0:
                trig = parse_finite_float(row.get("triggerPx"))
            found.append((algo_id, str(row.get("side") or ""),
                          trig if trig is not None and trig > 0.0 else None))
        want = directive.trigger_px
        matches = sorted((abs(trig - want) / want * 1e4, algo_id) for algo_id, side, trig in found
                         if side == directive.side and trig is not None
                         and abs(trig - want) / want * 1e4 <= _ADOPT_STOP_BPS)
        if matches:
            adopted = matches[0][1]
            self.last_synced_algo_id = adopted
            self._stop_sides[adopted] = directive.side
            extras = tuple(a for a, _, _ in found if a != adopted)
            self._cancel_algo_ids(inst_id, extras)
            return True
        ids = tuple(a for a, _, _ in found)
        if ids and not self._cancel_algo_ids(inst_id, ids):
            return False
        placed, _ = self._place_stop(body)
        if not placed:
            return False
        self.last_synced_algo_id = placed
        return True

    def close_position(self, inst_id: str, mgn_mode: str = "cross") -> bool:
        """Market-close the whole net position via ``/trade/close-position``.

        ``autoCxl`` is ``"false"``: pending orders are left alone (OKX rejects instead of cancelling them).
        ``True`` only on an explicit ``code == "0"``; any error / exception is ``False``.
        """
        body = {"instId": inst_id, "mgnMode": mgn_mode, "autoCxl": "false"}
        try:
            res = self.request("POST", "/api/v5/trade/close-position", body=body)
        except Exception:  # noqa: BLE001 - outcome unknown: caller re-checks positions
            return False
        return _code(res) == "0"

    def _place_stop(self, body: dict[str, Any]) -> tuple[str, str]:
        """``(algoId, "")`` on a confirmed placement, else ``("", sCode)``; never cancels anything."""
        try:
            res = self.request("POST", "/api/v5/trade/order-algo", body=body)
        except Exception:  # noqa: BLE001 - placement unknown: caller freezes
            return "", ""
        row = _first_row(res)
        s_code = row.get("sCode")
        s_code_str = "" if s_code is None else str(s_code)
        # No row / no algoId: placement unconfirmed, so the old stop must stay.
        if _code(res) != "0" or not row or not str(row.get("algoId") or "").strip():
            return "", s_code_str
        if s_code_str not in ("", "0"):
            return "", s_code_str
        placed = str(row.get("algoId") or "").strip()
        self._stop_sides[placed] = str(body.get("side", ""))
        return placed, ""

    def _amend_stop(self, directive: StopDirective) -> str:
        """Atomically move the existing stop's trigger in place (zero naked window); ``""`` on failure."""
        body = {
            "instId": directive.inst_id,
            "algoId": directive.cancel_algo_ids[0],
            "newSlTriggerPx": _fmt(directive.trigger_px),
            "newSlOrdPx": "-1",
            "newSlTriggerPxType": "mark",
        }
        try:
            res = self.request("POST", "/api/v5/trade/amend-algos", body=body)
        except Exception:  # noqa: BLE001 - amend unknown: fall back to place-then-cancel
            return ""
        row = _first_row(res)
        algo_id = str(row.get("algoId") or "").strip() if row else ""
        s_code = row.get("sCode") if row else None
        if _code(res) != "0" or not algo_id or (s_code is not None and str(s_code) not in ("", "0")):
            return ""
        return algo_id

    # -------------------------------------------------------------------- WAL
    def replay_wal(self, state: dict[str, Any], now_ts: float) -> list[dict[str, Any]]:
        """Fold the WAL into one entry per clOrdId; unresolved ones become pending orders."""
        if not os.path.exists(self.wal_path):
            return []
        entries: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        with open(self.wal_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # torn tail from a crash mid-append
                if isinstance(rec, dict) and rec.get("type") == "checkpoint" and rec.get("max_cl_ord_id"):
                    seen.add(str(rec["max_cl_ord_id"]))
                    continue
                if not isinstance(rec, dict) or not rec.get("cl_ord_id"):
                    continue
                cl = str(rec["cl_ord_id"])
                seen.add(cl)
                if rec.get("type") == "intent":
                    entries[cl] = {**rec, "status": "pending", "filled_sz": 0.0}
                elif rec.get("type") == "result" and cl in entries:
                    entries[cl]["status"] = str(rec.get("status"))
                    entries[cl]["filled_sz"] = parse_finite_float(rec.get("filled_sz"), 0.0) or 0.0
                elif rec.get("type") == "sweep_link" and cl in entries:
                    entries[cl]["sweep_parent"] = str(rec.get("parent") or "")
                elif rec.get("type") == "resolved" and cl in entries:
                    entries[cl]["status"] = "resolved"
                    entries[cl]["filled_sz"] = parse_finite_float(rec.get("filled_sz"), 0.0) or 0.0
        self.wal_seen_cl_ord_ids = seen
        pending = state.get("pending_orders")
        pending = pending if isinstance(pending, dict) else {}
        for cl, ev in entries.items():
            if ev["status"] in (*_TERMINAL, "resolved"):
                continue
            ev_ts = parse_finite_float(ev.get("ts"))
            rec_ts = ev_ts if ev_ts is not None and ev_ts > 0 else now_ts
            key = f"kernel:{ev['inst_id']}:{cl}"
            if key not in pending:
                meta: dict[str, Any] = {"mode": ev.get("mode"), "side": str(ev["side"])}
                sweep_parent = str(ev.get("sweep_parent") or "")
                if sweep_parent:
                    # Copy the parent's attribution NOW: ``KernelRuntime.boot`` pops terminal parents from
                    # ``inflight`` right after this replay, before the child is ever reconciled.
                    meta["sweep_parent"] = sweep_parent
                    inflight = state.get("inflight")
                    parent_rec = inflight.get(sweep_parent) if isinstance(inflight, dict) else None
                    if isinstance(parent_rec, dict) and isinstance(parent_rec.get("contributors"), dict):
                        meta["contributors"] = dict(parent_rec["contributors"])
                record_pending_order(
                    state, "kernel", str(ev["inst_id"]), cl, str(ev["side"]), "net", "wal_replay",
                    float(ev.get("sz") or 0.0), maker_cl_ord_id=sweep_parent,
                    meta=meta, now_ts=rec_ts,
                )
                pending = state["pending_orders"]
        return list(entries.values())

    def record_wal_resolved(self, cl_ord_id: str, filled_sz: float) -> None:
        """Persist a late resolution so a restart never resurrects the order as pending."""
        filled = parse_finite_float(filled_sz, 0.0) or 0.0
        self._wal_append({"type": "resolved", "cl_ord_id": str(cl_ord_id), "status": "resolved",
                          "filled_sz": filled})

    def compact_wal(self, keep_cl_ord_ids: set[str], min_lines: int = 2000) -> None:
        """Atomically rewrite a long WAL keeping only ``keep_cl_ord_ids`` records plus a seq checkpoint.

        Streams the file in two passes (count + max seq, then copy kept lines) so a
        large WAL is never loaded into memory; semantics match the former whole-file version.
        """
        if not os.path.exists(self.wal_path):
            return
        n_lines = 0
        best: tuple[int, str] = (-1, "")
        with open(self.wal_path, encoding="utf-8") as f:
            for raw in f:
                n_lines += 1
                rec = self._wal_rec(raw)
                if rec is None:
                    continue
                cl = self._wal_cl(rec)
                m = _SEQ_RE.search(cl)
                if m and int(m.group(1)) > best[0]:
                    best = (int(m.group(1)), cl)
        if n_lines < min_lines:
            return
        tmp = f"{self.wal_path}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out, open(self.wal_path, encoding="utf-8") as f:
            if best[1]:
                out.write(json.dumps({"type": "checkpoint", "max_cl_ord_id": best[1]}, sort_keys=True) + "\n")
            for raw in f:
                rec = self._wal_rec(raw)
                if rec is None or rec.get("type") == "checkpoint":
                    continue
                if self._wal_cl(rec) in keep_cl_ord_ids:
                    out.write(raw.rstrip("\r\n") + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, self.wal_path)

    @staticmethod
    def _wal_rec(raw: str) -> dict[str, Any] | None:
        try:
            rec = json.loads(raw)
        except ValueError:
            return None
        return rec if isinstance(rec, dict) else None

    @staticmethod
    def _wal_cl(rec: dict[str, Any]) -> str:
        return str(rec.get("max_cl_ord_id") if rec.get("type") == "checkpoint" else rec.get("cl_ord_id") or "")
