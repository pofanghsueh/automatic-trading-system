"""Order reconciliation, algo-cancel retry, atomic persistence and account circuit breaker.

Standard library only.
"""

import copy
import fcntl
import json
import os
import time
from collections.abc import Callable, Collection
from datetime import datetime, timezone
from types import TracebackType
from typing import Any

from core.types import parse_finite_float

State = dict[str, Any]
SaveStateFn = Callable[[State], object]
OnResolvedFn = Callable[[dict[str, Any], State], object]

_ALGO_GONE_CODES: tuple[object, ...] = (None, "", "0", "51400")


def _now_or_wall_clock(now_ts: object) -> float:
    """``now_ts`` if it is a finite number, else ``time.time()``."""
    ts = parse_finite_float(now_ts)
    return ts if ts is not None else time.time()


def _dict_slot(state: State, name: str) -> dict[str, Any]:
    """``state[name]`` as a dict, replacing a missing / ``None`` / wrong-typed value."""
    val = state.get(name)
    if isinstance(val, dict):
        return val
    if val is not None:
        print(f"⚠️ [state repair] {name} had type {type(val).__name__}; reset to empty")
    fresh: dict[str, Any] = {}
    state[name] = fresh
    return fresh


class ProcessLock:
    """Non-blocking exclusive file lock guaranteeing a single running instance.

    Raises ``BlockingIOError`` on entry if the lock is already held. The lock
    file is intentionally never unlinked (unlinking would allow a double lock).
    """

    def __init__(self, lock_path: str) -> None:
        self.lock_path = lock_path
        self._fd: int | None = None

    def __enter__(self) -> "ProcessLock":  # noqa: PYI034 - 3.10 compat
        if self._fd is not None:
            raise RuntimeError(f"ProcessLock already entered: {self.lock_path}")
        parent_dir = os.path.dirname(os.path.abspath(self.lock_path))
        os.makedirs(parent_dir, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def atomic_write_json(
    path: str,
    payload: Any,
    ensure_ascii: bool = True,
    indent: int = 2,
) -> None:
    """Atomically write strict JSON: tmp -> flush -> fsync -> replace -> fsync dir."""
    parent_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent_dir, exist_ok=True)
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=ensure_ascii, indent=indent, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise
    try:
        dir_fd = os.open(parent_dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def record_pending_order(
    state: State,
    engine: str,
    inst_id: str,
    cl_ord_id: str,
    side: str,
    pos_side: str,
    action: str,
    requested_sz: float,
    ord_id: str = "",
    maker_sz: float = 0.0,
    maker_cl_ord_id: str = "",
    meta: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Record an order of unknown status in ``state['pending_orders']``."""
    inst_id = str(inst_id or "").strip()
    cl_ord_id = str(cl_ord_id or "").strip()
    ord_id = str(ord_id or "").strip()
    if not inst_id:
        raise ValueError(f"pending order for engine {engine} needs inst_id")
    if not cl_ord_id and not ord_id:
        raise ValueError(f"pending order for {engine}:{inst_id} needs cl_ord_id or ord_id")
    req = parse_finite_float(requested_sz)
    maker = parse_finite_float(maker_sz)
    if req is None or maker is None:
        raise ValueError(f"non-finite size: requested_sz={requested_sz!r} maker_sz={maker_sz!r}")
    key = f"{engine}:{inst_id}:{cl_ord_id or ord_id}"
    rec: dict[str, Any] = {
        "key": key,
        "engine": str(engine),
        "inst_id": inst_id,
        "cl_ord_id": cl_ord_id,
        "ord_id": ord_id,
        "side": str(side),
        "pos_side": str(pos_side),
        "action": str(action),
        "requested_sz": req,
        "maker_sz": maker,
        "maker_cl_ord_id": str(maker_cl_ord_id or ""),
        "meta": dict(meta) if isinstance(meta, dict) else {},
        "created_ts": _now_or_wall_clock(now_ts),
        "last_check_ts": 0.0,
        "absent_checks": 0,
        "status": "pending",
    }
    _dict_slot(state, "pending_orders")[key] = rec
    return rec


def get_frozen_inst_ids(state: State, engine: str | None = None) -> set[str]:
    """Instruments frozen (no new entries) because of pending orders."""
    pending = state.get("pending_orders")
    if not isinstance(pending, dict):
        return set()
    frozen: set[str] = set()
    for rec in pending.values():
        if not isinstance(rec, dict):
            continue
        if engine is not None and rec.get("engine") != engine:
            continue
        candidates: list[object] = [rec.get("inst_id")]
        meta = rec.get("meta")
        if isinstance(meta, dict):
            related = meta.get("related_inst_ids")
            if isinstance(related, (list, tuple)):
                candidates.extend(related)
        frozen.update(c for c in candidates if isinstance(c, str) and c)
    return frozen


def is_inst_frozen(state: State, inst_id: str, engine: str | None = None) -> bool:
    """Whether ``inst_id`` is currently frozen by a pending order."""
    return bool(inst_id) and inst_id in get_frozen_inst_ids(state, engine=engine)


def record_failed_algo_cancels(state: State, inst_id: str, algo_ids: list[str]) -> None:
    """Append unconfirmed algo cancels (deduplicated) to ``state['pending_algo_cancels']``."""
    if not inst_id or not algo_ids:
        return
    pending_map = _dict_slot(state, "pending_algo_cancels")
    bucket = pending_map.get(inst_id)
    if not isinstance(bucket, list):
        bucket = pending_map[inst_id] = []
    existing = set(bucket)
    for aid in algo_ids:
        aid_s = str(aid) if aid else ""
        if aid_s and aid_s not in existing:
            bucket.append(aid_s)
            existing.add(aid_s)


def _still_pending_algos(client: Any, inst_id: str, ids: list[str]) -> list[str]:
    """Verify an empty cancel response; any unverifiable result keeps every id."""
    getter = getattr(client, "get_pending_algos", None)
    if not callable(getter):
        return []
    try:
        res = getter(inst_id)
    except Exception as e:  # noqa: BLE001 - client errors must not abort the loop
        print(f"⚠️ [algo cancel verify error {inst_id}] {e}")
        return list(ids)
    if isinstance(res, dict):
        if str(res.get("code", "")) != "0":
            return list(ids)
        res = res.get("data")
    if not isinstance(res, list):
        return list(ids)
    if not all(isinstance(item, dict) and item.get("algoId") for item in res):
        return list(ids)
    live = {str(item["algoId"]) for item in res}
    return [aid for aid in ids if aid in live]


def _remaining_algo_ids(client: Any, inst_id: str, ids: list[str]) -> list[str]:
    """Cancel ``ids`` and return those not confirmed gone."""
    try:
        res = client.cancel_algos(inst_id, list(ids))
    except Exception as e:  # noqa: BLE001 - client errors must not abort the loop
        print(f"⚠️ [algo cancel retry error {inst_id}] {e}")
        return ids
    if not isinstance(res, dict) or str(res.get("code", "")) != "0":
        return ids
    data = res.get("data")
    if not isinstance(data, list):
        return ids
    if not data:
        return _still_pending_algos(client, inst_id, ids)
    if any(isinstance(item, dict) and item.get("algoId") for item in data):
        confirmed = {
            str(item.get("algoId"))
            for item in data
            if isinstance(item, dict) and item.get("algoId") and item.get("sCode") in _ALGO_GONE_CODES
        }
        return [aid for aid in ids if aid not in confirmed]
    all_ok = all(isinstance(item, dict) and item.get("sCode") in _ALGO_GONE_CODES for item in data)
    return [] if all_ok else ids


def retry_pending_algo_cancels(
    client: Any,
    state: State,
    save_state_fn: SaveStateFn | None = None,
) -> dict[str, list[str]]:
    """Retry pending algo cancels, dropping confirmed ones (incl. 51400 not-found)."""
    pending_map = state.get("pending_algo_cancels")
    if not isinstance(pending_map, dict) or not pending_map:
        return {}
    changed = False
    for inst_id in list(pending_map.keys()):
        raw_ids = pending_map.get(inst_id)
        ids = [str(x) for x in raw_ids if x] if isinstance(raw_ids, list) else []
        if not ids:
            pending_map.pop(inst_id, None)
            changed = True
            continue
        remaining = _remaining_algo_ids(client, inst_id, ids)
        if len(remaining) == len(ids):
            continue
        changed = True
        if remaining:
            pending_map[inst_id] = remaining
        else:
            pending_map.pop(inst_id, None)
    if changed and save_state_fn is not None:
        save_state_fn(state)
    return {k: list(v) for k, v in pending_map.items() if isinstance(v, list) and v}


def _cancel_stale_order(client: Any, key: str, params: dict[str, str]) -> None:
    """Request cancellation; the terminal state is confirmed by a later query."""
    try:
        res = client.request("POST", "/api/v5/trade/cancel-order", body=dict(params))
    except Exception as e:  # noqa: BLE001 - client errors must not abort the loop
        print(f"⚠️ [stale order cancel error {key}] {e}")
        return
    if not isinstance(res, dict) or str(res.get("code", "")) != "0":
        print(f"⚠️ [stale order cancel not accepted {key}] {res}")


def _quarantine_order(state: State, key: str, rec: dict[str, Any], now: float) -> None:
    """Keep an unqueryable record for audit; ``repr`` keeps the state strict-JSON safe."""
    print(f"⚠️ [pending reconcile quarantine {key}] empty inst_id or order ids: {rec!r}")
    _dict_slot(state, "quarantined_orders")[key] = {"raw": repr(rec), "quarantined_ts": now}


def reconcile_pending_orders(
    client: Any,
    state: State,
    save_state_fn: SaveStateFn | None = None,
    on_resolved: OnResolvedFn | None = None,
    min_absent_checks: int = 3,
    min_absent_age_sec: float = 5.0,
    now_ts: float | None = None,
    stale_live_sec: float = 30.0,
    preserve_live_actions: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Reconcile pending orders; resolve terminal / confirmed-absent ones.

    Records lacking ``inst_id`` or both order ids can never be queried; they are
    moved to ``state['quarantined_orders']``.
    Orders still resting after ``stale_live_sec`` are canceled, and stay pending until a later
    query reports a terminal state. Orders whose ``action`` is in ``preserve_live_actions`` are
    meant to rest: they are never canceled here and resolve with the raw exchange state.
    ``on_resolved`` returning ``False`` keeps the record for retry.
    """
    pending = state.get("pending_orders")
    if not isinstance(pending, dict) or not pending:
        return []

    now = _now_or_wall_clock(now_ts)
    resolved: list[dict[str, Any]] = []
    unsaved_change = False

    for key in list(pending.keys()):
        rec = pending.get(key)
        if not isinstance(rec, dict):
            pending.pop(key, None)
            unsaved_change = True
            continue
        inst_id = str(rec.get("inst_id") or "").strip()
        cl_ord_id = str(rec.get("cl_ord_id") or "").strip()
        ord_id = str(rec.get("ord_id") or "").strip()
        if not inst_id or (not cl_ord_id and not ord_id):
            _quarantine_order(state, key, rec, now)
            pending.pop(key, None)
            unsaved_change = True
            continue

        created_ts = parse_finite_float(rec.get("created_ts"))
        if created_ts is None or created_ts <= 0.0:
            created_ts = rec["created_ts"] = now
            unsaved_change = True
        if "last_check_ts" in rec and parse_finite_float(rec["last_check_ts"]) is None:
            rec["last_check_ts"] = 0.0
            unsaved_change = True

        params: dict[str, str] = {"instId": inst_id}
        if cl_ord_id:
            params["clOrdId"] = cl_ord_id
        else:
            params["ordId"] = ord_id

        try:
            q_res = client.request("GET", "/api/v5/trade/order", params=dict(params))
        except Exception as e:  # noqa: BLE001 - client errors must not abort the loop
            print(f"⚠️ [pending reconcile query error {key}] {e}")
            continue
        if not isinstance(q_res, dict):
            continue

        q_code = str(q_res.get("code", "-1"))
        action = str(rec.get("action") or "")
        acc_fill = 0.0
        avg_px = 0.0

        if q_code == "51603":
            absent_checks = int(parse_finite_float(rec.get("absent_checks"), 0.0) or 0.0) + 1
            rec["absent_checks"] = absent_checks
            rec["last_check_ts"] = now
            unsaved_change = True
            if absent_checks < min_absent_checks or (now - created_ts) < min_absent_age_sec:
                continue
            outcome = "confirmed_absent"
            ord_state = "absent"
        elif q_code == "0":
            q_data = q_res.get("data")
            if not (isinstance(q_data, list) and q_data and isinstance(q_data[0], dict)):
                continue
            row = q_data[0]
            ord_state = str(row.get("state") or "").lower()
            acc_fill = max(0.0, parse_finite_float(row.get("accFillSz"), 0.0) or 0.0)
            avg_px = max(0.0, parse_finite_float(row.get("avgPx"), 0.0) or 0.0)
            rec["last_check_ts"] = now
            if row.get("ordId"):
                rec["ord_id"] = str(row["ordId"])
            unsaved_change = True

            resting = ord_state in ("live", "partially_filled")
            if action in preserve_live_actions and (resting or ord_state in ("filled", "canceled")):
                outcome = ord_state
            elif ord_state in ("filled", "canceled"):
                outcome = "filled" if acc_fill > 0 else "canceled"
            else:
                if resting and now - created_ts > stale_live_sec:
                    _cancel_stale_order(client, key, params)
                continue
        else:
            continue

        maker_sz = parse_finite_float(rec.get("maker_sz"), 0.0) or 0.0
        ev: dict[str, Any] = {
            **rec,
            "status": "resolved",
            "outcome": outcome,
            "acc_fill_sz": acc_fill,
            "avg_px": avg_px,
            "ord_state": ord_state,
            "total_filled_sz": round(maker_sz + acc_fill, 8),
        }
        if on_resolved is not None and on_resolved(ev, state) is False:
            continue
        pending.pop(key, None)
        if save_state_fn is not None:
            save_state_fn(state)
        unsaved_change = False
        resolved.append(ev)

    if unsaved_change and save_state_fn is not None:
        save_state_fn(state)
    return resolved


def reset_max_drawdown_latch(state: State, save_state_fn: SaveStateFn | None = None) -> None:
    """Explicit operator reset: clear the drawdown latch and re-base the equity peak.

    A tripped daily-loss breaker is left in force.
    """
    cb = _dict_slot(state, "account_circuit_breaker")
    cb["max_dd_tripped"] = False
    cb.pop("peak_eq", None)
    cb["rolling_24h"] = []
    daily = bool(cb.get("daily_loss_tripped"))
    cb["tripped_reason"] = "daily_loss" if daily else ""
    state["entry_halted_by_cb"] = daily
    if save_state_fn is not None:
        save_state_fn(state)


def update_and_check_account_circuit_breaker(
    state: State,
    current_eq: float,
    config: dict[str, Any],
    now_ts: float | None = None,
    save_state_fn: SaveStateFn | None = None,
) -> tuple[bool, str]:
    """Daily-loss and peak-drawdown breaker; returns ``(tripped, reason)``.

    The drawdown trip is latched until drawdown recovers above half the limit,
    or (``CB_MAX_DD_OPERATOR_LATCH``) until ``reset_max_drawdown_latch``.
    ``ACCOUNT_ROLLING_24H_LOSS_LIMIT_PCT`` adds a rolling 24h peak-to-now loss
    check (5m buckets) that a UTC-midnight split cannot evade, and
    ``CB_DAILY_COOLDOWN_SEC`` keeps a daily trip in force across midnight.
    """
    prev_cb = copy.deepcopy(state.get("account_circuit_breaker"))
    prev_halted = state.get("entry_halted_by_cb")

    def _persist_if_changed() -> None:
        if save_state_fn is None:
            return
        if state.get("account_circuit_breaker") != prev_cb or state.get("entry_halted_by_cb") != prev_halted:
            save_state_fn(state)

    cb = _dict_slot(state, "account_circuit_breaker")
    if not config.get("CIRCUIT_BREAKER_ENABLED", True):
        state["entry_halted_by_cb"] = False
        _persist_if_changed()
        return False, ""

    eq_val = parse_finite_float(current_eq)
    if eq_val is None or eq_val <= 0.0:
        tripped_prev = bool(cb.get("daily_loss_tripped") or cb.get("max_dd_tripped"))
        reason_prev = str(cb.get("tripped_reason") or "")
        state["entry_halted_by_cb"] = tripped_prev
        _persist_if_changed()
        return tripped_prev, reason_prev

    ts = _now_or_wall_clock(now_ts)
    day_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")  # noqa: UP017 - 3.10 compat
    cb.setdefault("last_alert_date", "")

    cooldown = parse_finite_float(config.get("CB_DAILY_COOLDOWN_SEC"), 0.0) or 0.0
    rolling_limit = parse_finite_float(config.get("ACCOUNT_ROLLING_24H_LOSS_LIMIT_PCT"))
    operator_latch = bool(config.get("CB_MAX_DD_OPERATOR_LATCH", False))

    if cb.get("day_date") != day_str:
        cb["day_date"] = day_str
        cb["day_start_eq"] = eq_val
        tripped_ts = parse_finite_float(cb.get("daily_tripped_ts"), 0.0) or 0.0
        keep = bool(cb.get("daily_loss_tripped")) and cooldown > 0.0 and ts - tripped_ts < cooldown
        cb["daily_loss_tripped"] = keep
        if keep:
            cb["daily_cooldown_hold"] = True
        else:
            cb.pop("daily_cooldown_hold", None)
        if not cb.get("max_dd_tripped") and not keep:
            cb["tripped_reason"] = ""
    elif cb.get("daily_cooldown_hold"):
        tripped_ts = parse_finite_float(cb.get("daily_tripped_ts"), 0.0) or 0.0
        if ts - tripped_ts >= cooldown:
            # Carried across midnight only for the cooldown: re-evaluated on today's numbers from now on.
            cb["daily_loss_tripped"] = False
            cb.pop("daily_cooldown_hold", None)

    day_start_eq = parse_finite_float(cb.get("day_start_eq"), 0.0) or 0.0
    if day_start_eq <= 0.0:
        day_start_eq = eq_val
        cb["day_start_eq"] = day_start_eq

    peak_eq = max(parse_finite_float(cb.get("peak_eq"), 0.0) or 0.0, eq_val)
    cb["peak_eq"] = peak_eq

    daily_limit = parse_finite_float(config.get("ACCOUNT_DAILY_LOSS_LIMIT_PCT"))
    if daily_limit is None:
        daily_limit = 0.05
    max_dd_limit = parse_finite_float(config.get("ACCOUNT_MAX_DRAWDOWN_LIMIT_PCT"))
    if max_dd_limit is None:
        max_dd_limit = 0.15

    daily_ret = (eq_val - day_start_eq) / day_start_eq
    dd = (eq_val - peak_eq) / peak_eq

    if daily_limit <= 0:
        cb["daily_loss_tripped"] = False
    elif daily_ret <= -daily_limit:
        if not cb.get("daily_loss_tripped"):
            cb["daily_tripped_ts"] = ts
        cb["daily_loss_tripped"] = True

    if max_dd_limit <= 0:
        cb["max_dd_tripped"] = False
    elif dd <= -max_dd_limit:
        cb["max_dd_tripped"] = True
    elif dd > -0.5 * max_dd_limit and not operator_latch:
        cb["max_dd_tripped"] = False

    rolling_reason = ""
    if rolling_limit is not None and rolling_limit > 0.0:
        raw_buckets = cb.get("rolling_24h")
        buckets: list[list[float]] = []
        if isinstance(raw_buckets, list):
            for item in raw_buckets:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    b_ts = parse_finite_float(item[0])
                    b_eq = parse_finite_float(item[1])
                    if b_ts is not None and b_eq is not None and b_eq > 0.0 and b_ts >= ts - 86_400.0:
                        buckets.append([b_ts, b_eq])
        rolling_peak = max([eq_val, *(v for _, v in buckets)])
        rolling_ret = (eq_val - rolling_peak) / rolling_peak
        if rolling_ret <= -rolling_limit:
            if not cb.get("daily_loss_tripped"):
                cb["daily_tripped_ts"] = ts
            cb["daily_loss_tripped"] = True
            rolling_reason = f"rolling_24h_loss({rolling_ret * 100:.2f}% <= -{rolling_limit * 100:.1f}%)"
        bucket_ts = float(int(ts // 300.0) * 300)
        if buckets and buckets[-1][0] == bucket_ts:
            buckets[-1][1] = max(buckets[-1][1], eq_val)
        else:
            buckets.append([bucket_ts, eq_val])
        cb["rolling_24h"] = buckets[-289:]

    reasons: list[str] = []
    if cb.get("daily_loss_tripped"):
        reasons.append(f"daily_loss({daily_ret * 100:.2f}% <= -{daily_limit * 100:.1f}%)")
    if rolling_reason:
        reasons.append(rolling_reason)
    if cb.get("max_dd_tripped"):
        if dd <= -max_dd_limit:
            reasons.append(f"max_drawdown({dd * 100:.2f}% <= -{max_dd_limit * 100:.1f}%)")
        elif operator_latch:
            reasons.append(f"max_drawdown(latched {dd * 100:.2f}%, operator reset required)")
        else:
            reasons.append(f"max_drawdown(latched {dd * 100:.2f}%, release > -{max_dd_limit * 50:.1f}%)")

    tripped = bool(reasons)
    reason = "; ".join(reasons)
    cb["tripped_reason"] = reason
    state["entry_halted_by_cb"] = tripped
    _persist_if_changed()
    return tripped, reason
