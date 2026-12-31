import dataclasses
import fcntl
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import pytest

from core.state import (
    ProcessLock,
    atomic_write_json,
    get_frozen_inst_ids,
    is_inst_frozen,
    reconcile_pending_orders,
    record_failed_algo_cancels,
    record_pending_order,
    reset_max_drawdown_latch,
    retry_pending_algo_cancels,
    update_and_check_account_circuit_breaker,
)
from core.types import BalanceSnapshot, OrderResult, PositionLeg, parse_finite_float

INST = "BTC-USDT-SWAP"


@pytest.mark.parametrize("bad", [None, "", True, False, "nan", "inf", math.nan, -math.inf, "x", [], 10**400])
def test_parse_finite_float_rejects(bad: Any) -> None:
    assert parse_finite_float(bad) is None
    assert parse_finite_float(bad, 7.0) == 7.0


def test_parse_finite_float_accepts() -> None:
    assert parse_finite_float("1.5") == 1.5
    assert parse_finite_float(0, 9.0) == 0.0


def test_dataclasses_frozen() -> None:
    for obj in (
        BalanceSnapshot(1, 1, 1, 0, 1, True),
        PositionLeg(INST, "long", "net", 1, 1, 0),
        OrderResult("live", INST, "buy", 1, 0, 0, "c1"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, dataclasses.fields(obj)[0].name, 0)


def test_process_lock_exclusive(tmp_path: Path) -> None:
    path = str(tmp_path / "sub" / "bot.lock")
    with ProcessLock(path), pytest.raises(BlockingIOError), ProcessLock(path):
        pass
    with ProcessLock(path):
        pass


def test_atomic_write_strict_json(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    atomic_write_json(str(path), {"a": 1})
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            atomic_write_json(str(path), {"a": bad})
    assert json.loads(path.read_text()) == {"a": 1}
    assert not (tmp_path / "s.json.tmp").exists()


def _record(state: dict[str, Any], action: str = "entry", engine: str = "e") -> None:
    record_pending_order(state, engine, INST, "c1", "buy", "net", action, 2.0, now_ts=100.0)


def test_record_pending_order_validation_and_freeze() -> None:
    state: dict[str, Any] = {}
    with pytest.raises(ValueError):
        record_pending_order(state, "e", INST, "", "buy", "net", "entry", 1.0)
    with pytest.raises(ValueError):
        record_pending_order(state, "e", INST, "c", "buy", "net", "entry", math.nan)
    assert state == {}
    record_pending_order(state, "e", INST, "", "buy", "net", "entry", 1.0, ord_id="9",
                         meta={"related_inst_ids": ["X"]})
    assert get_frozen_inst_ids(state) == {INST, "X"}
    assert is_inst_frozen(state, INST, "e")
    assert not is_inst_frozen(state, INST, "other")


class OrderClient:
    def __init__(self, ord_state: str) -> None:
        self.ord_state = ord_state
        self.posts: list[tuple[str, dict[str, str]]] = []

    def request(self, method: str, path: str, params: Any = None, body: Any = None) -> dict[str, Any]:
        if method == "POST":
            self.posts.append((path, body))
            return {"code": "0", "data": []}
        return {"code": "0", "data": [{"state": self.ord_state, "accFillSz": "0", "ordId": "9"}]}


@pytest.mark.parametrize("ord_state", ["live", "partially_filled"])
def test_stale_live_order_canceled_then_resolved(ord_state: str) -> None:
    state: dict[str, Any] = {}
    _record(state)
    client = OrderClient(ord_state)
    assert reconcile_pending_orders(client, state, now_ts=130.0) == []
    assert client.posts == []
    assert reconcile_pending_orders(client, state, now_ts=131.0) == []
    assert client.posts == [("/api/v5/trade/cancel-order", {"instId": INST, "clOrdId": "c1"})]
    assert is_inst_frozen(state, INST)
    client.ord_state = "canceled"
    assert reconcile_pending_orders(client, state, now_ts=132.0)[0]["outcome"] == "canceled"
    assert not is_inst_frozen(state, INST)


def test_preserved_action_never_canceled() -> None:
    state: dict[str, Any] = {}
    _record(state, "resting_limit")
    client = OrderClient("live")
    assert reconcile_pending_orders(client, state, on_resolved=lambda e, s: False, now_ts=999.0,
                                    preserve_live_actions=("resting_limit",)) == []
    assert client.posts == []
    assert is_inst_frozen(state, INST)


def test_confirmed_absent() -> None:
    class Absent:
        def request(self, *a: Any, **k: Any) -> dict[str, Any]:
            return {"code": "51603"}

    state: dict[str, Any] = {}
    _record(state)
    saves: list[int] = []
    out: list[dict[str, Any]] = []
    for _ in range(3):
        out = reconcile_pending_orders(Absent(), state, lambda s: saves.append(1), now_ts=200.0)
    assert out[0]["outcome"] == "confirmed_absent"
    assert len(saves) == 3


class AlgoClient:
    def __init__(self, pending: Any) -> None:
        self.pending = pending

    def cancel_algos(self, inst_id: str, ids: list[str]) -> dict[str, Any]:
        return {"code": "0", "data": []}

    def get_pending_algos(self, inst_id: str) -> Any:
        if isinstance(self.pending, Exception):
            raise self.pending
        return self.pending


@pytest.mark.parametrize(
    "pending,expected",
    [
        ({"code": "0", "data": []}, {}),
        ({"code": "0", "data": [{"algoId": "a"}]}, {INST: ["a"]}),
        ([{"algoId": "b"}], {INST: ["b"]}),
        ({"code": "50000", "data": []}, {INST: ["a", "b"]}),
        (None, {INST: ["a", "b"]}),
        (RuntimeError("down"), {INST: ["a", "b"]}),
    ],
)
def test_empty_algo_cancel_verified(pending: Any, expected: dict[str, list[str]]) -> None:
    state: dict[str, Any] = {}
    record_failed_algo_cancels(state, INST, ["a", "b", "a"])
    assert retry_pending_algo_cancels(AlgoClient(pending), state) == expected


def test_empty_algo_cancel_without_verifier_clears() -> None:
    class Bare:
        def cancel_algos(self, inst_id: str, ids: list[str]) -> dict[str, Any]:
            return {"code": "0", "data": []}

    state: dict[str, Any] = {}
    record_failed_algo_cancels(state, INST, ["a"])
    assert retry_pending_algo_cancels(Bare(), state) == {}


def test_drawdown_hysteresis_and_reset() -> None:
    state: dict[str, Any] = {}
    cfg = {"ACCOUNT_DAILY_LOSS_LIMIT_PCT": 0.0, "ACCOUNT_MAX_DRAWDOWN_LIMIT_PCT": 0.2}

    def check(eq: float) -> bool:
        return update_and_check_account_circuit_breaker(state, eq, cfg, now_ts=0.0)[0]

    assert not check(100)
    assert not check(85)
    assert check(80)
    assert check(81)
    assert check(90)
    assert not check(91)
    assert not check(85)
    assert check(79)
    reset_max_drawdown_latch(state)
    assert not state["entry_halted_by_cb"]
    assert not check(79)


class FillClient:
    def __init__(self, cancel_result: Any) -> None:
        self.ord_state = "partially_filled"
        self.cancel_result = cancel_result
        self.cancels = 0

    def request(self, method: str, path: str, params: Any = None, body: Any = None) -> Any:
        if method == "POST":
            self.cancels += 1
            if isinstance(self.cancel_result, Exception):
                raise self.cancel_result
            return self.cancel_result
        return {"code": "0", "data": [{"state": self.ord_state, "accFillSz": "0.2", "avgPx": "10"}]}


@pytest.mark.parametrize("cancel_result", [RuntimeError("down"), {"code": "50000"}, None])
def test_partial_fill_cancel_retried_then_filled(cancel_result: Any) -> None:
    state: dict[str, Any] = {}
    record_pending_order(state, "e", INST, "c1", "buy", "net", "entry", 2.0, maker_sz=0.1, now_ts=100.0)
    client = FillClient(cancel_result)
    for now in (131.0, 132.0):
        assert reconcile_pending_orders(client, state, now_ts=now) == []
    assert client.cancels == 2
    assert is_inst_frozen(state, INST)
    client.ord_state = "canceled"
    ev = reconcile_pending_orders(client, state, now_ts=133.0)[0]
    assert ev["outcome"] == "filled"
    assert ev["total_filled_sz"] == 0.3
    assert not is_inst_frozen(state, INST)


def test_action_not_preserved_is_canceled() -> None:
    state: dict[str, Any] = {}
    _record(state, "resting_limit")
    client = OrderClient("live")
    reconcile_pending_orders(client, state, now_ts=131.0, preserve_live_actions=("other_action",))
    assert len(client.posts) == 1
    client.ord_state = "canceled"
    assert reconcile_pending_orders(client, state, now_ts=132.0)[0]["outcome"] == "canceled"
    assert not is_inst_frozen(state, INST)


@pytest.mark.parametrize("inst,cl,oid", [("", "c", ""), ("  ", "c", ""), (INST, "", ""), (INST, " ", "\t")])
def test_record_pending_order_rejects_blank_ids(inst: str, cl: str, oid: str) -> None:
    state: dict[str, Any] = {}
    with pytest.raises(ValueError):
        record_pending_order(state, "e", inst, cl, "buy", "net", "entry", 1.0, ord_id=oid)
    assert state == {}


def test_record_pending_order_strips_ids() -> None:
    rec = record_pending_order({}, "e", f" {INST} ", " c1 ", "buy", "net", "entry", 1.0, ord_id=" 9 ")
    assert (rec["inst_id"], rec["cl_ord_id"], rec["ord_id"]) == (INST, "c1", "9")
    assert rec["key"] == f"e:{INST}:c1"


@pytest.mark.parametrize(
    "bad",
    [
        {"inst_id": "", "cl_ord_id": "c"},
        {"inst_id": INST, "cl_ord_id": " ", "ord_id": ""},
        {"inst_id": INST, "created_ts": math.nan},
    ],
)
def test_malformed_legacy_record_quarantined(bad: dict[str, Any], tmp_path: Path) -> None:
    state: dict[str, Any] = {"pending_orders": {"k": bad}}
    path = str(tmp_path / "s.json")
    assert reconcile_pending_orders(object(), state, lambda s: atomic_write_json(path, s)) == []
    assert state["pending_orders"] == {}
    assert "k" in json.loads(Path(path).read_text())["quarantined_orders"]
    assert get_frozen_inst_ids(state) == set()


class AbsentClient:
    def request(self, *a: Any, **k: Any) -> dict[str, Any]:
        return {"code": "51603"}


def test_confirmed_absent_respects_min_age() -> None:
    state: dict[str, Any] = {}
    _record(state)
    for _ in range(5):
        assert reconcile_pending_orders(AbsentClient(), state, now_ts=104.9) == []
    assert reconcile_pending_orders(AbsentClient(), state, now_ts=105.0)[0]["outcome"] == "confirmed_absent"


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, -math.inf, 0.0, "x"])
def test_bad_timestamps_never_poison_state(bad: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    state: dict[str, Any] = {}
    rec = record_pending_order(state, "e", INST, "c1", "buy", "net", "entry", 1.0, now_ts=bad)
    assert math.isfinite(rec["created_ts"])
    rec.update(created_ts=bad, last_check_ts=bad, absent_checks=bad)
    path = str(tmp_path / "s.json")

    def save(s: dict[str, Any]) -> None:
        atomic_write_json(path, s)

    for _ in range(4):
        assert reconcile_pending_orders(AbsentClient(), state, save, now_ts=bad if bad != 0.0 else None) == []
    assert rec["created_ts"] == 1000.0
    monkeypatch.setattr(time, "time", lambda: 1006.0)
    assert reconcile_pending_orders(AbsentClient(), state, save)[0]["outcome"] == "confirmed_absent"


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, -math.inf, "x"])
def test_circuit_breaker_bad_config_uses_defaults(bad: Any) -> None:
    cfg = {"ACCOUNT_DAILY_LOSS_LIMIT_PCT": bad, "ACCOUNT_MAX_DRAWDOWN_LIMIT_PCT": bad}
    state: dict[str, Any] = {}
    update_and_check_account_circuit_breaker(state, 100.0, cfg, now_ts=bad)
    tripped, reason = update_and_check_account_circuit_breaker(state, 80.0, cfg, now_ts=bad)
    assert tripped
    assert "daily_loss" in reason and "max_drawdown" in reason
    assert update_and_check_account_circuit_breaker(state, 88.0, cfg, now_ts=bad)[0]
    assert state["account_circuit_breaker"]["max_dd_tripped"]


def test_circuit_breaker_nan_daily_limit_defaults_to_five_pct() -> None:
    cfg = {"ACCOUNT_DAILY_LOSS_LIMIT_PCT": math.nan}
    state: dict[str, Any] = {}
    update_and_check_account_circuit_breaker(state, 100.0, cfg, now_ts=0.0)
    assert not update_and_check_account_circuit_breaker(state, 95.5, cfg, now_ts=0.0)[0]
    tripped, reason = update_and_check_account_circuit_breaker(state, 94.5, cfg, now_ts=0.0)
    assert tripped and "daily_loss" in reason and "-5.0%" in reason


def test_latches_reset_rollover_and_disable() -> None:
    cfg = {"ACCOUNT_DAILY_LOSS_LIMIT_PCT": 0.05, "ACCOUNT_MAX_DRAWDOWN_LIMIT_PCT": 0.15}
    state: dict[str, Any] = {}
    update_and_check_account_circuit_breaker(state, 100.0, cfg, now_ts=0.0)
    update_and_check_account_circuit_breaker(state, 80.0, cfg, now_ts=0.0)
    reset_max_drawdown_latch(state)
    cb = state["account_circuit_breaker"]
    assert cb["daily_loss_tripped"] and state["entry_halted_by_cb"]
    assert cb["tripped_reason"] == "daily_loss"

    update_and_check_account_circuit_breaker(state, 100.0, cfg, now_ts=0.0)
    update_and_check_account_circuit_breaker(state, 80.0, cfg, now_ts=0.0)
    for bad in (0.0, -1.0, math.nan):
        assert update_and_check_account_circuit_breaker(state, bad, cfg, now_ts=86400.0)[0]
        assert cb["max_dd_tripped"] and cb["daily_loss_tripped"]

    tripped, reason = update_and_check_account_circuit_breaker(state, 80.0, cfg, now_ts=86400.0)
    assert tripped and cb["max_dd_tripped"] and not cb["daily_loss_tripped"]
    assert reason.startswith("max_drawdown")

    cb["daily_loss_tripped"] = True
    off = {"ACCOUNT_DAILY_LOSS_LIMIT_PCT": 0.0, "ACCOUNT_MAX_DRAWDOWN_LIMIT_PCT": 0.0}
    assert update_and_check_account_circuit_breaker(state, 80.0, off, now_ts=86400.0) == (False, "")
    assert not cb["daily_loss_tripped"]


@pytest.mark.parametrize("bad", [None, [], "x"])
def test_wrong_typed_state_slots_repaired(bad: Any) -> None:
    state: dict[str, Any] = {"pending_orders": bad, "pending_algo_cancels": bad, "account_circuit_breaker": bad}
    _record(state)
    record_failed_algo_cancels(state, INST, ["a"])
    update_and_check_account_circuit_breaker(state, 100.0, {}, now_ts=0.0)
    assert is_inst_frozen(state, INST)
    assert state["pending_algo_cancels"] == {INST: ["a"]}
    assert state["account_circuit_breaker"]["peak_eq"] == 100.0
    state["account_circuit_breaker"] = bad
    reset_max_drawdown_latch(state)
    assert state["account_circuit_breaker"]["max_dd_tripped"] is False
    state["pending_algo_cancels"] = {INST: bad}
    record_failed_algo_cancels(state, INST, ["b"])
    assert state["pending_algo_cancels"] == {INST: ["b"]}


@pytest.mark.parametrize(
    "result,expected",
    [
        (RuntimeError("down"), ["a", "b"]),
        ({"code": "0", "data": [{"algoId": "a", "sCode": "0"}, {"algoId": "b", "sCode": "50000"}]}, ["b"]),
        ({"code": "0", "data": [{"sCode": "0"}, {"sCode": "50000"}]}, ["a", "b"]),
    ],
)
def test_algo_cancel_failures_retained(result: Any, expected: list[str]) -> None:
    class Client:
        def cancel_algos(self, inst_id: str, ids: list[str]) -> Any:
            if isinstance(result, Exception):
                raise result
            return result

    state: dict[str, Any] = {}
    record_failed_algo_cancels(state, INST, ["a", "b"])
    assert retry_pending_algo_cancels(Client(), state) == {INST: expected}


def test_process_lock_exception_unlocks_and_rejects_reentry(tmp_path: Path) -> None:
    lock = ProcessLock(str(tmp_path / "bot.lock"))
    with pytest.raises(KeyError), lock:
        raise KeyError("boom")
    with lock:
        with pytest.raises(RuntimeError), lock:
            pass
        with pytest.raises(BlockingIOError), ProcessLock(lock.lock_path):
            pass
    with ProcessLock(lock.lock_path):
        pass


def test_process_lock_closes_fd_on_base_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []

    def interrupt(fd: int, op: int) -> None:
        seen.append(fd)
        raise KeyboardInterrupt

    monkeypatch.setattr(fcntl, "flock", interrupt)
    with pytest.raises(KeyboardInterrupt), ProcessLock(str(tmp_path / "bot.lock")):
        pass
    with pytest.raises(OSError):
        os.fstat(seen[0])


def test_atomic_write_cleans_tmp_on_base_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(*a: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        atomic_write_json(str(tmp_path / "s.json"), {})
    assert list(tmp_path.iterdir()) == []
