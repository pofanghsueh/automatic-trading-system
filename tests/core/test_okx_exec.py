import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from core.kernel import StopDirective
from subsystems.execution import OkxExecutor, TokenBucket

INST = "BTC-USDT-SWAP"
Body = dict[str, Any] | list[dict[str, Any]] | None
Handler = Callable[[str, str, dict[str, Any] | None, Body], dict[str, Any]]


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.t += sec


class Transport:
    def __init__(self, handler: Handler, flag: str = "1") -> None:
        self.handler = handler
        self.flag = flag
        self.calls: list[tuple[str, str, dict[str, Any] | None, Body]] = []

    def request(self, method: str, path: str, params: dict[str, Any] | None = None,
                body: Body = None) -> dict[str, Any]:
        self.calls.append((method, path, params, body))
        return self.handler(method, path, params, body)


def ok(data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"code": "0", "data": data if data is not None else [{"sCode": "0"}]}


def make(tmp_path: Path, handler: Handler) -> tuple[OkxExecutor, Transport, FakeClock]:
    clock = FakeClock()
    tr = Transport(handler)
    ex = OkxExecutor(tr, str(tmp_path / "wal.jsonl"), TokenBucket(100.0, 10.0, clock=clock, sleeper=clock.sleep))
    return ex, tr, clock


def filled_handler(state: str = "filled", fill: str = "2") -> Handler:
    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        if path == "/api/v5/trade/order" and method == "GET":
            return ok([{"state": state, "accFillSz": fill, "avgPx": "100", "ordId": "9"}])
        return ok()
    return h


def test_token_bucket_blocks_with_fake_clock() -> None:
    clock = FakeClock()
    b = TokenBucket(2.0, 2.0, clock=clock, sleeper=clock.sleep)
    b.acquire()
    b.acquire()
    b.acquire()
    assert clock.sleeps and sum(clock.sleeps) == pytest.approx(0.5)


def test_cl_ord_id_validation(tmp_path: Path) -> None:
    ex, tr, _ = make(tmp_path, filled_handler())
    for bad in ("", "a-b", "x" * 33, "a b"):
        with pytest.raises(ValueError):
            ex.execute_order(bad, INST, "buy", 1.0, "IMMEDIATE_MARKET")
    assert tr.calls == []


def test_wal_written_before_send_and_clordid_forwarded(tmp_path: Path) -> None:
    wal = tmp_path / "wal.jsonl"
    seen: list[str] = []

    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        if path == "/api/v5/trade/order" and method == "POST":
            assert isinstance(body, dict)
            seen.append(body["clOrdId"])
            lines = [json.loads(x) for x in wal.read_text().splitlines()]
            assert lines[-1]["type"] == "intent" and lines[-1]["cl_ord_id"] == body["clOrdId"]
            assert body["posSide"] == "net" and body["ordType"] == "market"
        return filled_handler()(method, path, params, body)

    ex, _, _ = make(tmp_path, h)
    res = ex.execute_order("abc123", INST, "buy", 2.0, "IMMEDIATE_MARKET", now_ts=5.0)
    assert res.status == "filled" and res.filled_sz == 2.0 and res.cl_ord_id == "abc123"
    assert seen == ["abc123"]
    recs = [json.loads(x) for x in wal.read_text().splitlines()]
    assert [r["type"] for r in recs] == ["intent", "result"]


def test_429_backoff_bounded(tmp_path: Path) -> None:
    n = {"post": 0}

    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        if path == "/api/v5/trade/order" and method == "POST":
            n["post"] += 1
            if n["post"] <= 2:
                return {"code": "50011", "msg": "too many", "data": []}
        return filled_handler()(method, path, params, body)

    ex, _, clock = make(tmp_path, h)
    assert ex.execute_order("a1", INST, "buy", 2.0, "IMMEDIATE_MARKET").status == "filled"
    assert n["post"] == 3
    assert clock.sleeps[:2] == [pytest.approx(0.2), pytest.approx(0.4)]

    ex2, _, clock2 = make(tmp_path / "b", lambda *a: {"code": "429", "data": []})
    res = ex2.request("GET", "/x")
    assert res["code"] == "429" and len(clock2.sleeps) == ex2.max_429_retries


def test_leverage_cache(tmp_path: Path) -> None:
    ex, tr, _ = make(tmp_path, filled_handler())
    assert ex.ensure_leverage(INST)
    assert ex.ensure_leverage(INST)
    lev_calls = [c for c in tr.calls if c[1] == "/api/v5/account/set-leverage"]
    assert len(lev_calls) == 1 and lev_calls[0][3] == {"instId": INST, "lever": "5", "mgnMode": "cross"}
    ex.execute_order("a2", INST, "buy", 1.0, "IMMEDIATE_MARKET")
    assert len([c for c in tr.calls if c[1] == "/api/v5/account/set-leverage"]) == 1


@pytest.mark.parametrize(
    "scenario",
    ["timeout", "524", "51603_query", "live", "query_error"],
)
def test_uncertain_returns(tmp_path: Path, scenario: str) -> None:
    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        if path == "/api/v5/trade/order" and method == "POST":
            if scenario == "timeout":
                raise TimeoutError("read timeout")
            if scenario == "524":
                return {"code": "524", "data": []}
            return ok([{"sCode": "0", "ordId": "1"}])
        if path == "/api/v5/trade/order" and method == "GET":
            if scenario == "51603_query":
                return {"code": "51603", "data": []}
            if scenario == "query_error":
                raise ConnectionError("boom")
            return ok([{"state": "live", "accFillSz": "0"}])
        return ok()

    ex, _, _ = make(tmp_path, h)
    res = ex.execute_order("u1", INST, "buy", 1.0, "LIMIT_TTL", limit_px=100.0, ttl_sec=3.0)
    assert res.status == "uncertain"
    state: dict[str, Any] = {}
    entries = ex.replay_wal(state, 10.0)
    assert entries[0]["status"] == "uncertain"
    assert "kernel:BTC-USDT-SWAP:u1" in state["pending_orders"]


def test_modes_and_spread_gate(tmp_path: Path) -> None:
    ex, tr, _ = make(tmp_path, filled_handler())
    res = ex.execute_order("s1", INST, "buy", 1.0, "SMART_MAKER", limit_px=100.0, spread_bps=30.0)
    assert res.status == "rejected" and res.raw_code == "spread"
    assert not os.path.exists(tmp_path / "wal.jsonl")
    ex.execute_order("s2", INST, "buy", 1.0, "SMART_MAKER", limit_px=100.0, spread_bps=5.0)
    ex.execute_order("s3", INST, "sell", 1.0, "LIMIT_TTL", limit_px=100.0, reduce_only=True)
    ex.execute_order("s4", INST, "sell", 1.0, "IMMEDIATE_MARKET", limit_px=99.0)
    types = [c[3]["ordType"] for c in tr.calls
             if c[1] == "/api/v5/trade/order" and c[0] == "POST" and isinstance(c[3], dict)]
    assert types == ["post_only", "limit", "ioc"]


def test_ttl_cancel_yields_partial(tmp_path: Path) -> None:
    st = {"state": "live"}

    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        if path == "/api/v5/trade/cancel-order":
            st["state"] = "canceled"
        if path == "/api/v5/trade/order" and method == "GET":
            return ok([{"state": st["state"], "accFillSz": "0.5", "avgPx": "100"}])
        return ok()

    ex, _, clock = make(tmp_path, h)
    res = ex.execute_order("t1", INST, "buy", 1.0, "LIMIT_TTL", limit_px=100.0, ttl_sec=7.0)
    assert res.status == "partial" and res.filled_sz == 0.5
    assert 7.0 in clock.sleeps


def test_rejection_is_terminal(tmp_path: Path) -> None:
    ex, _, _ = make(tmp_path, lambda m, p, pa, b: {"code": "1", "data": [{"sCode": "51008", "sMsg": "no margin"}]}
                    if p == "/api/v5/trade/order" else ok())
    res = ex.execute_order("r1", INST, "buy", 1.0, "IMMEDIATE_MARKET")
    assert res.status == "rejected" and res.raw_code == "51008"
    assert ex.replay_wal({}, 0.0)[0]["status"] == "rejected"


def test_verify_account_mode(tmp_path: Path) -> None:
    ex, _, _ = make(tmp_path, lambda *a: ok([{"posMode": "net_mode"}]))
    assert ex.verify_account_mode("1") == (True, "ok")
    assert not ex.verify_account_mode("0")[0]
    ex2, _, _ = make(tmp_path, lambda *a: ok([{"posMode": "long_short_mode"}]))
    assert not ex2.verify_account_mode("1")[0]


def test_sync_stop_place_then_cancel(tmp_path: Path) -> None:
    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        if path == "/api/v5/trade/cancel-algos":
            assert body == [{"algoId": "old", "instId": INST}]
            return ok([{"algoId": "old", "sCode": "0"}])
        if path == "/api/v5/trade/order-algo":
            return ok([{"sCode": "0", "algoId": "new1"}])
        if path == "/api/v5/trade/amend-algos":
            return {"code": "51000", "data": []}  # amend refused: fall back to place-then-cancel
        return ok()

    ex, tr, _ = make(tmp_path, h)
    d = StopDirective(INST, "replace", "sell", 95.0, 1.0, ("old",))
    assert ex.sync_stop_order(d, "alg1")
    paths = [c[1] for c in tr.calls]
    assert paths == ["/api/v5/trade/amend-algos", "/api/v5/trade/order-algo", "/api/v5/trade/cancel-algos"]
    body = tr.calls[1][3]
    assert isinstance(body, dict) and body["closeFraction"] == "1" and body["reduceOnly"] == "true"
    assert ex.pop_failed_algo_cancels() == {}

    ex2, _, _ = make(tmp_path, lambda *a: {"code": "51000", "data": []})
    assert not ex2.sync_stop_order(d, "alg2")


def test_fmt_sub_cent_precision() -> None:
    from subsystems.execution.okx_exec import _fmt
    assert _fmt(3.26e-6) == "0.00000326"
    assert _fmt(1e-9) == "0.000000001"
    assert _fmt(0.0) == "0"
    assert _fmt(-1e-15) == "0"
    assert _fmt(95.0) == "95"


def test_fmt_large_price_no_fp_noise() -> None:
    from subsystems.execution.okx_exec import _fmt
    assert _fmt(41327.4) == "41327.4"
    assert _fmt(90000.1) == "90000.1"
    assert _fmt(87400.9) == "87400.9"
    assert _fmt(949812 * 0.1) == "94981.2"
    assert _fmt(20000.3) == "20000.3"
    assert _fmt(25.400000000000002) == "25.4"
    assert _fmt(1e-12) == "0.000000000001"
    assert _fmt(1e8) == "100000000"
    with pytest.raises(ValueError):
        _fmt(float("nan"))
    with pytest.raises(ValueError):
        _fmt(float("inf"))


def test_sync_stop_sub_cent_trigger_px(tmp_path: Path) -> None:
    pepe = "PEPE-USDT-SWAP"
    ex, tr, _ = make(tmp_path, _stop_handler(ok([{"algoId": "old", "sCode": "0"}]), []))
    assert ex.sync_stop_order(StopDirective(pepe, "replace", "sell", 3.26e-6, 1.0, ("old",)), "alg1")
    body = tr.calls[0][3]
    assert isinstance(body, dict) and body["newSlTriggerPx"] == "0.00000326"

    (tmp_path / "b").mkdir()
    ex2, tr2, _ = make(tmp_path / "b", _stop_handler(None, [ok([{"sCode": "0", "algoId": "new1"}])]))
    assert ex2.sync_stop_order(StopDirective(pepe, "replace", "sell", 3.26e-6, 1.0, ("old",)), "alg2")
    place = next(c[3] for c in tr2.calls if c[1] == "/api/v5/trade/order-algo")
    assert isinstance(place, dict) and place["slTriggerPx"] == "0.00000326"


def _stop_handler(amend: dict[str, Any] | None, place: list[dict[str, Any]],
                  cancel_ok: bool = True) -> Handler:
    """Scripted stop endpoints: ``place`` responses are consumed in order."""
    queue = list(place)

    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        if path == "/api/v5/trade/amend-algos":
            return amend if amend is not None else {"code": "51000", "data": []}
        if path == "/api/v5/trade/order-algo":
            return queue.pop(0)
        if path == "/api/v5/trade/cancel-algos":
            assert isinstance(body, list)
            if not cancel_ok:
                return {"code": "50001", "data": []}
            return ok([{"algoId": item["algoId"], "sCode": "0"} for item in body])
        return ok()
    return h


def test_sync_stop_amend_atomic_single_old_id(tmp_path: Path) -> None:
    ex, tr, _ = make(tmp_path, _stop_handler(ok([{"algoId": "old", "sCode": "0"}]), []))
    assert ex.sync_stop_order(StopDirective(INST, "replace", "sell", 95.0, 1.0, ("old",)), "alg1")
    assert [c[1] for c in tr.calls] == ["/api/v5/trade/amend-algos"]
    assert tr.calls[0][3] == {"instId": INST, "algoId": "old", "newSlTriggerPx": "95",
                              "newSlOrdPx": "-1", "newSlTriggerPxType": "mark"}
    assert ex.last_synced_algo_id == "old"
    assert ex.pop_failed_algo_cancels() == {}


def test_sync_stop_amend_cancels_extra_old_ids(tmp_path: Path) -> None:
    ex, tr, _ = make(tmp_path, _stop_handler(ok([{"algoId": "old", "sCode": None}]), []))
    assert ex.sync_stop_order(StopDirective(INST, "replace", "sell", 95.0, 1.0, ("old", "x1", "x2")), "alg1")
    assert [c[1] for c in tr.calls] == ["/api/v5/trade/amend-algos", "/api/v5/trade/cancel-algos"]
    assert tr.calls[1][3] == [{"algoId": "x1", "instId": INST}, {"algoId": "x2", "instId": INST}]
    assert ex.last_synced_algo_id == "old"


@pytest.mark.parametrize("amend", [None, ok([{"algoId": "old", "sCode": "51000"}]), ok([{"sCode": "0"}])])
def test_sync_stop_amend_fail_then_51088_cancels_and_retries(tmp_path: Path, amend: dict[str, Any] | None) -> None:
    rejected = ok([{"sCode": "51088", "sMsg": "You can only place 1 TP/SL order to close an entire position"}])
    rejected["code"] = "1"
    ex, tr, _ = make(tmp_path, _stop_handler(amend, [rejected, ok([{"algoId": "new1", "sCode": "0"}])]))
    assert ex.sync_stop_order(StopDirective(INST, "replace", "buy", 105.0, 1.0, ("old",)), "alg1")
    assert [c[1] for c in tr.calls] == ["/api/v5/trade/amend-algos", "/api/v5/trade/order-algo",
                                        "/api/v5/trade/cancel-algos", "/api/v5/trade/order-algo"]
    assert ex.last_synced_algo_id == "new1"
    assert ex.pop_failed_algo_cancels() == {}


def test_sync_stop_51088_unconfirmed_cancel_never_retries(tmp_path: Path) -> None:
    rejected = {"code": "1", "data": [{"sCode": "51088"}]}
    ex, tr, _ = make(tmp_path, _stop_handler(None, [rejected], cancel_ok=False))
    assert not ex.sync_stop_order(StopDirective(INST, "replace", "buy", 105.0, 1.0, ("old",)), "alg1")
    assert [c[1] for c in tr.calls] == ["/api/v5/trade/amend-algos", "/api/v5/trade/order-algo",
                                        "/api/v5/trade/cancel-algos"]
    assert ex.last_synced_algo_id == ""


@pytest.mark.parametrize("resp", [
    {"code": "1", "data": [{"sCode": "51000"}]},
    {"code": "50001", "data": []},
    ok([{"sCode": "0"}]),
    ok([]),
])
def test_sync_stop_generic_failure_keeps_old(tmp_path: Path, resp: dict[str, Any]) -> None:
    ex, tr, _ = make(tmp_path, _stop_handler(None, [resp]))
    assert not ex.sync_stop_order(StopDirective(INST, "replace", "sell", 95.0, 1.0, ("old",)), "alg1")
    assert "/api/v5/trade/cancel-algos" not in [c[1] for c in tr.calls]
    assert ex.last_synced_algo_id == ""


def test_replay_wal_tolerates_torn_tail(tmp_path: Path) -> None:
    ex, _, _ = make(tmp_path, filled_handler())
    ex._wal_append({"type": "intent", "cl_ord_id": "w1", "inst_id": INST, "side": "buy", "sz": 1.0})
    with open(tmp_path / "wal.jsonl", "a") as f:
        f.write('{"type": "res')
    state: dict[str, Any] = {}
    entries = ex.replay_wal(state, 3.0)
    assert [e["status"] for e in entries] == ["pending"]
    assert list(state["pending_orders"]) == ["kernel:BTC-USDT-SWAP:w1"]
    ex.replay_wal(state, 4.0)
    assert len(state["pending_orders"]) == 1


def test_cancel_algos_top_level_array_chunked(tmp_path: Path) -> None:
    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        assert isinstance(body, list) and 0 < len(body) <= 10
        return ok([{"algoId": item["algoId"], "sCode": "0"} for item in body])

    ex, tr, _ = make(tmp_path, h)
    ids = [f"a{i}" for i in range(23)]
    res = ex.cancel_algos(INST, ids)
    assert res["code"] == "0" and [r["algoId"] for r in res["data"]] == ids
    bodies = [c[3] for c in tr.calls]
    assert [len(b) for b in bodies if isinstance(b, list)] == [10, 10, 3]
    assert all(isinstance(b, list) and b[0]["instId"] == INST for b in bodies)
    assert ex.sync_stop_order(StopDirective(INST, "cancel", "sell", 0.0, 0.0, tuple(ids)), "c1")


def test_cancel_algos_partial_batch_failure(tmp_path: Path) -> None:
    def h(method: str, path: str, params: dict[str, Any] | None, body: Body) -> dict[str, Any]:
        assert isinstance(body, list)
        if body[0]["algoId"] == "a10":
            return {"code": "50001", "data": []}
        return ok([{"algoId": item["algoId"], "sCode": None} for item in body])

    ex, _, _ = make(tmp_path, h)
    ids = tuple(f"a{i}" for i in range(12))
    assert not ex.sync_stop_order(StopDirective(INST, "cancel", "sell", 0.0, 0.0, ids), "c1")
    assert ex.pop_failed_algo_cancels() == {INST: ["a10", "a11"]}
    assert ex.cancel_algos(INST, list(ids))["code"] == "50001"


def test_cancel_algos_none_scode_not_confirmed_on_failure(tmp_path: Path) -> None:
    ex, _, _ = make(tmp_path, lambda *a: {"code": "1", "data": [{"algoId": "x", "sCode": None}]})
    assert not ex.sync_stop_order(StopDirective(INST, "cancel", "sell", 0.0, 0.0, ("x",)), "c1")
    ex2, _, _ = make(tmp_path / "b", lambda *a: ok([{"algoId": "x", "sCode": None}]))
    assert ex2.sync_stop_order(StopDirective(INST, "cancel", "sell", 0.0, 0.0, ("x",)), "c1")


@pytest.mark.parametrize("resp", [ok([]), ok([{"sCode": "0"}]), ok([{"sCode": "0", "algoId": ""}])])
def test_sync_stop_unconfirmed_placement_keeps_old(tmp_path: Path, resp: dict[str, Any]) -> None:
    ex, tr, _ = make(tmp_path, lambda m, p, pa, b: resp if p == "/api/v5/trade/order-algo"
                     else {"code": "51000", "data": []})
    assert not ex.sync_stop_order(StopDirective(INST, "replace", "sell", 95.0, 1.0, ("old",)), "alg1")
    assert [c[1] for c in tr.calls] == ["/api/v5/trade/amend-algos", "/api/v5/trade/order-algo"]


def test_code_1_without_scode_is_uncertain(tmp_path: Path) -> None:
    ex, _, _ = make(tmp_path, lambda m, p, pa, b: {"code": "1", "msg": "batch failed", "data": []}
                    if p == "/api/v5/trade/order" else ok())
    res = ex.execute_order("e1", INST, "buy", 1.0, "IMMEDIATE_MARKET")
    assert res.status == "uncertain"
