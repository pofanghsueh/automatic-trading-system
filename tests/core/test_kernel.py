import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from core.kernel import (
    ExchangeStop,
    KernelRuntime,
    LegGroupManager,
    MarketSnapshot,
    MicroKernel,
    StopDirective,
    StopSynthesizer,
)
from core.netting_book import (
    InstSpec,
    Intent,
    NetOrderPlan,
    NettingBook,
    PluginKind,
    RiskTier,
)
from core.state import ProcessLock
from core.types import BalanceSnapshot, OrderResult, PositionLeg

BTC = "BTC-USDT-SWAP"
ETH = "ETH-USDT-SWAP"
SPECS = {
    BTC: InstSpec(BTC, ct_val=0.01, lot_sz=0.01, min_sz=0.01, tick_sz=0.1),
    ETH: InstSpec(ETH, ct_val=0.1, lot_sz=1.0, min_sz=1.0, tick_sz=0.01),
}
CFG = {"ACCOUNT_DAILY_LOSS_LIMIT_PCT": 0.05, "ACCOUNT_MAX_DRAWDOWN_LIMIT_PCT": 0.15}


def bal(eq: float = 100_000.0, ok: bool = True) -> BalanceSnapshot:
    return BalanceSnapshot(eq, eq, eq, 0.0, eq, ok)


def snap(now: float = 1_000.0, eq: float = 100_000.0, ok: bool = True, pos: Mapping[str, float] | None = None,
         stops: Mapping[str, tuple[ExchangeStop, ...]] | None = None, cashflow: float = 0.0,
         pending: frozenset[str] = frozenset()) -> MarketSnapshot:
    legs = {
        i: PositionLeg(i, "long" if q > 0 else "short", "net", abs(q), 0.0, 0.0)
        for i, q in (pos or {}).items() if q
    }
    return MarketSnapshot(now, bal(eq, ok), legs, SPECS, {BTC: 50_000.0, ETH: 2_000.0}, {BTC: 1.0, ETH: 1.0},
                          stops or {}, pending, cashflow)


class Plugin:
    def __init__(self, pid: str, targets: Mapping[str, float], tier: RiskTier = 1, kind: PluginKind = "portfolio",
                 stop: float | None = None, group: str | None = None, boom: bool = False) -> None:
        self.plugin_id = pid
        self.kind = kind
        self.tier = tier
        self.targets = dict(targets)
        self.stop = stop
        self.group = group
        self.boom = boom
        self.calls = 0

    def on_snapshot(self, snapshot: MarketSnapshot, current_pos: Mapping[str, float]) -> Sequence[Intent]:
        self.calls += 1
        if self.boom:
            raise RuntimeError("plugin crash")
        return [Intent(self.plugin_id, self.kind, self.tier, i, t, stop_px=self.stop, exec_mode="IMMEDIATE_MARKET",
                       leg_group_id=self.group) for i, t in self.targets.items()]


def kernel(*plugins: Plugin) -> MicroKernel:
    return MicroKernel(NettingBook(), list(plugins), {}, CFG)


def fill(k: MicroKernel, plan: NetOrderPlan, status: str = "filled", qty: float | None = None,
         cl: str = "c1") -> list[NetOrderPlan]:
    q = abs(plan.delta_contracts) if qty is None else qty
    return k.on_order_result(plan, OrderResult(status, plan.inst_id, plan.side, abs(plan.delta_contracts),  # type: ignore[arg-type]
                                               q, 1.0, cl), 1_000.0)


# ------------------------------------------------------------------ StopSynthesizer
def test_stop_synth_tightest_and_fallback() -> None:
    s = StopSynthesizer(fallback_stop_pct=0.1)
    out = s.synthesize({BTC: 2.0, ETH: -3.0}, {BTC: [45_000.0, 48_000.0, 51_000.0], ETH: [2_100.0, 2_050.0, 1_900.0]},
                       {BTC: 50_000.0, ETH: 2_000.0}, SPECS, {})
    by = {d.inst_id: d for d in out}
    assert by[BTC].side == "sell" and by[BTC].trigger_px == pytest.approx(48_000.0) and by[BTC].action == "place"
    assert by[ETH].side == "buy" and by[ETH].trigger_px == pytest.approx(2_050.0) and by[ETH].sz == 3.0
    fb = s.synthesize({BTC: 1.0}, {}, {BTC: 50_000.0}, SPECS, {})[0]
    assert fb.trigger_px == pytest.approx(45_000.0)


def test_stop_synth_keep_replace_cancel() -> None:
    s = StopSynthesizer()
    good = ExchangeStop(BTC, "g", "sell", 48_000.0, 1.0)
    wrong = ExchangeStop(BTC, "w", "buy", 52_000.0, 1.0)
    assert s.synthesize({BTC: 1.0}, {BTC: [48_000.0]}, {BTC: 50_000.0}, SPECS, {BTC: (good,)}) == []
    out = s.synthesize({BTC: 1.0}, {}, {BTC: 50_000.0}, SPECS, {BTC: (wrong,)})
    assert out[0].action == "replace" and out[0].cancel_algo_ids == ("w",)
    out = s.synthesize({BTC: 0.0}, {}, {BTC: 50_000.0}, SPECS, {BTC: (good, wrong)})
    assert out == [StopDirective(BTC, "cancel", "sell", 0.0, 0.0, ("g", "w"))]


# ------------------------------------------------------------------------- Saga
def test_leg_group_saga_rollback_and_commit() -> None:
    m = LegGroupManager()
    m.register("g", [BTC, ETH])
    assert m.on_result("g", OrderResult("filled", BTC, "buy", 1.0, 1.0, 1.0, "a")) == []
    rbs = m.on_result("g", OrderResult("rejected", ETH, "sell", 2.0, 0.0, 0.0, "b"))
    assert m.groups["g"].status == "rolling_back"
    assert [(r.inst_id, r.delta_contracts, r.side, r.reduce_only, r.exec_mode) for r in rbs] == [
        (BTC, -1.0, "sell", True, "IMMEDIATE_MARKET")]
    m.register("h", [BTC, ETH])
    m.on_result("h", OrderResult("filled", BTC, "buy", 1.0, 1.0, 1.0, "c"))
    m.on_result("h", OrderResult("filled", ETH, "buy", 1.0, 1.0, 1.0, "d"))
    assert m.groups["h"].status == "committed"
    m.register("u", [BTC, ETH])
    m.on_result("u", OrderResult("filled", BTC, "buy", 1.0, 1.0, 1.0, "e"))
    assert m.on_result("u", OrderResult("uncertain", ETH, "buy", 1.0, 0.0, 0.0, "f")) == []
    assert m.groups["u"].status == "aborted"


def test_kernel_saga_rollback_and_uncertain_group_freeze() -> None:
    k = kernel(Plugin("pair", {BTC: 1.0, ETH: -2.0}, group="g1"))
    d = k.step(snap())
    legs = {p.inst_id: p for p in d.orders}
    assert set(legs) == {BTC, ETH}
    fill(k, legs[BTC], cl="b1")
    rbs = fill(k, legs[ETH], status="rejected", qty=0.0, cl="e1")
    assert len(rbs) == 1 and rbs[0].inst_id == BTC and rbs[0].reduce_only
    assert rbs[0].contributors == {"pair": pytest.approx(-1.0)}
    assert not k.should_execute(legs[ETH])
    fill(k, rbs[0], cl="r1")
    assert k.book.net_position(BTC) == pytest.approx(0.0)
    # Next step neither re-emits the rollback nor re-enters the rolled-back group.
    d2 = k.step(snap(now=1_001.0))
    assert d2.rollbacks == () and d2.orders == ()
    assert k.book.net_position(BTC) == pytest.approx(0.0)

    k2 = kernel(Plugin("pair", {BTC: 1.0, ETH: -2.0}, group="g2"))
    legs = {p.inst_id: p for p in k2.step(snap()).orders}
    fill(k2, legs[BTC], cl="b2")
    fill(k2, legs[ETH], status="uncertain", qty=0.0, cl="e2")
    assert k2.frozen_insts == {BTC, ETH}


def test_leg_group_all_or_nothing_when_leg_blocked() -> None:
    k = kernel(Plugin("pair", {BTC: 1.0, ETH: -2.0}, group="g1"))
    k.freeze(ETH, "manual")
    assert k.step(snap()).orders == ()


# ------------------------------------------------------------------ fault domains
def test_l1_plugin_crash_disables_and_flattens() -> None:
    bad = Plugin("bad", {BTC: 2.0})
    good = Plugin("good", {ETH: 1.0})
    k = kernel(bad, good)
    for p in k.step(snap()).orders:
        fill(k, p, cl=f"x{p.inst_id[:3]}")
    k.book.acquire_lease("bad", BTC, 0.0)
    bad.boom = True
    d = k.step(snap(now=1_001.0, pos={BTC: 2.0, ETH: 1.0}))
    assert d.disabled_plugins == {"bad"} and k.plugin_status("bad") == "DISABLED"
    assert k.book.lease_for(BTC) is None
    flat = [p for p in d.orders if p.inst_id == BTC]
    assert flat and flat[0].delta_contracts == pytest.approx(-2.0)
    assert flat[0].reduce_only and flat[0].exec_mode == "IMMEDIATE_MARKET"
    calls = bad.calls
    k.step(snap(now=1_002.0, pos={BTC: 2.0, ETH: 1.0}))
    assert bad.calls == calls


@pytest.mark.parametrize("bad_val", [math.nan, math.inf])
def test_l1_non_finite_intent(bad_val: float) -> None:
    k = kernel(Plugin("nan", {BTC: bad_val}), Plugin("ok", {ETH: 1.0}))
    d = k.step(snap())
    assert d.disabled_plugins == {"nan"}
    assert [p.inst_id for p in d.orders] == [ETH]


def test_l2_uncertain_drift_and_stop_freeze() -> None:
    k = kernel(Plugin("a", {BTC: 1.0}))
    p = k.step(snap()).orders[0]
    cl = k.register_inflight(p)
    fill(k, p, status="uncertain", qty=0.0, cl=cl)
    assert BTC in k.frozen_insts and k.state["pending_orders"]
    assert k.step(snap(now=1_001.0)).orders == ()
    k.on_order_resolved(cl, 1.0)
    assert BTC not in k.frozen_insts and k.book.net_position(BTC) == pytest.approx(1.0)

    d = k.step(snap(now=1_002.0, pos={BTC: 1.0, ETH: 3.0}))
    assert ETH in d.frozen_insts and any(a.action == "freeze" for a in d.drift_alerts)
    d = k.step(snap(now=1_003.0, pos={BTC: 1.0}))
    assert ETH not in d.frozen_insts  # drift healed once exchange matches ledger

    k.on_stop_failure(BTC)
    assert BTC in k.frozen_insts
    k.on_stop_success(BTC)
    assert BTC not in k.frozen_insts


def test_l3_balance_and_circuit_breaker_with_cashflow_offset() -> None:
    k = kernel(Plugin("a", {BTC: 1.0}))
    d = k.step(snap(ok=False))
    assert d.global_mode == "REDUCE_ONLY" and d.orders == ()
    d = k.step(snap(now=2_000.0))
    assert d.global_mode == "NORMAL" and d.orders
    # A 50% withdrawal is a cashflow, not a loss.
    d = k.step(snap(now=2_001.0, eq=50_000.0, cashflow=-50_000.0))
    assert k.cashflow_offset_usd == pytest.approx(-50_000.0)
    assert d.adjusted_equity_usd == pytest.approx(100_000.0)
    assert d.global_mode == "NORMAL"
    # A genuine 10% loss trips the daily breaker.
    d = k.step(snap(now=2_002.0, eq=40_000.0))
    assert d.global_mode == "REDUCE_ONLY" and "daily_loss" in d.cb_reason
    assert k.record_cashflow(10.0) == pytest.approx(-49_990.0)


def test_step_is_pure(monkeypatch: pytest.MonkeyPatch) -> None:
    k = kernel(Plugin("a", {BTC: 1.0}, stop=49_000.0))

    def boom() -> float:
        raise AssertionError("time.time called inside step")

    monkeypatch.setattr(time, "time", boom)
    d = k.step(snap())
    assert d.orders and d.stops == ()
    k.on_order_result(d.orders[0], OrderResult("filled", BTC, "buy", 1.0, 1.0, 1.0, "z"), 1.0)
    st = k.post_trade_stops()
    assert st[0].trigger_px == pytest.approx(49_000.0) and st[0].side == "sell"


# ---------------------------------------------------------------------- boot
class StubExecutor:
    def __init__(self, mode_ok: bool = True) -> None:
        self.mode_ok = mode_ok
        self.log: list[str] = []
        self.orders: list[tuple[str, float]] = []
        self.stops: list[StopDirective] = []
        self.stop_ok = True
        self.results: dict[str, str] = {}

    def verify_account_mode(self, flag: str) -> tuple[bool, str]:
        self.log.append("verify")
        return (self.mode_ok and flag == "1"), "net_mode"

    def replay_wal(self, state: dict[str, Any], now_ts: float) -> list[dict[str, Any]]:
        self.log.append("replay")
        return [{"cl_ord_id": "mko7", "status": "filled", "filled_sz": 1.0}]

    def request(self, method: str, path: str, params: dict[str, Any] | None = None,
                body: dict[str, Any] | None = None) -> dict[str, Any]:
        self.log.append(f"{method} {path}")
        return {"code": "51603", "data": []}

    def cancel_algos(self, inst_id: str, ids: list[str]) -> dict[str, Any]:
        self.log.append("cancel_algos")
        return {"code": "0", "data": [{"algoId": i, "sCode": "0"} for i in ids]}

    def execute_order(self, cl: str, inst_id: str, side: str, sz: float, mode: str, **kw: Any) -> OrderResult:
        self.orders.append((inst_id, sz))
        status = self.results.get(inst_id, "filled")
        filled = sz if status == "filled" else 0.0
        return OrderResult(status, inst_id, side, sz, filled, 1.0, cl)  # type: ignore[arg-type]

    def sync_stop_order(self, d: StopDirective, cl: str) -> bool:
        self.stops.append(d)
        return self.stop_ok

    def pop_failed_algo_cancels(self) -> dict[str, list[str]]:
        return {}


def test_five_step_boot_recovers_state(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    persisted = {
        "cashflow_offset_usd": 123.0,
        "book": NettingBook().to_dict(),
        "inflight": {
            "mko7": {"inst_id": BTC, "side": "buy", "sz": 1.0, "contributors": {"a": 1.0}, "applied": 0.0},
            "mko8": {"inst_id": BTC, "side": "buy", "sz": 1.0, "contributors": {"a": 1.0}, "applied": 0.0},
        },
        "pending_algo_cancels": {BTC: ["old"]},
    }
    state_path.write_text(json.dumps(persisted))
    ex = StubExecutor()
    k = kernel(Plugin("a", {BTC: 1.0}))
    rt = KernelRuntime(k, ex, str(state_path), str(tmp_path / "run.lock"), "1")
    with pytest.raises(RuntimeError):
        rt.run_once(snap())
    rt.boot()
    assert rt.boot_log == ["lock", "account_mode", "load_state", "recover", "main_loop"]
    assert ex.log[:2] == ["verify", "replay"] and "cancel_algos" in ex.log
    assert k.cashflow_offset_usd == 123.0
    assert k.book.positions_for("a") == {BTC: pytest.approx(1.0)}  # WAL fill booked
    assert k.state["inflight"] == {}  # never-sent order dropped
    assert "pending_algo_cancels" not in k.state or not k.state["pending_algo_cancels"]
    with pytest.raises(BlockingIOError), ProcessLock(str(tmp_path / "run.lock")):
        pass
    d = rt.run_once(snap(pos={BTC: 1.0}))
    assert d.orders == () and d.stops and d.stops[0].action == "place"
    saved = json.loads(state_path.read_text())
    assert saved["book"]["ledger"] == {"a": {BTC: 1.0}}
    rt.close()


def test_boot_fails_closed_on_account_mode(tmp_path: Path) -> None:
    rt = KernelRuntime(kernel(), StubExecutor(mode_ok=False), str(tmp_path / "s.json"), str(tmp_path / "l"), "1")
    with pytest.raises(RuntimeError, match="account mode"):
        rt.boot()
    with ProcessLock(str(tmp_path / "l")):
        pass  # lock released on failure


def test_stale_stop_freeze_cleared_when_no_stop_action_needed(tmp_path: Path) -> None:
    k = kernel()
    rt = KernelRuntime(k, StubExecutor(), str(tmp_path / "s.json"), str(tmp_path / "l"), "1", clock=lambda: 5.0)
    rt.boot()
    k.on_stop_failure(BTC)
    d = rt.run_once(snap())
    assert d.stops == () and BTC not in d.frozen_insts
    rt.close()


def test_step_self_heals_stop_freeze_when_exchange_stop_valid() -> None:
    k = kernel()
    k.book.apply_fill(BTC, 1.0, {"x": 1.0})
    k.on_stop_failure(BTC)
    valid = ExchangeStop(BTC, "s1", "sell", 47_000.0, 1.0, close_fraction=1.0)
    d = k.step(snap(pos={BTC: 1.0}, stops={BTC: (valid,)}))
    assert d.stops == () and BTC not in d.frozen_insts and BTC not in k.freeze_reasons


def test_step_keeps_stop_freeze_when_directive_or_unverified() -> None:
    k = kernel()
    k.book.apply_fill(BTC, 1.0, {"x": 1.0})
    k.on_stop_failure(BTC)
    d = k.step(snap(pos={BTC: 1.0}))  # no exchange stop: a "place" directive is still owed
    assert d.stops and d.stops[0].action == "place" and BTC in d.frozen_insts
    s = snap(pos={BTC: 1.0})
    no_mark = MarketSnapshot(s.now_ts, s.balance, s.positions, SPECS, {ETH: 2_000.0}, s.spread_bps,
                             {}, frozenset())
    d = k.step(no_mark)
    assert BTC in k.stop_synth.unverified and BTC in d.frozen_insts
    k.freeze(BTC, "drift")
    valid = ExchangeStop(BTC, "s1", "sell", 47_000.0, 1.0, close_fraction=1.0)
    k.step(snap(pos={BTC: 1.0}, stops={BTC: (valid,)}))
    assert "stop" not in k.freeze_reasons.get(BTC, [])


def test_stop_requires_full_coverage() -> None:
    from core.kernel import stop_is_protective
    under = ExchangeStop(BTC, "u", "sell", 48_000.0, 0.5)
    assert not stop_is_protective(under, 1.0, 50_000.0)
    assert stop_is_protective(dataclasses_replace(under, close_fraction=1.0), 1.0, 50_000.0)
    s = StopSynthesizer()
    out = s.synthesize({BTC: 1.0}, {BTC: [48_000.0]}, {BTC: 50_000.0}, SPECS, {BTC: (under,)})
    assert out[0].action == "replace" and out[0].cancel_algo_ids == ("u",)


def dataclasses_replace(stop: ExchangeStop, **kw: Any) -> ExchangeStop:
    import dataclasses
    return dataclasses.replace(stop, **kw)


def test_fallback_reanchors_far_existing_stop() -> None:
    s = StopSynthesizer(fallback_stop_pct=0.08)
    far = ExchangeStop(BTC, "far", "sell", 30_000.0, 1.0)
    near = ExchangeStop(BTC, "near", "sell", 47_000.0, 1.0)
    out = s.synthesize({BTC: 1.0}, {}, {BTC: 50_000.0}, SPECS, {BTC: (far,)})
    assert out[0].action == "replace" and out[0].trigger_px == pytest.approx(46_000.0)
    assert s.synthesize({BTC: 1.0}, {}, {BTC: 50_000.0}, SPECS, {BTC: (near,)}) == []


def test_missing_mark_keeps_and_engages_stop_freeze(tmp_path: Path) -> None:
    k = kernel()
    ex = StubExecutor()
    rt = KernelRuntime(k, ex, str(tmp_path / "s.json"), str(tmp_path / "l"), "1", clock=lambda: 5.0)
    rt.boot()
    s = snap(pos={BTC: 1.0})
    no_mark = MarketSnapshot(s.now_ts, s.balance, s.positions, SPECS, {ETH: 2_000.0}, s.spread_bps,
                             {}, frozenset())
    k.book.apply_fill(BTC, 1.0, {"x": 1.0})
    k.on_stop_failure(BTC)
    d = rt.run_once(no_mark)
    assert BTC in d.frozen_insts and ex.stops == []
    k.unfreeze(BTC, "stop")
    nan_mark = dataclasses_replace_snap(no_mark, {BTC: math.nan, ETH: 2_000.0})
    d = rt.run_once(nan_mark)
    assert BTC in d.frozen_insts  # engaged, not merely kept
    d = rt.run_once(snap(pos={BTC: 1.0}))
    assert BTC not in d.frozen_insts and ex.stops and ex.stops[-1].action == "place"
    rt.close()


def dataclasses_replace_snap(s: MarketSnapshot, mark: Mapping[str, float]) -> MarketSnapshot:
    import dataclasses
    return dataclasses.replace(s, mark_px=mark)


def test_runtime_rolls_back_immediately_once(tmp_path: Path) -> None:
    k = kernel(Plugin("pair", {BTC: 1.0, ETH: -2.0}, group="g1"))
    ex = StubExecutor()
    ex.results[ETH] = "rejected"
    rt = KernelRuntime(k, ex, str(tmp_path / "s.json"), str(tmp_path / "l"), "1", clock=lambda: 5.0)
    rt.boot()
    d = rt.run_once(snap())
    assert [(r.inst_id, r.delta_contracts) for r in d.rollbacks] == [(BTC, -1.0)]
    assert ex.orders == [(BTC, 1.0), (ETH, 2.0), (BTC, 1.0)]
    assert k.book.net_position(BTC) == pytest.approx(0.0)
    d = rt.run_once(snap(now=1_001.0))
    assert d.rollbacks == () and len(ex.orders) == 3
    rt.close()


def test_rollback_skips_frozen_leg() -> None:
    k = kernel(Plugin("pair", {BTC: 1.0, ETH: -2.0}, group="g1"))
    legs = {p.inst_id: p for p in k.step(snap()).orders}
    fill(k, legs[BTC], cl="b1")
    k.freeze(BTC, "manual")
    assert fill(k, legs[ETH], status="rejected", qty=0.0, cl="e1") == []


def test_lease_holder_stop_not_hijacked() -> None:
    class Oco(Plugin):
        def on_snapshot(self, snapshot: MarketSnapshot, current_pos: Mapping[str, float]) -> Sequence[Intent]:
            return [Intent("ev", "event", 2, BTC, 1.0, stop_px=49_000.0, exclusive_oco=True)]

    k = kernel(Oco("ev", {}), Plugin("pf", {BTC: 2.0}, stop=49_900.0))
    k.step(snap())
    assert k.plugin_stops == {BTC: [49_000.0]}


@pytest.mark.parametrize("bad", [{"exec_mode": "YOLO"}, {"inst_id": ""}])
def test_invalid_intent_fields_isolate_plugin(bad: dict[str, Any]) -> None:
    class Bad(Plugin):
        def on_snapshot(self, snapshot: MarketSnapshot, current_pos: Mapping[str, float]) -> Sequence[Intent]:
            import dataclasses
            return [dataclasses.replace(Intent("bad", "portfolio", 1, BTC, 1.0), **bad)]

    k = kernel(Bad("bad", {}), Plugin("ok", {ETH: 1.0}))
    d = k.step(snap())
    assert d.disabled_plugins == {"bad"} and [p.inst_id for p in d.orders] == [ETH]


def test_fallback_stop_pct_parsed_safely() -> None:
    k = MicroKernel(NettingBook(), [], {}, {"FALLBACK_STOP_PCT": "nan"})
    assert k.stop_synth.fallback_stop_pct == 0.08
    k = MicroKernel(NettingBook(), [], {}, {"FALLBACK_STOP_PCT": "0.05"})
    assert k.stop_synth.fallback_stop_pct == 0.05
