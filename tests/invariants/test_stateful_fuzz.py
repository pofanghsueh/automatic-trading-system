"""Offline stateful fuzz of MicroKernel + KernelRuntime + OkxExecutor against a fake OKX."""

import math
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from core.kernel import (
    ExchangeStop,
    KernelRuntime,
    MarketSnapshot,
    MicroKernel,
    StepDecision,
    stop_is_protective,
)
from core.netting_book import (
    ExecMode,
    InstSpec,
    Intent,
    NetOrderPlan,
    NettingBook,
    PluginKind,
    RiskTier,
)
from core.state import get_frozen_inst_ids
from core.types import BalanceSnapshot, OrderResult, PositionLeg
from subsystems.execution import OkxExecutor, TokenBucket

INSTS = ("BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP")
SPECS = {
    "BTC-USDT-SWAP": InstSpec("BTC-USDT-SWAP", 0.01, 0.01, 0.01, 0.1),
    "ETH-USDT-SWAP": InstSpec("ETH-USDT-SWAP", 0.1, 0.1, 0.1, 0.01),
    "SOL-USDT-SWAP": InstSpec("SOL-USDT-SWAP", 1.0, 1.0, 1.0, 0.001),
}
STEPS = 2_000
CALM_STEPS = 60
TOL = 1e-6
STEP_SEC = 600.0  # 2,000 steps span ~2 weeks so the daily breaker re-arms
MODES: tuple[ExecMode, ...] = ("SMART_MAKER", "IMMEDIATE_MARKET", "LIMIT_TTL")
Body = dict[str, Any] | list[dict[str, Any]] | None


class SimulatedCrash(BaseException):
    """Process death: escapes every ``except Exception``."""


class FakeOkxExchange:
    """Net-mode OKX simulator with seeded faults."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.flag = "1"
        self.faults = True
        self.pos: dict[str, float] = dict.fromkeys(INSTS, 0.0)
        self.mark = {"BTC-USDT-SWAP": 50_000.0, "ETH-USDT-SWAP": 2_500.0, "SOL-USDT-SWAP": 150.0}
        self.spread = dict.fromkeys(INSTS, 2.0)
        self.orders: dict[str, dict[str, Any]] = {}
        self.algos: dict[str, dict[str, Any]] = {}
        self.cash = 1_000_000.0
        self.balance_ok = True
        self.crash_armed = False
        self.algo_seq = 0
        self.counts: dict[str, int] = {}

    def _bump(self, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1

    def _fault(self, p: float) -> bool:
        return self.faults and self.rng.random() < p

    # ---------------------------------------------------------------- market
    def equity(self) -> float:
        return self.cash

    def move_market(self) -> None:
        for inst in INSTS:
            old = self.mark[inst]
            new = old * math.exp(self.rng.gauss(0.0, 0.01 if self.faults else 0.001))
            self.cash += self.pos[inst] * (new - old) * SPECS[inst].ct_val
            self.mark[inst] = new
            self.spread[inst] = 80.0 if self._fault(0.05) else 2.0
        # Resting limit orders (e.g. after a failed cancel) can fill between steps.
        for o in self.orders.values():
            if o["state"] in ("live", "partially_filled") and self.rng.random() < 0.3:
                self._fill(o, o["sz"] - o["acc"])
                o["state"] = "filled"
                self._bump("late_fill")
        for aid, a in list(self.algos.items()):
            inst = a["instId"]
            q = self.pos[inst]
            hit = (a["side"] == "sell" and self.mark[inst] <= a["trig"]) or (
                a["side"] == "buy" and self.mark[inst] >= a["trig"])
            if not hit:
                continue
            if (a["side"] == "sell" and q > 0) or (a["side"] == "buy" and q < 0):
                self.pos[inst] = 0.0
                self._bump("stop_triggered")
            del self.algos[aid]

    # ----------------------------------------------------------------- trading
    def _fill(self, o: dict[str, Any], qty: float) -> None:
        sign = 1.0 if o["side"] == "buy" else -1.0
        self.pos[o["instId"]] += sign * qty
        o["acc"] += qty

    def _place(self, body: dict[str, Any]) -> dict[str, Any]:
        inst = body["instId"]
        lot = SPECS[inst].lot_sz
        sz = float(body["sz"])
        q = self.pos[inst]
        sign = 1.0 if body["side"] == "buy" else -1.0
        if body["reduceOnly"] == "true":
            if q * sign >= 0:
                return {"code": "1", "data": [{"sCode": "51169", "sMsg": "no position to reduce"}]}
            sz = min(sz, abs(q))
        if self._fault(0.02):
            return {"code": "1", "data": [{"sCode": "51008", "sMsg": "insufficient margin"}]}
        o = {"instId": inst, "side": body["side"], "sz": sz, "acc": 0.0, "state": "live",
             "ordType": body["ordType"], "ordId": str(len(self.orders) + 1)}
        self.orders[body["clOrdId"]] = o
        if o["ordType"] in ("market", "ioc"):
            qty = sz
            if self._fault(0.15):
                qty = math.floor(sz * self.rng.random() / lot) * lot
                self._bump("partial")
            self._fill(o, qty)
            o["state"] = "filled" if qty >= sz - 1e-12 else "canceled"
        else:
            r = self.rng.random()
            if r < 0.6:
                self._fill(o, sz)
                o["state"] = "filled"
            elif r < 0.75:
                qty = math.floor(sz * self.rng.random() / lot) * lot
                if qty > 0:
                    self._fill(o, qty)
                    o["state"] = "partially_filled"
                    self._bump("limit_partial")
        return {"code": "0", "data": [{"sCode": "0", "ordId": o["ordId"], "clOrdId": body["clOrdId"]}]}

    def request(self, method: str, path: str, params: dict[str, Any] | None = None,
                body: Body = None) -> dict[str, Any]:
        if self._fault(0.01):
            self._bump("429")
            return {"code": "50011", "msg": "rate limit", "data": []}
        if path == "/api/v5/account/config":
            return {"code": "0", "data": [{"posMode": "net_mode"}]}
        if path == "/api/v5/account/set-leverage":
            return {"code": "0", "data": [{"lever": "5"}]}
        if path == "/api/v5/trade/cancel-algos":
            # OKX V5: a top-level JSON array of at most 10 {algoId, instId} items.
            assert isinstance(body, list) and 0 < len(body) <= 10, body
            assert all(isinstance(it, dict) and set(it) == {"algoId", "instId"} for it in body), body
            if self._fault(0.03):
                return {"code": "50001", "data": []}
            rows = []
            for item in body:
                self.algos.pop(item["algoId"], None)
                rows.append({"algoId": item["algoId"], "sCode": "0"})
            return {"code": "0", "data": rows}
        assert body is None or isinstance(body, dict), (path, body)
        if path == "/api/v5/trade/order" and method == "POST":
            assert body is not None and body["posSide"] == "net"
            if self.crash_armed and self._fault(0.5):
                self.crash_armed = False
                self._bump("crash")
                if self.rng.random() < 0.5:
                    self._place(body)  # crash after the exchange accepted it
                raise SimulatedCrash
            r = self.rng.random() if self.faults else 1.0
            if r < 0.02:
                self._bump("timeout")
                if self.rng.random() < 0.5:
                    self._place(body)
                raise TimeoutError("read timeout")
            if r < 0.04:
                self._bump("524")
                if self.rng.random() < 0.5:
                    self._place(body)
                return {"code": "524", "msg": "origin timeout", "data": []}
            return self._place(body)
        if path == "/api/v5/trade/order" and method == "GET":
            assert params is not None
            if self._fault(0.02):
                self._bump("query_err")
                return {"code": "50001", "msg": "service unavailable", "data": []}
            o = self.orders.get(params.get("clOrdId", ""))
            if o is None:
                return {"code": "51603", "msg": "order does not exist", "data": []}
            return {"code": "0", "data": [{"state": o["state"], "accFillSz": str(o["acc"]), "avgPx": "1",
                                            "ordId": o["ordId"]}]}
        if path == "/api/v5/trade/cancel-order":
            assert body is not None
            o = self.orders.get(body.get("clOrdId", ""))
            if o is None:
                return {"code": "1", "data": [{"sCode": "51603"}]}
            if o["state"] in ("live", "partially_filled"):
                if self._fault(0.2):
                    self._bump("cancel_fail")
                    return {"code": "1", "data": [{"sCode": "51000", "sMsg": "cancel failed"}]}
                if self.rng.random() < 0.3:
                    self._fill(o, o["sz"] - o["acc"])
                    o["state"] = "filled"
                else:
                    o["state"] = "canceled"
            return {"code": "0", "data": [{"sCode": "0"}]}
        if path == "/api/v5/trade/order-algo":
            assert body is not None and body["reduceOnly"] == "true" and body["closeFraction"] == "1"
            if self._fault(0.03):
                self._bump("stop_fail")
                return {"code": "1", "data": [{"sCode": "51000", "sMsg": "param error"}]}
            self.algo_seq += 1
            aid = f"al{self.algo_seq}"
            self.algos[aid] = {"instId": body["instId"], "side": body["side"], "trig": float(body["slTriggerPx"])}
            return {"code": "0", "data": [{"sCode": "0", "algoId": aid}]}
        if path == "/api/v5/trade/orders-algo-pending":
            assert params is not None
            return {"code": "0", "data": [{"algoId": a} for a, v in self.algos.items()
                                          if v["instId"] == params["instId"]]}
        return {"code": "1", "msg": f"unknown {method} {path}", "data": []}

    def exchange_stops(self) -> dict[str, tuple[ExchangeStop, ...]]:
        out: dict[str, list[ExchangeStop]] = {}
        for aid, a in self.algos.items():
            out.setdefault(a["instId"], []).append(ExchangeStop(a["instId"], aid, a["side"], a["trig"], 0.0,
                                                                 close_fraction=1.0))
        return {k: tuple(v) for k, v in out.items()}


class FuzzPlugin:
    """Random target walker; can crash, emit NaN, lease, and trade leg groups."""

    def __init__(self, pid: str, kind: PluginKind, tier: RiskTier, rng: random.Random,
                 oco: bool = False, legs: bool = False, crashy: bool = False) -> None:
        self.plugin_id = pid
        self.kind = kind
        self.tier = tier
        self.rng = rng
        self.oco = oco
        self.legs = legs
        self.crashy = crashy
        self.calm = False

    def on_snapshot(self, snapshot: MarketSnapshot, current_pos: Mapping[str, float]) -> Sequence[Intent]:
        r = self.rng.random()
        if self.calm:
            return [Intent(self.plugin_id, self.kind, self.tier, i, 0.0, exec_mode="IMMEDIATE_MARKET") for i in INSTS]
        if self.crashy and r < 0.004:
            raise RuntimeError("plugin bug")
        if self.crashy and r < 0.006:
            return [Intent(self.plugin_id, self.kind, self.tier, INSTS[0], math.nan)]
        out: list[Intent] = []
        gid = f"{self.plugin_id}g{int(snapshot.now_ts)}" if self.legs and r < 0.3 else None
        for inst in INSTS:
            if self.rng.random() < 0.5 and gid is None:
                continue
            spec = snapshot.specs[inst]
            notional = self.rng.choice((0.0, 0.0, 5_000.0, 20_000.0, 120_000.0))
            contracts = notional / (snapshot.mark_px[inst] * spec.ct_val)
            tgt = round(self.rng.choice((-1, 1)) * contracts / spec.lot_sz) * spec.lot_sz
            tgt += self.rng.choice((0.0, 0.0, spec.lot_sz * 0.3))  # occasional dust
            mark = snapshot.mark_px[inst]
            stop = mark * (0.95 if tgt > 0 else 1.05) if self.rng.random() < 0.7 else None
            mode: ExecMode = self.rng.choice(MODES)
            out.append(Intent(self.plugin_id, self.kind, self.tier, inst, tgt, stop_px=stop, exec_mode=mode,
                              exclusive_oco=self.oco and self.rng.random() < 0.5, leg_group_id=gid,
                              ttl_sec=self.rng.choice((0.0, 2.0)),
                              max_spread_bps=25.0))
        return out


class World:
    def __init__(self, tmp: Path, seed: int) -> None:
        self.tmp = tmp
        self.rng = random.Random(seed)
        self.ex = FakeOkxExchange(random.Random(seed + 1))
        self.clock = 0.0
        self.now = 1_700_000_000.0
        prng = random.Random(seed + 2)
        self.plugins = [
            FuzzPlugin("core", "portfolio", 1, prng),
            FuzzPlugin("evt", "event", 2, prng, oco=True),
            FuzzPlugin("pair", "event", 3, prng, legs=True),
            FuzzPlugin("buggy", "portfolio", 2, prng, crashy=True),
        ]
        self.runtime = self._boot(fresh=True)
        self.in_step = False
        self.pending_cashflow = 0.0
        self.net_cashflow = 0.0
        self.frozen_at_start: dict[str, list[str]] = {}
        self.ledger_at_step: dict[str, dict[str, float]] = {}
        self.ledger_at_plan: dict[str, dict[str, float]] = {}

    def _sleep(self, sec: float) -> None:
        self.clock += sec

    def _boot(self, fresh: bool = False) -> KernelRuntime:
        cfg = {"ACCOUNT_DAILY_LOSS_LIMIT_PCT": 0.08, "ACCOUNT_MAX_DRAWDOWN_LIMIT_PCT": 0.9,
               "FALLBACK_STOP_PCT": 0.08}
        k = MicroKernel(NettingBook(), self.plugins, {}, cfg)
        bucket = TokenBucket(1_000.0, 1_000.0, clock=lambda: self.clock, sleeper=self._sleep)
        exe = OkxExecutor(self.ex, str(self.tmp / "wal.jsonl"), bucket)
        rt = KernelRuntime(k, exe, str(self.tmp / "state.json"), str(self.tmp / "kernel.lock"), "1",
                           clock=lambda: self.now)
        rt.boot()
        assert rt.boot_log == ["lock", "account_mode", "load_state", "recover", "main_loop"]
        return rt

    @property
    def kernel(self) -> MicroKernel:
        return self.runtime.kernel

    def snapshot(self) -> MarketSnapshot:
        legs = {
            i: PositionLeg(i, "long" if q > 0 else "short", "net", abs(q), 0.0, 0.0)
            for i, q in self.ex.pos.items() if abs(q) > 1e-12
        }
        eq = self.ex.equity()
        cash = self.pending_cashflow
        self.pending_cashflow = 0.0
        return MarketSnapshot(
            now_ts=self.now,
            balance=BalanceSnapshot(eq, eq, eq, 0.0, eq, self.ex.balance_ok),
            positions=legs,
            specs=SPECS,
            mark_px=dict(self.ex.mark),
            spread_bps=dict(self.ex.spread),
            exchange_stops=self.ex.exchange_stops(),
            pending_insts=frozenset(get_frozen_inst_ids(self.kernel.state)),
            cashflow_delta_usd=cash,
        )

    def perturb(self) -> None:
        r = self.rng.random()
        self.ex.balance_ok = not (self.ex.faults and r < 0.01)
        if self.ex.faults and self.rng.random() < 0.02:
            amt = self.rng.choice((-200_000.0, 150_000.0, 300_000.0))
            self.ex.cash += amt
            self.pending_cashflow += amt
            self.net_cashflow += amt
        if self.ex.faults and self.rng.random() < 0.003:
            self.ex.cash -= 0.1 * (self.ex.cash - self.net_cashflow)  # real loss: breaker territory
        if self.ex.faults and self.rng.random() < 0.01:
            self.ex.crash_armed = True

    def run_step(self) -> StepDecision | None:
        snap = self.snapshot()
        k = self.kernel
        net_before = {i: k.book.net_position(i) for i in INSTS}
        self.frozen_at_start = {i: list(r) for i, r in k.freeze_reasons.items()}
        try:
            decision = self.runtime.run_once(snap)
        except SimulatedCrash:
            self.runtime.close()
            self.runtime = self._boot()
            return None
        self.check_invariants(snap, decision, net_before)
        if decision.global_mode == "REDUCE_ONLY":
            # (4) REDUCE_ONLY: no plugin sub-ledger gains exposure or flips during the step.
            for pid, before in self.ledger_at_step.items():
                after = k.book.positions_for(pid)
                for inst in set(before) | set(after):
                    b, a = before.get(inst, 0.0), after.get(inst, 0.0)
                    assert abs(a) <= abs(b) + TOL and a * b >= -TOL, (
                        f"REDUCE_ONLY grew {pid}/{inst}: {b} -> {a}")
            for pid in set(k.book.plugin_ids()) - set(self.ledger_at_step):
                assert not k.book.positions_for(pid), f"REDUCE_ONLY opened {pid}"
        return decision

    # ------------------------------------------------------------- invariants
    def check_invariants(self, snap: MarketSnapshot, d: StepDecision, net_before: Mapping[str, float]) -> None:
        k = self.kernel
        frozen = set(k.frozen_insts)
        pending = get_frozen_inst_ids(k.state)
        # (1) position conservation (pending = per this snapshot, or still pending now)
        for inst in INSTS:
            if inst in frozen or inst in pending or inst in snap.pending_insts:
                continue
            gap = abs(k.book.net_position(inst) - self.ex.pos[inst])
            assert gap <= TOL, (
                f"conservation {inst}: book={k.book.net_position(inst)} exch={self.ex.pos[inst]} "
                f"frozen_at_start={self.frozen_at_start}")
        # (2) zero naked exposure
        stops = self.ex.exchange_stops()
        for inst in INSTS:
            q = self.ex.pos[inst]
            if abs(q) < SPECS[inst].min_sz - 1e-12 or inst in frozen or inst in pending:
                continue
            if any(stop_is_protective(s, q, self.ex.mark[inst]) for s in stops.get(inst, ())):
                continue
            assert d.global_mode == "REDUCE_ONLY", f"naked {inst} pos={q} stops={stops.get(inst)}"
        # (3) fail-closed
        for p in d.orders:
            assert p.inst_id not in snap.pending_insts, f"order on pending {p.inst_id}"
            if d.global_mode == "REDUCE_ONLY":
                assert p.reduce_only, f"risk-increasing order under REDUCE_ONLY: {p}"
                assert abs(net_before[p.inst_id] + p.delta_contracts) <= abs(net_before[p.inst_id]) + 1e-9
        for pid in d.disabled_plugins:
            for inst, q in k.book.positions_for(pid).items():
                if abs(q) > 1e-12 and inst not in frozen:
                    assert any(it.plugin_id == pid and it.inst_id == inst and it.target_contracts == 0.0
                               and it.exec_mode == "IMMEDIATE_MARKET" for it in k.last_intents)


def test_stateful_fuzz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, seed=20261203)

    real_time = time.time
    calls = {"in_step": 0}
    oco_checks: dict[str, int] = {}
    original_step = MicroKernel.step

    def guarded_time() -> float:
        if world.in_step:
            calls["in_step"] += 1
        return real_time()

    def guarded_step(self: MicroKernel, snapshot: MarketSnapshot) -> StepDecision:
        frozen_before = set(self.frozen_insts) | set(snapshot.pending_insts)
        world.ledger_at_step = {pid: self.book.positions_for(pid) for pid in self.book.plugin_ids()}
        world.in_step = True
        try:
            d = original_step(self, snapshot)
        finally:
            world.in_step = False
        # (6) EXCLUSIVE_OCO: non-holders are planned flat and cannot supply the stop.
        exempt = frozen_before | set(d.frozen_insts) | get_frozen_inst_ids(self.state)
        for inst in INSTS:
            lease = self.book.lease_for(inst)
            if lease is None or inst in exempt:
                continue
            grouped = {it.plugin_id for it in self.last_intents if it.inst_id == inst and it.leg_group_id}
            planned = self.book.last_targets.get(inst, {})
            for pid, book in world.ledger_at_plan.items():
                if pid == lease.plugin_id or pid in grouped or abs(book.get(inst, 0.0)) <= 1e-12:
                    continue
                assert planned.get(pid) == 0.0, f"non-holder {pid} not zeroed on {inst}: {planned}"
            for pid, tgt in planned.items():
                if pid != lease.plugin_id:
                    assert tgt == 0.0, f"non-holder {pid} target {tgt} on leased {inst}"
            holder_stops = {it.stop_px for it in self.last_intents
                            if it.plugin_id == lease.plugin_id and it.inst_id == inst}
            assert set(self.plugin_stops.get(inst, [])) <= holder_stops, "non-holder stop hijack"
            oco_checks["n"] += 1
        # (3) no order may touch an instrument that was L2-frozen when the step began
        for p in d.orders:
            assert p.inst_id not in frozen_before, f"order on frozen {p.inst_id}"
            assert p.inst_id not in d.frozen_insts
        return d

    original_result = MicroKernel.on_order_result

    def guarded_result(self: MicroKernel, plan: NetOrderPlan, result: OrderResult,
                       now_ts: float) -> list[NetOrderPlan]:
        rbs = original_result(self, plan, result, now_ts)
        snap = self._snapshot
        no_touch = set(self.frozen_insts) | get_frozen_inst_ids(self.state)
        no_touch |= set(snap.pending_insts) if snap is not None else set()
        for rb in rbs:
            # (5) saga rollbacks never touch frozen / pending instruments
            assert rb.inst_id not in no_touch, f"rollback on blocked {rb.inst_id}"
            implied = self._exch_net.get(rb.inst_id, 0.0) + self._step_fills.get(rb.inst_id, 0.0)
            can_reduce = implied * rb.delta_contracts < -1e-12 and abs(rb.delta_contracts) <= abs(implied) + 1e-9
            assert (rb.reduce_only or not can_reduce) and rb.leg_group_id is None
        return rbs

    monkeypatch.setattr(time, "time", guarded_time)
    monkeypatch.setattr(MicroKernel, "step", guarded_step)
    monkeypatch.setattr(MicroKernel, "on_order_result", guarded_result)
    original_plan = NettingBook.compute_net_plan

    def recording_plan(self: NettingBook, *args: Any, **kw: Any) -> list[NetOrderPlan]:
        world.ledger_at_plan = {pid: self.positions_for(pid) for pid in self.plugin_ids()}
        return original_plan(self, *args, **kw)

    monkeypatch.setattr(NettingBook, "compute_net_plan", recording_plan)

    oco_checks["n"] = 0
    steps = 0
    modes: set[str] = set()
    disabled_seen = False
    rollbacks = 0
    oco_seen = False
    for _ in range(STEPS):
        world.now += STEP_SEC
        world.perturb()
        d = world.run_step()
        steps += 1
        if d is not None:
            modes.add(d.global_mode)
            disabled_seen |= bool(d.disabled_plugins)
            rollbacks += len(d.rollbacks)
        oco_seen |= any(world.kernel.book.lease_for(i) is not None for i in INSTS)
        world.ex.move_market()

    # Calm phase: faults off, every plugin targets flat; book and exchange converge to zero.
    world.ex.faults = False
    world.ex.balance_ok = True
    world.ex.crash_armed = False
    for p in world.plugins:
        p.calm = True
    for _ in range(CALM_STEPS):
        world.now += STEP_SEC
        world.run_step()
        steps += 1
        world.ex.move_market()

    assert steps >= 2_000
    assert calls["in_step"] == 0, "time.time() called inside MicroKernel.step"
    c = world.ex.counts
    for fault in ("timeout", "524", "partial", "crash", "stop_fail", "429", "stop_triggered",
                  "limit_partial", "cancel_fail", "late_fill"):
        assert c.get(fault, 0) > 0, f"fault {fault} never exercised: {c}"
    assert oco_checks["n"] > 0
    assert disabled_seen and "REDUCE_ONLY" in modes and oco_seen and rollbacks > 0, (
        disabled_seen, modes, oco_seen, rollbacks)

    k = world.kernel
    for inst in INSTS:
        if inst in k.frozen_insts:
            continue
        assert abs(world.ex.pos[inst]) < SPECS[inst].min_sz, f"{inst} not flattened: {world.ex.pos[inst]}"
        for pid in k.disabled_plugins:
            assert abs(k.book.positions_for(pid).get(inst, 0.0)) < SPECS[inst].min_sz
