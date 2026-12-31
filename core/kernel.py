"""Deterministic microkernel: plugin isolation, fault domains, stops, saga and boot.

``MicroKernel.step`` is pure: no wall clock, disk or network access. All IO
lives in ``KernelRuntime``. Standard library only.
"""

import dataclasses
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from core.netting_book import (
    DriftAlert,
    ExecMode,
    InstSpec,
    Intent,
    NetOrderPlan,
    NettingBook,
    PluginKind,
    RiskTier,
)
from core.state import (
    ProcessLock,
    atomic_write_json,
    get_frozen_inst_ids,
    reconcile_pending_orders,
    record_failed_algo_cancels,
    record_pending_order,
    retry_pending_algo_cancels,
    update_and_check_account_circuit_breaker,
)
from core.types import BalanceSnapshot, OrderResult, PositionLeg, parse_finite_float

PluginStatus = Literal["ACTIVE", "DISABLED"]
GlobalMode = Literal["NORMAL", "REDUCE_ONLY"]

_EPS = 1e-12
_DRIFT_EPS = 1e-9
_TERMINAL_WAL = ("filled", "partial", "canceled", "rejected")
_EXEC_MODES: frozenset[str] = frozenset(("SMART_MAKER", "IMMEDIATE_MARKET", "LIMIT_TTL"))
_KINDS: frozenset[str] = frozenset(("portfolio", "event"))


@dataclass(frozen=True)
class ExchangeStop:
    inst_id: str
    algo_id: str
    side: Literal["buy", "sell"]
    trigger_px: float
    sz: float
    close_fraction: float = 0.0  # 1.0 = closes the whole position (OKX ``closeFraction="1"``)


@dataclass(frozen=True)
class StopDirective:
    inst_id: str
    action: Literal["place", "replace", "cancel"]
    side: Literal["buy", "sell"]
    trigger_px: float
    sz: float
    cancel_algo_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarketSnapshot:
    now_ts: float
    balance: BalanceSnapshot
    positions: Mapping[str, PositionLeg]
    specs: Mapping[str, InstSpec]
    mark_px: Mapping[str, float]
    spread_bps: Mapping[str, float]
    exchange_stops: Mapping[str, tuple[ExchangeStop, ...]]
    pending_insts: frozenset[str]
    cashflow_delta_usd: float = 0.0
    cashflow_offset_usd: float = 0.0  # cumulative recorded cashflow (set by ``MicroKernel.step`` for plugins)


@dataclass(frozen=True)
class LegGroupState:
    group_id: str
    inst_ids: tuple[str, ...]
    fills: dict[str, float]
    status: Literal["open", "committed", "rolling_back", "aborted"]


@dataclass(frozen=True)
class StepDecision:
    orders: tuple[NetOrderPlan, ...]
    stops: tuple[StopDirective, ...]
    rollbacks: tuple[NetOrderPlan, ...]
    drift_alerts: tuple[DriftAlert, ...]
    frozen_insts: frozenset[str]
    disabled_plugins: frozenset[str]
    global_mode: GlobalMode
    cb_reason: str
    adjusted_equity_usd: float


class StrategyPlugin(Protocol):
    plugin_id: str
    kind: PluginKind
    tier: RiskTier

    def on_snapshot(self, snapshot: MarketSnapshot, current_pos: Mapping[str, float]) -> Sequence[Intent]: ...


def _finite(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def eff_trading_eq(bal: BalanceSnapshot) -> float:
    """Equity to size orders / IMR off: ``trading_eq`` when valid (capped at ``total_eq``), else ``total_eq``."""
    if _finite(bal.trading_eq) and bal.trading_eq > 0.0:
        if _finite(bal.total_eq) and bal.total_eq > 0.0:
            return min(bal.total_eq, bal.trading_eq)
        return bal.trading_eq
    return bal.total_eq


def exchange_net_positions(positions: Mapping[str, PositionLeg]) -> dict[str, float]:
    """Signed net contracts per instrument from exchange position legs."""
    out: dict[str, float] = {}
    for leg in positions.values():
        qty = abs(leg.contracts) if leg.side == "long" else -abs(leg.contracts)
        out[leg.inst_id] = out.get(leg.inst_id, 0.0) + qty
    return out


def stop_is_protective(stop: ExchangeStop, net_pos: float, mark: float) -> bool:
    """A stop closes all of ``net_pos`` and sits on the losing side of ``mark``."""
    full = (_finite(stop.close_fraction) and abs(stop.close_fraction - 1.0) <= 1e-9) or (
        _finite(stop.sz) and stop.sz >= abs(net_pos) - 1e-9
    )
    if not full:
        return False
    if net_pos > 0:
        return stop.side == "sell" and 0.0 < stop.trigger_px < mark
    if net_pos < 0:
        return stop.side == "buy" and stop.trigger_px > mark
    return False


class StopSynthesizer:
    """Derives one directional cloud stop per net position."""

    def __init__(
        self, fallback_stop_pct: float = 0.08, px_tol_bps: float = 15.0, max_stop_pct: float | None = None
    ) -> None:
        if not (_finite(fallback_stop_pct) and 0.0 < fallback_stop_pct < 1.0):
            raise ValueError(f"fallback_stop_pct out of range: {fallback_stop_pct!r}")
        max_pct = fallback_stop_pct if max_stop_pct is None else max_stop_pct
        if not (_finite(max_pct) and fallback_stop_pct <= max_pct < 1.0):
            raise ValueError(f"max_stop_pct out of range: {max_stop_pct!r}")
        self.fallback_stop_pct = fallback_stop_pct
        self.px_tol_bps = px_tol_bps
        self.max_stop_pct = max_pct
        # Non-flat instruments whose stop could not be evaluated (no valid mark) on the last call.
        self.unverified: set[str] = set()

    def _within_max(self, stop: ExchangeStop, mark: float) -> bool:
        return abs(mark - stop.trigger_px) / mark <= self.max_stop_pct + self.px_tol_bps / 1e4

    def desired(
        self, net: float, stops: Sequence[float], mark: float, spec: InstSpec | None
    ) -> tuple[Literal["buy", "sell"], float, bool]:
        """``(side, trigger, from_plugin)`` for a non-zero ``net``."""
        tick = spec.tick_sz if spec is not None and spec.tick_sz > 0 else 0.0
        if net > 0:
            valid = [s for s in stops if _finite(s) and 0.0 < s < mark]
            if valid:  # a plugin stop is never looser than the hard ``max_stop_pct`` ceiling
                trig = max(max(valid), mark * (1.0 - self.max_stop_pct))
            else:
                trig = mark * (1.0 - self.fallback_stop_pct)
            if tick:
                trig = math.floor(trig / tick + 1e-9) * tick
                if trig >= mark:
                    trig -= tick
            return "sell", trig, bool(valid)
        valid = [s for s in stops if _finite(s) and s > mark]
        if valid:
            trig = min(min(valid), mark * (1.0 + self.max_stop_pct))
        else:
            trig = mark * (1.0 + self.fallback_stop_pct)
        if tick:
            trig = math.ceil(trig / tick - 1e-9) * tick
            if trig <= mark:
                trig += tick
        return "buy", trig, bool(valid)

    def synthesize(
        self,
        net_positions: Mapping[str, float],
        plugin_stops: Mapping[str, Sequence[float]],
        mark_px: Mapping[str, float],
        specs: Mapping[str, InstSpec],
        exchange_stops: Mapping[str, tuple[ExchangeStop, ...]],
    ) -> list[StopDirective]:
        out: list[StopDirective] = []
        self.unverified = set()
        insts = {i for i, p in net_positions.items() if abs(p) > _EPS} | {i for i, s in exchange_stops.items() if s}
        for inst_id in sorted(insts):
            net = float(net_positions.get(inst_id, 0.0))
            existing = tuple(exchange_stops.get(inst_id, ()))
            if abs(net) <= _EPS:
                if existing:
                    ids = tuple(s.algo_id for s in existing)
                    out.append(StopDirective(inst_id, "cancel", existing[0].side, 0.0, 0.0, ids))
                continue
            mark = mark_px.get(inst_id)
            if mark is None or not _finite(mark) or mark <= 0.0:
                self.unverified.add(inst_id)
                continue
            side, trig, from_plugin = self.desired(net, plugin_stops.get(inst_id, ()), mark, specs.get(inst_id))
            sz = abs(net)

            keep = next(
                (
                    s
                    for s in existing
                    if stop_is_protective(s, net, mark)
                    and self._within_max(s, mark)
                    and (not from_plugin or abs(s.trigger_px - trig) / trig * 1e4 <= self.px_tol_bps)
                ),
                None,
            )
            if keep is not None:
                extra = tuple(s.algo_id for s in existing if s is not keep)
                if extra:
                    out.append(StopDirective(inst_id, "cancel", side, trig, sz, extra))
                continue
            ids = tuple(s.algo_id for s in existing)
            out.append(StopDirective(inst_id, "replace" if ids else "place", side, trig, sz, ids))
        return out


class LegGroupManager:
    """Saga coordinator for multi-leg orders: all legs fill or filled legs unwind."""

    def __init__(self) -> None:
        self.groups: dict[str, LegGroupState] = {}
        self._done: dict[str, set[str]] = {}

    def register(self, group_id: str, inst_ids: Sequence[str]) -> None:
        legs = tuple(dict.fromkeys(inst_ids))
        if not legs:
            raise ValueError(f"leg group {group_id} has no legs")
        self.groups[group_id] = LegGroupState(group_id, legs, dict.fromkeys(legs, 0.0), "open")
        self._done[group_id] = set()

    def is_open(self, group_id: str) -> bool:
        st = self.groups.get(group_id)
        return st is not None and st.status == "open"

    def on_result(self, group_id: str, result: OrderResult) -> list[NetOrderPlan]:
        st = self.groups.get(group_id)
        if st is None:
            return []
        filled = result.filled_sz if _finite(result.filled_sz) and result.filled_sz > 0 else 0.0
        signed = filled if result.side == "buy" else -filled
        st.fills[result.inst_id] = st.fills.get(result.inst_id, 0.0) + signed
        if result.status == "uncertain":
            self.groups[group_id] = dataclasses.replace(st, status="aborted")
            return []
        if st.status == "aborted":
            return []
        if st.status == "open" and result.status == "filled":
            self._done[group_id].add(result.inst_id)
            if self._done[group_id] >= set(st.inst_ids):
                self.groups[group_id] = dataclasses.replace(st, status="committed")
            return []
        if st.status == "committed":
            return []
        self.groups[group_id] = dataclasses.replace(st, status="rolling_back")
        rollbacks: list[NetOrderPlan] = []
        for inst_id in st.inst_ids:
            qty = st.fills.get(inst_id, 0.0)
            if abs(qty) <= _EPS:
                continue
            st.fills[inst_id] = 0.0
            rollbacks.append(
                NetOrderPlan(
                    inst_id=inst_id,
                    delta_contracts=-qty,
                    side="sell" if qty > 0 else "buy",
                    reduce_only=True,
                    exec_mode="IMMEDIATE_MARKET",
                    leg_group_id=None,
                    contributors={},
                )
            )
        return rollbacks


class MicroKernel:
    """Pure decision core; ``state`` is the persisted, JSON-safe kernel state."""

    def __init__(
        self,
        book: NettingBook,
        plugins: Sequence[StrategyPlugin],
        state: dict[str, Any],
        config: Mapping[str, Any],
        stop_synth: StopSynthesizer | None = None,
    ) -> None:
        self.book = book
        self.plugins = list(plugins)
        self.state = state
        self.config = config
        fallback = parse_finite_float(config.get("FALLBACK_STOP_PCT"), 0.08)
        fallback = 0.08 if fallback is None else fallback
        self.stop_synth = stop_synth or StopSynthesizer(fallback_stop_pct=fallback)
        self.legs = LegGroupManager()
        self.last_intents: tuple[Intent, ...] = ()
        self._group_fills: dict[str, dict[str, dict[str, float]]] = {}
        self._plugin_stops: dict[str, list[float]] = {}
        self._snapshot: MarketSnapshot | None = None
        self._exch_net: dict[str, float] = {}
        self._step_fills: dict[str, float] = {}
        self._live_stops: dict[str, tuple[ExchangeStop, ...]] = {}
        self._mode: GlobalMode = "NORMAL"

    # ---------------------------------------------------------------- state io
    def _slot(self, name: str, default: Any) -> Any:
        val = self.state.get(name)
        if not isinstance(val, type(default)):
            val = self.state[name] = default
        return val

    @property
    def freeze_reasons(self) -> dict[str, list[str]]:
        reasons: dict[str, list[str]] = self._slot("freeze_reasons", {})
        return reasons

    @property
    def frozen_insts(self) -> frozenset[str]:
        return frozenset(k for k, v in self.freeze_reasons.items() if v)

    @property
    def disabled_plugins(self) -> frozenset[str]:
        return frozenset(self._slot("disabled_plugins", []))

    @property
    def cashflow_offset_usd(self) -> float:
        val = self.state.get("cashflow_offset_usd", 0.0)
        return float(val) if _finite(val) else 0.0

    def plugin_status(self, plugin_id: str) -> PluginStatus:
        return "DISABLED" if plugin_id in self.disabled_plugins else "ACTIVE"

    def freeze(self, inst_id: str, reason: str) -> None:
        bucket = self.freeze_reasons.setdefault(inst_id, [])
        if reason not in bucket:
            bucket.append(reason)

    def unfreeze(self, inst_id: str, reason: str) -> None:
        bucket = self.freeze_reasons.get(inst_id)
        if bucket and reason in bucket:
            bucket.remove(reason)
        if not self.freeze_reasons.get(inst_id):
            self.freeze_reasons.pop(inst_id, None)

    def to_persisted(self) -> dict[str, Any]:
        self.state["book"] = self.book.to_dict()
        return self.state

    def restore(self, data: Mapping[str, Any]) -> None:
        self.state.clear()
        self.state.update(json.loads(json.dumps(data)))
        if isinstance(self.state.get("book"), dict):
            self.book = NettingBook.from_dict(self.state["book"])

    def record_cashflow(self, delta_usd: float) -> float:
        if not _finite(delta_usd):
            raise ValueError(f"non-finite cashflow {delta_usd!r}")
        offset = self.cashflow_offset_usd + float(delta_usd)
        self.state["cashflow_offset_usd"] = offset
        return offset

    def _update_nav_index(self, raw_eq: float, offset: float, ok: bool) -> float:
        """Time-weighted NAV share-unit index: cashflows never read as returns, in either direction."""
        simple = raw_eq - offset
        if not ok or not _finite(raw_eq) or raw_eq <= 0.0:
            return parse_finite_float(self.state.get("nav_index_usd"), simple) or simple
        nav = parse_finite_float(self.state.get("nav_index_usd"))
        last_raw = parse_finite_float(self.state.get("nav_last_raw_eq"))
        last_off = parse_finite_float(self.state.get("nav_last_offset"), 0.0) or 0.0
        if nav is None or nav <= 0.0 or last_raw is None or last_raw <= 0.0:
            base = simple if _finite(simple) and simple > 0.0 else raw_eq
            self.state["nav_index_usd"] = base
            self.state["nav_last_raw_eq"] = raw_eq
            self.state["nav_last_offset"] = offset
            return base
        d_cf = offset - last_off
        if d_cf == 0.0 and last_off == 0.0 and nav == last_raw:
            nav = raw_eq  # no cashflow ever: identical to the legacy ``total_eq - offset`` (bit-exact)
        else:
            denom = last_raw + max(0.0, d_cf)
            step_ret = (raw_eq - last_raw - d_cf) / denom if denom > _EPS else 0.0
            nav = max(0.0, nav * (1.0 + step_ret))
        self.state["nav_index_usd"] = nav
        self.state["nav_last_raw_eq"] = raw_eq
        self.state["nav_last_offset"] = offset
        return nav

    def _next_id(self, prefix: str) -> str:
        seq = int(self.state.get("ord_seq", 0)) + 1
        self.state["ord_seq"] = seq
        tag = "".join(ch for ch in str(self.config.get("CL_ORD_PREFIX", "mk")) if ch.isalnum())[:8]
        return f"{tag}{prefix}{seq}"

    # -------------------------------------------------------------------- step
    def _disable(self, plugin_id: str) -> None:
        disabled = self._slot("disabled_plugins", [])
        if plugin_id not in disabled:
            disabled.append(plugin_id)
        self.book.release_all_leases(plugin_id)

    def _valid(self, plugin: StrategyPlugin, intents: Sequence[Intent]) -> bool:
        for it in intents:
            if not isinstance(it, Intent) or it.plugin_id != plugin.plugin_id:
                return False
            if not (isinstance(it.inst_id, str) and it.inst_id.strip()):
                return False
            if it.exec_mode not in _EXEC_MODES or it.kind not in _KINDS:
                return False
            if it.leg_group_id is not None and not isinstance(it.leg_group_id, str):
                return False
            if not _finite(it.target_contracts) or it.tier not in (1, 2, 3):
                return False
            if it.stop_px is not None and not (_finite(it.stop_px) and it.stop_px > 0):
                return False
            if not (_finite(it.ttl_sec) and _finite(it.max_spread_bps)):
                return False
        return True

    def step(self, snapshot: MarketSnapshot) -> StepDecision:
        now = snapshot.now_ts
        offset = self.cashflow_offset_usd
        if snapshot.cashflow_delta_usd:
            offset = self.record_cashflow(snapshot.cashflow_delta_usd)
        adjusted = self._update_nav_index(snapshot.balance.total_eq, offset, snapshot.balance.ok)

        # L3: account-level fault domain.
        mode: GlobalMode = "NORMAL"
        cb_reason = ""
        cb_tripped = False
        if not snapshot.balance.ok:
            mode, cb_reason = "REDUCE_ONLY", "balance_not_ok"
        else:
            tripped, reason = update_and_check_account_circuit_breaker(
                self.state, adjusted, dict(self.config), now_ts=now
            )
            if tripped:
                cb_tripped = True
                mode, cb_reason = "REDUCE_ONLY", reason
            elif not _finite(adjusted) or adjusted <= 0.0:
                mode, cb_reason = "REDUCE_ONLY", "non_positive_adjusted_equity"

        # L2: drift reconciliation and freeze healing.
        exch_net = exchange_net_positions(snapshot.positions)
        pending = set(snapshot.pending_insts) | get_frozen_inst_ids(self.state)
        for inst_id, reasons in list(self.freeze_reasons.items()):
            gap = abs(exch_net.get(inst_id, 0.0) - self.book.net_position(inst_id))
            if "drift" in reasons and inst_id not in pending and gap <= _DRIFT_EPS:
                self.unfreeze(inst_id, "drift")
        # A failed stop does not make fills unknown, so stop-only freezes still reconcile.
        fills_unknown = {i for i, r in self.freeze_reasons.items() if any(x != "stop" for x in r)}
        alerts = self.book.reconcile_drift(exch_net, fills_unknown | pending, eps=_DRIFT_EPS)
        for alert in alerts:
            if alert.action == "freeze":
                self.freeze(alert.inst_id, "drift")
        # External shrinks (stop-outs, ADL, liquidations) are forwarded so plugins can resync targets.
        for plugin in self.plugins:
            pid = plugin.plugin_id
            shrunk = self.book.last_shrunk.get(pid)
            if not shrunk or pid in self.disabled_plugins:
                continue
            hook = getattr(plugin, "on_external_shrink", None)
            if not callable(hook):
                continue
            try:
                for inst_id, new_pos in sorted(shrunk.items()):
                    hook(inst_id, new_pos)
            except Exception:  # noqa: BLE001 - L1 fault domain isolates any plugin failure
                self._disable(pid)

        # L1: plugin isolation.
        plugin_snap = snapshot if offset == 0.0 else dataclasses.replace(snapshot, cashflow_offset_usd=offset)
        intents: list[Intent] = []
        for plugin in self.plugins:
            pid = plugin.plugin_id
            if pid in self.disabled_plugins:
                continue
            try:
                out = list(plugin.on_snapshot(plugin_snap, self.book.positions_for(pid)))
            except Exception:  # noqa: BLE001 - L1 fault domain isolates any plugin failure
                self._disable(pid)
                continue
            if not self._valid(plugin, out):
                self._disable(pid)
                continue
            intents.extend(out)
        for pid in sorted(self.disabled_plugins):
            intents.extend(self.book.zero_plugin_intents(pid))
        if cb_tripped and bool(self.config.get("CB_FLATTEN_ON_TRIP", False)):
            # Genuine CB breach: unwind every sub-ledger symmetrically (both legs of each book together).
            intents = [it for pid in self.book.plugin_ids() for it in self.book.zero_plugin_intents(pid)]
            for plugin in self.plugins:
                pid = plugin.plugin_id
                if pid in self.disabled_plugins:
                    continue
                hook = getattr(plugin, "on_cb_flatten", None)
                if callable(hook):
                    try:
                        hook()
                    except Exception:  # noqa: BLE001 - L1 fault domain isolates any plugin failure
                        self._disable(pid)
        self.last_intents = tuple(intents)

        blocked = set(self.frozen_insts) | pending
        wanted_groups: dict[str, set[str]] = {}
        blocked_groups: set[str] = set()
        for it in intents:
            if not it.leg_group_id:
                continue
            gst = self.legs.groups.get(it.leg_group_id)
            if it.inst_id in blocked or (gst is not None and gst.status in ("rolling_back", "aborted")):
                blocked_groups.add(it.leg_group_id)
            elif abs(it.target_contracts - self.book.positions_for(it.plugin_id).get(it.inst_id, 0.0)) > _EPS:
                wanted_groups.setdefault(it.leg_group_id, set()).add(it.inst_id)
        for gid in blocked_groups:
            wanted_groups[gid] = set()

        plans = self.book.compute_net_plan(
            intents,
            snapshot.specs,
            snapshot.mark_px,
            eff_trading_eq(snapshot.balance),
            blocked,
            mode == "REDUCE_ONLY",
            now,
            skip_groups=blocked_groups,
            commit=False,
        )
        orders, admitted = self._admit_leg_groups(plans, wanted_groups)
        # Crossings are booked only now: after REDUCE_ONLY, IMR and leg-group atomicity are final.
        self.book.commit_crossings(admitted)
        orders = [p for p in orders if p.inst_id not in blocked and (mode == "NORMAL" or p.reduce_only)]
        stops = self._collect_stops(intents)

        self._snapshot = snapshot
        self._mode = mode
        self._exch_net = exch_net
        self._plugin_stops = stops
        self._step_fills = {}
        self._live_stops = self._live_exchange_stops(snapshot.exchange_stops)
        stop_dirs = self.stop_synth.synthesize(exch_net, stops, snapshot.mark_px, snapshot.specs, self._live_stops)
        # Stop-freeze self-heal (like "drift"): the exchange stop verified valid and nothing to sync.
        stop_insts = {d.inst_id for d in stop_dirs}
        for inst_id, reasons in list(self.freeze_reasons.items()):
            if "stop" in reasons and inst_id not in self.stop_synth.unverified and inst_id not in stop_insts:
                self.unfreeze(inst_id, "stop")
        return StepDecision(
            orders=tuple(orders),
            stops=tuple(stop_dirs),
            rollbacks=(),
            drift_alerts=tuple(alerts),
            frozen_insts=self.frozen_insts,
            disabled_plugins=self.disabled_plugins,
            global_mode=mode,
            cb_reason=cb_reason,
            adjusted_equity_usd=adjusted,
        )

    def _collect_stops(self, intents: Sequence[Intent]) -> dict[str, list[float]]:
        """Plugin stops, only from lease holders with a non-zero post-arbitration target/position."""
        stops: dict[str, list[float]] = {}
        for it in intents:
            if it.stop_px is None:
                continue
            lease = self.book.lease_for(it.inst_id)
            if lease is not None and lease.plugin_id != it.plugin_id:
                continue
            post = self.book.last_targets.get(it.inst_id, {}).get(it.plugin_id)
            pos = self.book.positions_for(it.plugin_id).get(it.inst_id, 0.0)
            if abs(it.target_contracts) <= _EPS or (abs(post if post is not None else 0.0) <= _EPS
                                                     and abs(pos) <= _EPS):
                continue
            stops.setdefault(it.inst_id, []).append(it.stop_px)
        return stops

    @property
    def plugin_stops(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in self._plugin_stops.items()}

    def _admit_leg_groups(
        self, plans: list[NetOrderPlan], wanted: Mapping[str, set[str]]
    ) -> tuple[list[NetOrderPlan], set[str]]:
        """Leg groups are all-or-nothing: a group trades only if every leg got a plan."""
        planned: dict[str, set[str]] = {}
        for p in plans:
            if p.leg_group_id:
                planned.setdefault(p.leg_group_id, set()).add(p.inst_id)
        admitted: set[str] = set()
        for gid, insts in planned.items():
            if insts == wanted.get(gid, set()):
                self.legs.register(gid, sorted(insts))
                self._group_fills[gid] = {}
                admitted.add(gid)
        return [p for p in plans if p.leg_group_id is None or p.leg_group_id in admitted], admitted

    # -------------------------------------------------------- execution events
    def should_execute(self, plan: NetOrderPlan) -> bool:
        return plan.leg_group_id is None or self.legs.is_open(plan.leg_group_id)

    def register_inflight(self, plan: NetOrderPlan) -> str:
        cl = self._next_id("o")
        self._slot("inflight", {})[cl] = {
            "inst_id": plan.inst_id,
            "side": plan.side,
            "sz": abs(plan.delta_contracts),
            "contributors": dict(plan.contributors),
            "applied": 0.0,
        }
        return cl

    def next_algo_id(self) -> str:
        return self._next_id("a")

    def record_stop_synced(self, directive: StopDirective, algo_id: str = "") -> None:
        """Mirror a successful stop sync into ``_live_stops`` so later same-step syntheses see it."""
        cancelled = set(directive.cancel_algo_ids)
        existing = tuple(s for s in self._live_stops.get(directive.inst_id, ()) if s.algo_id not in cancelled)
        if directive.action == "cancel":
            self._live_stops[directive.inst_id] = existing
            return
        aid = algo_id.strip() or f"local:{directive.inst_id}"
        stop = ExchangeStop(directive.inst_id, aid, directive.side, directive.trigger_px, directive.sz,
                            close_fraction=1.0)
        self._live_stops[directive.inst_id] = (*existing, stop)

    def on_order_result(self, plan: NetOrderPlan, result: OrderResult, now_ts: float) -> list[NetOrderPlan]:
        inflight: dict[str, Any] = self._slot("inflight", {})
        cl = result.cl_ord_id
        sign = 1.0 if plan.side == "buy" else -1.0
        filled = result.filled_sz if _finite(result.filled_sz) and result.filled_sz > 0 else 0.0
        filled = min(filled, abs(plan.delta_contracts))
        factor = 0.0
        if filled > 0.0 and plan.contributors:
            self.book.apply_fill(plan.inst_id, sign * filled, plan.contributors)
            self._step_fills[plan.inst_id] = self._step_fills.get(plan.inst_id, 0.0) + sign * filled
            factor = sign * filled / sum(plan.contributors.values())
        if result.status == "uncertain":
            self.freeze(plan.inst_id, f"uncertain:{cl}")
            rec = inflight.get(cl)
            if rec is not None:
                rec["applied"] = filled
            record_pending_order(
                self.state, "kernel", plan.inst_id, cl, plan.side, "net", "order",
                abs(plan.delta_contracts), now_ts=now_ts,
            )
        else:
            inflight.pop(cl, None)

        rollbacks: list[NetOrderPlan] = []
        snap = self._snapshot
        no_touch = set(self.frozen_insts) | get_frozen_inst_ids(self.state)
        if snap is not None:
            no_touch |= set(snap.pending_insts)
        gid = plan.leg_group_id
        if gid and gid in self.legs.groups:
            gf = self._group_fills.setdefault(gid, {}).setdefault(plan.inst_id, {})
            for pid, c in plan.contributors.items():
                gf[pid] = gf.get(pid, 0.0) + c * factor
            for rb in self.legs.on_result(gid, result):
                contrib = {p: -v for p, v in self._group_fills[gid].get(rb.inst_id, {}).items() if abs(v) > _EPS}
                self._group_fills[gid][rb.inst_id] = {}
                # Frozen / pending legs keep their fills booked: their true position is unknown.
                if not contrib or rb.inst_id in no_touch:
                    continue
                implied_net = self._exch_net.get(rb.inst_id, 0.0) + self._step_fills.get(rb.inst_id, 0.0)
                can_reduce = (implied_net * rb.delta_contracts < -_EPS
                              and abs(rb.delta_contracts) <= abs(implied_net) + _DRIFT_EPS)
                if can_reduce:
                    rollbacks.append(dataclasses.replace(rb, contributors=contrib))
                elif self._mode != "REDUCE_ONLY":
                    # The leg's fill reduced another plugin's larger opposite net: unwinding it re-opens
                    # net exposure, which OKX would reject (51169) as reduceOnly.
                    rollbacks.append(dataclasses.replace(rb, reduce_only=False, contributors=contrib))
            st = self.legs.groups[gid]
            if st.status == "aborted":
                for inst_id in st.inst_ids:
                    self.freeze(inst_id, f"uncertain:{cl}")
        return rollbacks

    def on_order_resolved(self, cl_ord_id: str, total_filled_sz: float) -> None:
        """Late resolution of an uncertain order: book the unseen fill, lift its freeze."""
        rec = self._slot("inflight", {}).pop(cl_ord_id, None)
        if isinstance(rec, dict):
            extra = float(total_filled_sz) - float(rec.get("applied", 0.0))
            contributors = {str(k): float(v) for k, v in (rec.get("contributors") or {}).items()}
            if extra > _EPS and contributors:
                sign = 1.0 if rec.get("side") == "buy" else -1.0
                self.book.apply_fill(str(rec["inst_id"]), sign * extra, contributors)
        tag = f"uncertain:{cl_ord_id}"
        for inst_id in [i for i, r in self.freeze_reasons.items() if tag in r]:
            self.unfreeze(inst_id, tag)

    def drop_unsent(self, known_cl_ord_ids: set[str]) -> None:
        inflight = self._slot("inflight", {})
        for cl in [c for c in inflight if c not in known_cl_ord_ids]:
            del inflight[cl]

    def on_stop_failure(self, inst_id: str) -> None:
        self.freeze(inst_id, "stop")

    def on_stop_success(self, inst_id: str) -> None:
        self.unfreeze(inst_id, "stop")

    @property
    def unverified_stop_insts(self) -> frozenset[str]:
        """Non-flat instruments whose stop could not be verified on the last synthesis."""
        return frozenset(self.stop_synth.unverified)

    def post_trade_stops(self) -> list[StopDirective]:
        """Stops for the position implied by the last snapshot plus this step's fills."""
        return self.post_trade_stops_at(None)

    def post_trade_stops_at(self, mark_px: Mapping[str, float] | None) -> list[StopDirective]:
        """``post_trade_stops`` with ``mark_px`` (e.g. refreshed after a long maker window) overriding
        the snapshot marks when given."""
        snap = self._snapshot
        if snap is None:
            return []
        net = dict(self._exch_net)
        for inst_id, fill in self._step_fills.items():
            net[inst_id] = net.get(inst_id, 0.0) + fill
        marks = mark_px if mark_px is not None else snap.mark_px
        return self.stop_synth.synthesize(net, self._plugin_stops, marks, snap.specs, self._live_stops)

    def _live_exchange_stops(
        self, exchange_stops: Mapping[str, tuple[ExchangeStop, ...]]
    ) -> dict[str, tuple[ExchangeStop, ...]]:
        """Exchange stops minus those queued for cancel retry: they can vanish at any moment."""
        doomed_map = self.state.get("pending_algo_cancels")
        doomed_map = doomed_map if isinstance(doomed_map, dict) else {}
        out: dict[str, tuple[ExchangeStop, ...]] = {}
        for inst_id, stops in exchange_stops.items():
            doomed = doomed_map.get(inst_id)
            doomed_ids = {str(x) for x in doomed} if isinstance(doomed, list) else set()
            out[inst_id] = tuple(s for s in stops if s.algo_id not in doomed_ids)
        return out


class KernelRuntime:
    """IO shell around ``MicroKernel``: lock, account checks, persistence, execution."""

    def __init__(
        self,
        kernel: MicroKernel,
        executor: Any,
        state_path: str,
        lock_path: str,
        expected_flag: str,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.clock = clock or time.time
        self.kernel = kernel
        self.executor = executor
        self.state_path = state_path
        self.lock_path = lock_path
        self.expected_flag = expected_flag
        self.boot_log: list[str] = []
        self._lock: ProcessLock | None = None
        self._booted = False

    def _persist(self) -> None:
        atomic_write_json(self.state_path, self.kernel.to_persisted())

    def _on_resolved(self, ev: dict[str, Any], state: dict[str, Any]) -> bool:
        cl_id = str(ev.get("cl_ord_id") or "")
        total_filled = float(ev.get("total_filled_sz") or 0.0)
        self.kernel.on_order_resolved(cl_id, total_filled)
        rec_wal = getattr(self.executor, "record_wal_resolved", None)
        if callable(rec_wal) and cl_id:
            try:
                rec_wal(cl_id, total_filled)
            except Exception as e:  # noqa: BLE001 - WAL bookkeeping must never block resolution
                print(f"⚠️ [wal resolved record error {cl_id}] {e}")
        return True

    def _sync_ord_seq(self, cl_ord_ids: set[str]) -> None:
        """Bump ``ord_seq`` past every ``<tag>o<n>`` / ``<tag>a<n>`` id seen (state reset, WAL kept)."""
        tag = "".join(ch for ch in str(self.kernel.config.get("CL_ORD_PREFIX", "mk")) if ch.isalnum())[:8]
        pat = re.compile(rf"^{re.escape(tag)}[oa](\d+)$")
        seen = [int(m.group(1)) for cl in cl_ord_ids if (m := pat.match(cl))]
        cur = parse_finite_float(self.kernel.state.get("ord_seq"), 0.0) or 0.0
        if seen and max(seen) > cur:
            self.kernel.state["ord_seq"] = max(seen)

    def close(self) -> None:
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.__exit__(None, None, None)
        self._booted = False

    def boot(self) -> None:
        if self._booted:
            raise RuntimeError("runtime already booted")
        lock = ProcessLock(self.lock_path)
        lock.__enter__()
        self._lock = lock
        self.boot_log.append("lock")
        try:
            ok, msg = self.executor.verify_account_mode(self.expected_flag)
            if not ok:
                raise RuntimeError(f"account mode check failed: {msg}")
            self.boot_log.append("account_mode")

            if os.path.exists(self.state_path):
                with open(self.state_path, encoding="utf-8") as f:
                    self.kernel.restore(json.load(f))
            self.boot_log.append("load_state")

            now = self.clock()
            entries = self.executor.replay_wal(self.kernel.state, now)
            for ev in entries:
                if ev.get("status") in _TERMINAL_WAL:
                    self.kernel.on_order_resolved(str(ev["cl_ord_id"]), float(ev.get("filled_sz") or 0.0))
            pending = self.kernel.state.get("pending_orders") or {}
            known = {str(ev.get("cl_ord_id")) for ev in entries}
            known |= {str(r.get("cl_ord_id")) for r in pending.values() if isinstance(r, dict)}
            self.kernel.drop_unsent(known)
            seen = set(known) | {str(c) for c in getattr(self.executor, "wal_seen_cl_ord_ids", ()) or ()}
            self._sync_ord_seq(seen)
            reconcile_pending_orders(self.executor, self.kernel.state, on_resolved=self._on_resolved, now_ts=now)
            compact = getattr(self.executor, "compact_wal", None)
            if callable(compact):
                still = self.kernel.state.get("pending_orders") or {}
                keep = {str(r.get("cl_ord_id")) for r in still.values() if isinstance(r, dict)}
                keep |= {str(c) for c in self.kernel.state.get("inflight") or {}}
                try:
                    compact(keep)
                except Exception as e:  # noqa: BLE001 - compaction is best-effort housekeeping
                    print(f"⚠️ [wal compaction error] {e}")
            retry_pending_algo_cancels(self.executor, self.kernel.state)
            self._persist()
            self.boot_log.append("recover")
        except BaseException:
            self.close()
            raise
        self._booted = True
        self.boot_log.append("main_loop")

    def _limit_px(self, plan: NetOrderPlan, snapshot: MarketSnapshot) -> float | None:
        if plan.exec_mode == "IMMEDIATE_MARKET":
            return None
        mark = snapshot.mark_px.get(plan.inst_id)
        spec = snapshot.specs.get(plan.inst_id)
        if mark is None or spec is None:
            return None
        half = mark * min(snapshot.spread_bps.get(plan.inst_id, 0.0), 1e4) / 2e4
        tick = spec.tick_sz if spec.tick_sz > 0 else 0.0
        if plan.side == "buy":
            px = mark - half
            return math.floor(px / tick + 1e-9) * tick if tick else px
        px = mark + half
        return math.ceil(px / tick - 1e-9) * tick if tick else px

    def _execute(self, plan: NetOrderPlan, snapshot: MarketSnapshot) -> list[NetOrderPlan]:
        """Send ``plan``; saga rollbacks it triggers are executed immediately and returned."""
        executed: list[NetOrderPlan] = []
        for rb in self._send(plan, snapshot):
            self._send(rb, snapshot)
            executed.append(rb)
        return executed

    def _send(self, plan: NetOrderPlan, snapshot: MarketSnapshot) -> list[NetOrderPlan]:
        cl = self.kernel.register_inflight(plan)
        self._persist()
        mode: ExecMode = plan.exec_mode
        try:
            res: OrderResult = self.executor.execute_order(
                cl,
                plan.inst_id,
                plan.side,
                abs(plan.delta_contracts),
                mode,
                reduce_only=plan.reduce_only,
                limit_px=self._limit_px(plan, snapshot),
                ttl_sec=plan.ttl_sec,
                max_spread_bps=plan.max_spread_bps,
                spread_bps=snapshot.spread_bps.get(plan.inst_id, math.inf),
                now_ts=snapshot.now_ts,
            )
        except Exception as e:  # noqa: BLE001 - unknown executor failure is fail-closed
            res = OrderResult("uncertain", plan.inst_id, plan.side, abs(plan.delta_contracts), 0.0, 0.0, cl,
                              raw_msg=repr(e))
        rollbacks = self.kernel.on_order_result(plan, res, snapshot.now_ts)
        self._persist()
        return rollbacks

    def run_once(self, snapshot: MarketSnapshot) -> StepDecision:
        if not self._booted:
            raise RuntimeError("runtime not booted")
        state = self.kernel.state
        reconcile_pending_orders(self.executor, state, on_resolved=self._on_resolved, now_ts=snapshot.now_ts)
        decision = self.kernel.step(snapshot)
        rollbacks: list[NetOrderPlan] = []
        for plan in decision.orders:
            if self.kernel.should_execute(plan):
                rollbacks.extend(self._execute(plan, snapshot))
        stops = self.kernel.post_trade_stops()
        unverified = self.kernel.unverified_stop_insts
        for directive in stops:
            try:
                cl_algo_id = self.kernel.next_algo_id()
                ok = bool(self.executor.sync_stop_order(directive, cl_algo_id))
                if ok:
                    self.kernel.record_stop_synced(
                        directive, str(getattr(self.executor, "last_synced_algo_id", "") or cl_algo_id))
            except Exception:  # noqa: BLE001 - any stop failure is an L2 freeze
                ok = False
            if ok:
                self.kernel.on_stop_success(directive.inst_id)
            elif directive.action != "cancel":
                self.kernel.on_stop_failure(directive.inst_id)
        # A position whose stop cannot be checked (no valid mark) stays / becomes stop-frozen.
        for inst_id in unverified:
            self.kernel.on_stop_failure(inst_id)
        # Instruments needing no stop action (flat, or already protected) clear a stale stop freeze.
        synced = {d.inst_id for d in stops}
        for inst_id in self.kernel.frozen_insts - synced - unverified:
            self.kernel.on_stop_success(inst_id)
        for inst_id, ids in self.executor.pop_failed_algo_cancels().items():
            record_failed_algo_cancels(state, inst_id, ids)
        # After stop sync: the snapshot this step used may still list stops pending cancel.
        retry_pending_algo_cancels(self.executor, state)
        self._persist()
        return dataclasses.replace(
            decision,
            stops=tuple(stops),
            rollbacks=tuple(rollbacks),
            frozen_insts=self.kernel.frozen_insts,
            disabled_plugins=self.kernel.disabled_plugins,
        )
