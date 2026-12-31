"""All-instrument virtual sub-ledger: intent netting, leases, IMR arbitration, drift.

Every plugin owns a virtual position per instrument; the exchange only ever sees
the net of all sub-ledgers (OKX ``net_mode``). Standard library only.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

PluginKind = Literal["portfolio", "event"]
RiskTier = Literal[1, 2, 3]
ExecMode = Literal["SMART_MAKER", "IMMEDIATE_MARKET", "LIMIT_TTL"]

TIER_IMR_CAPS: dict[RiskTier, float] = {1: 0.65, 2: 0.70, 3: 0.85}

_TIERS: tuple[RiskTier, ...] = (1, 2, 3)
_MODE_URGENCY: dict[ExecMode, int] = {"SMART_MAKER": 0, "LIMIT_TTL": 1, "IMMEDIATE_MARKET": 2}
_EPS = 1e-12


@dataclass(frozen=True)
class InstSpec:
    inst_id: str
    ct_val: float
    lot_sz: float
    min_sz: float
    tick_sz: float
    leverage: float = 5.0


@dataclass(frozen=True)
class Intent:
    plugin_id: str
    kind: PluginKind
    tier: RiskTier
    inst_id: str
    target_contracts: float
    stop_px: float | None = None
    exec_mode: ExecMode = "SMART_MAKER"
    exclusive_oco: bool = False
    leg_group_id: str | None = None
    ttl_sec: float = 0.0
    max_spread_bps: float = 25.0


@dataclass(frozen=True)
class ExclusiveLease:
    plugin_id: str
    inst_id: str
    granted_ts: float
    expires_ts: float | None = None


@dataclass(frozen=True)
class NetOrderPlan:
    inst_id: str
    delta_contracts: float
    side: Literal["buy", "sell"]
    reduce_only: bool
    exec_mode: ExecMode
    leg_group_id: str | None
    contributors: dict[str, float]
    ttl_sec: float = 0.0
    max_spread_bps: float = 25.0


@dataclass(frozen=True)
class DriftAlert:
    inst_id: str
    ledger_contracts: float
    exchange_contracts: float
    action: Literal["shrink", "freeze"]
    reason: str


@dataclass
class _Work:
    """Per-(instrument, leg group) planning scratch.

    Leg-group intents never share a unit with unrelated plugins, so a saga
    rollback can only ever unwind the group's own contributors.
    """

    inst_id: str
    group_id: str | None
    spec: InstSpec
    px: float
    reduce: dict[str, float]
    increase: dict[str, float]
    tiers: dict[str, RiskTier]
    intents: list[Intent]


@dataclass(frozen=True)
class _Crossing:
    inst_id: str
    group_id: str | None
    deltas: dict[str, float]


def _finite(val: float) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _round_to_lot(amount: float, lot_sz: float) -> float:
    """Round a non-negative size down to a lot multiple (tolerant of FP noise)."""
    if lot_sz <= 0.0:
        return amount
    return math.floor(amount / lot_sz + 1e-9) * lot_sz


class NettingBook:
    """Virtual per-plugin sub-ledgers netted into a single exchange position."""

    def __init__(self, leverage: float = 5.0, tier_caps: Mapping[RiskTier, float] | None = None) -> None:
        if not _finite(leverage) or leverage <= 0.0:
            raise ValueError(f"leverage must be positive and finite: {leverage!r}")
        self.leverage = float(leverage)
        self.tier_caps: dict[RiskTier, float] = dict(TIER_IMR_CAPS)
        if tier_caps is not None:
            self.tier_caps.update(tier_caps)
        self._ledger: dict[str, dict[str, float]] = {}
        self._leases: dict[str, ExclusiveLease] = {}
        self._dust: set[str] = set()
        self._staged: list[_Crossing] = []
        # Post-arbitration target per instrument per plugin from the last plan.
        self.last_targets: dict[str, dict[str, float]] = {}
        # Sub-ledgers rescaled by the last ``reconcile_drift`` shrink: plugin -> inst -> new pos.
        self.last_shrunk: dict[str, dict[str, float]] = {}
        # Transient last valid mark per instrument (never persisted): IMR fail-closed fallback.
        self._last_mark_px: dict[str, float] = {}

    # ------------------------------------------------------------------ queries
    def positions_for(self, plugin_id: str) -> dict[str, float]:
        return dict(self._ledger.get(plugin_id, {}))

    def net_position(self, inst_id: str) -> float:
        return sum(book.get(inst_id, 0.0) for book in self._ledger.values())

    def all_inst_ids(self) -> set[str]:
        return {inst for book in self._ledger.values() for inst in book}

    def plugin_ids(self) -> list[str]:
        return sorted(self._ledger)

    @property
    def dust_insts(self) -> frozenset[str]:
        return frozenset(self._dust)

    def lease_for(self, inst_id: str) -> ExclusiveLease | None:
        return self._leases.get(inst_id)

    def _pos(self, plugin_id: str, inst_id: str) -> float:
        return self._ledger.get(plugin_id, {}).get(inst_id, 0.0)

    def _add(self, plugin_id: str, inst_id: str, delta: float) -> None:
        book = self._ledger.setdefault(plugin_id, {})
        val = book.get(inst_id, 0.0) + delta
        if abs(val) <= _EPS:
            book.pop(inst_id, None)
        else:
            book[inst_id] = val
        if not book:
            self._ledger.pop(plugin_id, None)

    # ------------------------------------------------------------------- leases
    def acquire_lease(self, plugin_id: str, inst_id: str, now_ts: float, ttl_sec: float | None = None) -> bool:
        cur = self._leases.get(inst_id)
        held = cur is not None and cur.plugin_id != plugin_id
        if held and cur is not None and (cur.expires_ts is None or now_ts < cur.expires_ts):
            return False
        if cur is not None and cur.plugin_id == plugin_id:
            return True
        expires = now_ts + ttl_sec if ttl_sec is not None and ttl_sec > 0.0 else None
        self._leases[inst_id] = ExclusiveLease(plugin_id, inst_id, now_ts, expires)
        return True

    def release_lease(self, plugin_id: str, inst_id: str) -> None:
        cur = self._leases.get(inst_id)
        if cur is not None and cur.plugin_id == plugin_id:
            del self._leases[inst_id]

    def release_all_leases(self, plugin_id: str) -> None:
        for inst_id in [i for i, lease in self._leases.items() if lease.plugin_id == plugin_id]:
            del self._leases[inst_id]

    def _refresh_leases(self, intents: Sequence[Intent], now_ts: float) -> None:
        wanting = {(it.plugin_id, it.inst_id) for it in intents if abs(it.target_contracts) > _EPS}
        for inst_id, lease in list(self._leases.items()):
            expired = lease.expires_ts is not None and now_ts >= lease.expires_ts
            flat = abs(self._pos(lease.plugin_id, inst_id)) <= _EPS and (lease.plugin_id, inst_id) not in wanting
            if expired or flat:
                del self._leases[inst_id]
        for it in intents:
            if it.exclusive_oco and abs(it.target_contracts) > _EPS:
                self.acquire_lease(it.plugin_id, it.inst_id, now_ts, it.ttl_sec if it.ttl_sec > 0.0 else None)

    # -------------------------------------------------------------------- drift
    def reconcile_drift(
        self, exchange_net: Mapping[str, float], frozen_insts: set[str], eps: float = 1e-9
    ) -> list[DriftAlert]:
        alerts: list[DriftAlert] = []
        self.last_shrunk = {}
        for inst_id in sorted(self.all_inst_ids() | set(exchange_net)):
            if inst_id in frozen_insts:
                continue
            book = self.net_position(inst_id)
            exch = float(exchange_net.get(inst_id, 0.0))
            if abs(exch - book) <= eps:
                continue
            if abs(book) > eps and exch * book >= 0.0 and abs(exch) < abs(book):
                holders = {pid: pos for pid in list(self._ledger) if (pos := self._pos(pid, inst_id))}
                same = {pid: pos for pid, pos in holders.items() if pos * book > _EPS}
                if len(same) == len(holders):
                    # Every holder shares the net sign: plain proportional rescale (bit-exact legacy path).
                    factor = exch / book
                    for pid, pos in holders.items():
                        self._add(pid, inst_id, pos * factor - pos)
                else:
                    # Opposite-sign hedges stay untouched; only same-sign contributors absorb the shrink.
                    delta = exch - book
                    same_sum = sum(same.values())
                    for pid, pos in same.items():
                        self._add(pid, inst_id, delta * (pos / same_sum))
                for pid in same:
                    self.last_shrunk.setdefault(pid, {})[inst_id] = self._pos(pid, inst_id)
                alerts.append(DriftAlert(inst_id, book, exch, "shrink", f"exchange {exch} < ledger {book}"))
            else:
                if abs(book) <= eps:
                    reason = f"ledger flat but exchange {exch}"
                elif exch * book < 0.0:
                    reason = f"sign mismatch ledger {book} exchange {exch}"
                else:
                    reason = f"exchange {exch} exceeds ledger {book}"
                alerts.append(DriftAlert(inst_id, book, exch, "freeze", reason))
        return alerts

    # ----------------------------------------------------------------- planning
    def _lease_suppressed(self, plugin_id: str, inst_id: str) -> bool:
        lease = self._leases.get(inst_id)
        return lease is not None and lease.plugin_id != plugin_id

    @staticmethod
    def _split(pos: float, tgt: float) -> tuple[float, float]:
        """``(reducing, increasing)`` parts of moving one sub-ledger from ``pos`` to ``tgt``."""
        if tgt * pos >= 0.0 and abs(tgt) <= abs(pos):
            return tgt - pos, 0.0
        if tgt * pos >= 0.0:
            return 0.0, tgt - pos
        return -pos, tgt

    def compute_net_plan(
        self,
        intents: Sequence[Intent],
        specs: Mapping[str, InstSpec],
        mark_px: Mapping[str, float],
        equity_usd: float,
        frozen_insts: set[str],
        reduce_only_global: bool,
        now_ts: float,
        *,
        skip_groups: Collection[str] = (),
        commit: bool = True,
    ) -> list[NetOrderPlan]:
        """Net all sub-ledger targets into exchange orders.

        Internal crossings are staged, never booked here, until every gate
        (REDUCE_ONLY, tier IMR caps, lease suppression) has been applied. With
        ``commit=False`` the caller books them via :meth:`commit_crossings`
        once leg-group atomicity is known.
        """
        for it in intents:
            if not _finite(it.target_contracts):
                raise ValueError(f"non-finite target from {it.plugin_id} on {it.inst_id}")
        self._refresh_leases(intents, now_ts)
        for m_inst, m_px in mark_px.items():
            if _finite(m_px) and m_px > 0.0:
                self._last_mark_px[m_inst] = float(m_px)
        self._staged = []
        self.last_targets = {}

        # Lease non-holders are forced flat even if they emitted nothing this step.
        all_intents = list(intents)
        stated = {(it.plugin_id, it.inst_id) for it in intents}
        for inst_id, lease in sorted(self._leases.items()):
            for pid in sorted(self._ledger):
                if pid != lease.plugin_id and (pid, inst_id) not in stated and abs(self._pos(pid, inst_id)) > _EPS:
                    all_intents.append(Intent(pid, "portfolio", 1, inst_id, 0.0, exec_mode="IMMEDIATE_MARKET"))

        targets: dict[str, dict[str, float]] = {}
        groups: dict[tuple[str, str], str | None] = {}
        tiers: dict[tuple[str, str], RiskTier] = {}
        by_key: dict[tuple[str, str], list[Intent]] = {}
        for it in all_intents:
            suppressed = self._lease_suppressed(it.plugin_id, it.inst_id)
            tgt = 0.0 if suppressed else it.target_contracts
            slot = targets.setdefault(it.inst_id, {})
            slot[it.plugin_id] = slot.get(it.plugin_id, 0.0) + tgt
            key = (it.inst_id, it.plugin_id)
            if suppressed:
                # A forced lease-eviction flatten is never part of a leg group: leg-group admission
                # must not be able to drop it.
                groups[key] = None
            elif groups.get(key) is None:
                groups[key] = it.leg_group_id or None
            tiers.setdefault(key, it.tier)
            by_key.setdefault(key, []).append(it)

        units: dict[tuple[str, str], _Work] = {}
        for inst_id in sorted(targets):
            spec = specs.get(inst_id)
            px = mark_px.get(inst_id)
            if inst_id in frozen_insts or spec is None or px is None or not _finite(px) or px <= 0.0:
                continue
            for pid, tgt in sorted(targets[inst_id].items()):
                gid = groups[(inst_id, pid)]
                if gid is not None and gid in skip_groups:
                    continue
                pos = self._pos(pid, inst_id)
                red, inc = self._split(pos, tgt)
                if reduce_only_global:
                    inc = 0.0
                ukey = (inst_id, gid or "")
                w = units.get(ukey)
                if w is None:
                    w = units[ukey] = _Work(inst_id, gid, spec, float(px), {}, {}, {}, [])
                w.reduce[pid] = red
                w.increase[pid] = inc
                w.tiers[pid] = tiers[(inst_id, pid)]
                w.intents.extend(by_key[(inst_id, pid)])

        work = [units[k] for k in sorted(units, key=lambda k: (k[0], k[1] != "", k[1]))]
        scale = self._arbitrate_imr(work, specs, mark_px, equity_usd)

        plans: list[NetOrderPlan] = []
        running: dict[str, float] = {}
        dust_now: set[str] = set()
        for w in work:
            eff: dict[str, float] = {}
            for pid in w.reduce:
                eff[pid] = w.reduce[pid] + w.increase[pid] * scale.get((w.inst_id, pid), 0.0)
                self.last_targets.setdefault(w.inst_id, {})[pid] = self._pos(pid, w.inst_id) + eff[pid]
            deltas = {p: d for p, d in eff.items() if abs(d) > _EPS}
            if not deltas:
                continue
            base_net = self.net_position(w.inst_id)
            cur = running.setdefault(w.inst_id, base_net)
            total = sum(deltas.values())
            if abs(total) <= _EPS:
                self._staged.append(_Crossing(w.inst_id, w.group_id, dict(deltas)))
                continue
            sgn = 1.0 if total > 0 else -1.0
            same = {p: d for p, d in deltas.items() if d * sgn > 0}
            opposite = {p: d for p, d in deltas.items() if d * sgn < 0}
            same_sum = sum(same.values())
            crossed = -sum(opposite.values())
            staged = dict(opposite)
            for pid, d in same.items():
                staged[pid] = d * crossed / same_sum
            if any(abs(v) > _EPS for v in staged.values()):
                self._staged.append(_Crossing(w.inst_id, w.group_id, staged))

            reduce_amt = min(abs(total), abs(cur)) if cur * sgn < 0 else 0.0
            if reduce_only_global:
                reduce_amt = min(reduce_amt, abs(base_net)) if base_net * sgn < 0 else 0.0
            exec_amt = reduce_amt if reduce_only_global else abs(total)
            residual = {pid: (d - staged[pid]) * exec_amt / abs(total) for pid, d in same.items()}
            if exec_amt <= _EPS:
                continue
            qty = _round_to_lot(exec_amt, w.spec.lot_sz)
            min_sz = w.spec.min_sz * (1.0 - 1e-9)  # tolerate FP residue from proportional splits
            if exec_amt < min_sz or qty <= _EPS or qty < min_sz:
                dust_now.add(w.inst_id)
                continue
            ratio = qty / exec_amt
            contributors = {pid: v * ratio for pid, v in residual.items() if abs(v * ratio) > _EPS}
            delta = sgn * qty
            # Reduce-only only if it reduces both the running net and the confirmed pre-step
            # net: an unconfirmed increase in another unit must never imply reduceOnly here.
            reduce_only = (cur * delta < 0 and qty <= abs(cur) + _EPS) and (
                base_net * delta < 0 and qty <= abs(base_net) + _EPS
            )
            running[w.inst_id] = cur + delta
            contributing = [it for it in w.intents if it.plugin_id in contributors]
            mode: ExecMode = max((it.exec_mode for it in contributing), key=lambda m: _MODE_URGENCY[m])
            plans.append(
                NetOrderPlan(
                    inst_id=w.inst_id,
                    delta_contracts=delta,
                    side="buy" if delta > 0 else "sell",
                    reduce_only=reduce_only,
                    exec_mode=mode,
                    leg_group_id=w.group_id,
                    contributors=contributors,
                    ttl_sec=max(it.ttl_sec for it in contributing),
                    max_spread_bps=min(it.max_spread_bps for it in contributing),
                )
            )
        for inst_id in {w.inst_id for w in work}:
            if inst_id in dust_now:
                self._dust.add(inst_id)
            else:
                self._dust.discard(inst_id)
        if commit:
            self.commit_crossings(None)
        return plans

    def commit_crossings(self, admitted_groups: Collection[str] | None) -> None:
        """Book staged internal crossings; leg-group ones only if the group was admitted.

        ``None`` admits every group.
        """
        staged, self._staged = self._staged, []
        for c in staged:
            if c.group_id is not None and admitted_groups is not None and c.group_id not in admitted_groups:
                continue
            for pid, d in c.deltas.items():
                self._add(pid, c.inst_id, d)

    def _arbitrate_imr(
        self,
        work: Sequence[_Work],
        specs: Mapping[str, InstSpec],
        mark_px: Mapping[str, float],
        equity_usd: float,
    ) -> dict[tuple[str, str], float]:
        """Scale factor per ``(inst_id, plugin_id)`` sub-ledger increase, allocated tier by tier.

        Demand is the gross per-plugin increase, so an increase can never ride
        on another plugin's reduction (internal crossing) past a breached cap.
        """
        post_reduce: dict[str, float] = {}
        for w in work:
            base = post_reduce.setdefault(w.inst_id, self.net_position(w.inst_id))
            post_reduce[w.inst_id] = base + sum(w.reduce.values())
        used = 0.0
        for inst_id in self.all_inst_ids() | set(post_reduce):
            spec = specs.get(inst_id)
            px = mark_px.get(inst_id)
            if px is None or not _finite(px) or px <= 0.0:
                # Fail closed: a held instrument without a live mark still consumes margin.
                px = self._last_mark_px.get(inst_id)
            if spec is None or px is None or not _finite(px):
                continue
            pos = post_reduce.get(inst_id, self.net_position(inst_id))
            used += abs(pos) * spec.ct_val * px / self.leverage

        demand: dict[RiskTier, dict[tuple[str, str], float]] = {t: {} for t in _TIERS}
        for w in work:
            for pid, inc in w.increase.items():
                if abs(inc) <= _EPS:
                    continue
                usd = abs(inc) * w.spec.ct_val * w.px / self.leverage
                demand[w.tiers.get(pid, 3)][(w.inst_id, pid)] = usd

        scale: dict[tuple[str, str], float] = {}
        ok_equity = _finite(equity_usd) and equity_usd > 0.0
        for tier in _TIERS:
            add = sum(demand[tier].values())
            if add <= 0.0:
                continue
            room = max(0.0, self.tier_caps[tier] * equity_usd - used) if ok_equity else 0.0
            factor = 1.0 if add <= room else room / add
            for key in demand[tier]:
                scale[key] = factor
            used += add * factor
        return scale

    # -------------------------------------------------------------------- fills
    def apply_fill(self, inst_id: str, signed_fill: float, contributors: Mapping[str, float]) -> None:
        if not _finite(signed_fill):
            raise ValueError(f"non-finite fill {signed_fill!r}")
        if abs(signed_fill) <= _EPS:
            return
        total = sum(contributors.values())
        if abs(total) <= _EPS:
            raise ValueError(f"fill on {inst_id} has no attributable contributors")
        factor = signed_fill / total
        for pid, c in contributors.items():
            self._add(pid, inst_id, c * factor)

    def zero_plugin_intents(self, plugin_id: str) -> list[Intent]:
        return [
            Intent(plugin_id, "portfolio", 1, inst_id, 0.0, exec_mode="IMMEDIATE_MARKET")
            for inst_id, pos in sorted(self._ledger.get(plugin_id, {}).items())
            if abs(pos) > _EPS
        ]

    # -------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "leverage": self.leverage,
            "tier_caps": {str(k): v for k, v in self.tier_caps.items()},
            "ledger": {pid: dict(book) for pid, book in self._ledger.items()},
            "leases": [asdict(lease) for lease in self._leases.values()],
            "dust": sorted(self._dust),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NettingBook":
        caps_raw = data.get("tier_caps") or {}
        caps: dict[RiskTier, float] = {}
        for tier in _TIERS:
            if str(tier) in caps_raw:
                caps[tier] = float(caps_raw[str(tier)])
        book = cls(leverage=float(data.get("leverage", 5.0)), tier_caps=caps)
        for pid, positions in (data.get("ledger") or {}).items():
            for inst_id, pos in positions.items():
                book._add(str(pid), str(inst_id), float(pos))
        for raw in data.get("leases") or []:
            exp = raw.get("expires_ts")
            lease = ExclusiveLease(
                str(raw["plugin_id"]),
                str(raw["inst_id"]),
                float(raw["granted_ts"]),
                None if exp is None else float(exp),
            )
            book._leases[lease.inst_id] = lease
        book._dust = {str(x) for x in data.get("dust") or []}
        return book
