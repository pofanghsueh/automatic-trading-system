"""Synthetic two-moving-average crossover showing the ``StrategyPlugin`` protocol.

A teaching example only: the windows are arbitrary, the prices are a sine wave, and nothing here
is a trading recommendation. Run with ``python -m examples.demo_ma_cross``.
"""

import math
from collections import deque
from collections.abc import Mapping, Sequence

from core.kernel import MarketSnapshot, MicroKernel
from core.netting_book import InstSpec, Intent, NettingBook, PluginKind, RiskTier
from core.types import BalanceSnapshot, OrderResult, PositionLeg

INST = "DEMO-USDT-SWAP"
SPEC = InstSpec(INST, ct_val=1.0, lot_sz=1.0, min_sz=1.0, tick_sz=0.01)


class MaCrossPlugin:
    """Long ``contracts`` while the fast mean is above the slow mean, short while below."""

    def __init__(self, inst_id: str, fast: int = 3, slow: int = 8, contracts: float = 1.0) -> None:
        if not 0 < fast < slow:
            raise ValueError(f"need 0 < fast < slow, got fast={fast} slow={slow}")
        self.plugin_id = "demo_ma_cross"
        self.kind: PluginKind = "portfolio"
        self.tier: RiskTier = 1
        self.inst_id = inst_id
        self.fast = fast
        self.contracts = contracts
        self._px: deque[float] = deque(maxlen=slow)

    def on_snapshot(self, snapshot: MarketSnapshot, current_pos: Mapping[str, float]) -> Sequence[Intent]:
        px = snapshot.mark_px.get(self.inst_id)
        if px is None:
            return []  # no intent: the kernel leaves the current position untouched
        self._px.append(px)
        if len(self._px) < (self._px.maxlen or 0):
            return []  # warming up
        window = list(self._px)
        gap = sum(window[-self.fast:]) / self.fast - sum(window) / len(window)
        if gap == 0.0:
            return []
        return [Intent(self.plugin_id, self.kind, self.tier, self.inst_id, math.copysign(self.contracts, gap))]


def synthetic_prices(n: int, period: int = 40) -> list[float]:
    """Noise-free sine wave around 100."""
    return [100.0 + 5.0 * math.sin(2.0 * math.pi * i / period) for i in range(n)]


def run_demo(prices: Sequence[float], plugin: MaCrossPlugin | None = None) -> list[float]:
    """Drive ``MicroKernel`` over ``prices`` with perfect simulated fills; net position after each step."""
    kernel = MicroKernel(NettingBook(), [plugin or MaCrossPlugin(INST)], {}, {})
    balance = BalanceSnapshot(10_000.0, 10_000.0, 10_000.0, 0.0, 10_000.0, True)
    net = 0.0
    path: list[float] = []
    for i, px in enumerate(prices):
        now = 60.0 * i
        legs = {INST: PositionLeg(INST, "long" if net > 0 else "short", "net", abs(net), px, 0.0)} if net else {}
        decision = kernel.step(MarketSnapshot(now, balance, legs, {INST: SPEC}, {INST: px}, {INST: 1.0}, {},
                                              frozenset()))
        for plan in decision.orders:
            sz = abs(plan.delta_contracts)
            kernel.on_order_result(
                plan, OrderResult("filled", plan.inst_id, plan.side, sz, sz, px, kernel.register_inflight(plan)), now)
            net += plan.delta_contracts
        path.append(net)
    return path


if __name__ == "__main__":
    demo_prices = synthetic_prices(120)
    previous = 0.0
    for step, position in enumerate(run_demo(demo_prices)):
        if position != previous:
            print(f"step {step:3d}  px {demo_prices[step]:7.2f}  net {previous:+.0f} -> {position:+.0f}")
        previous = position
