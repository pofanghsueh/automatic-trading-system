"""Core value types shared across OMS components."""

import math
from dataclasses import dataclass
from typing import Any, Literal

OrderStatus = Literal["filled", "partial", "live", "canceled", "rejected", "uncertain"]


def parse_finite_float(val: Any, default: float | None = None) -> float | None:
    """Parse ``val`` as a finite float; return ``default`` for anything else."""
    if val is None or isinstance(val, bool) or (isinstance(val, str) and val == ""):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


@dataclass(frozen=True)
class BalanceSnapshot:
    avail_margin: float
    avail_transfer: float
    trading_eq: float
    used_margin: float
    total_eq: float
    ok: bool


@dataclass(frozen=True)
class PositionLeg:
    inst_id: str
    side: Literal["long", "short"]
    pos_side: Literal["net", "long", "short"]
    contracts: float
    avg_px: float
    upl: float


@dataclass(frozen=True)
class OrderResult:
    status: OrderStatus
    inst_id: str
    side: Literal["buy", "sell"]
    requested_sz: float
    filled_sz: float
    avg_px: float
    cl_ord_id: str
    ord_id: str = ""
    raw_code: str = ""
    raw_msg: str = ""
