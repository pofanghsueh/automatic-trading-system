import math

import pytest

from core.netting_book import TIER_IMR_CAPS, InstSpec, Intent, NettingBook

BTC = "BTC-USDT-SWAP"
ETH = "ETH-USDT-SWAP"
SPECS = {
    BTC: InstSpec(BTC, ct_val=0.01, lot_sz=0.01, min_sz=0.01, tick_sz=0.1),
    ETH: InstSpec(ETH, ct_val=0.1, lot_sz=1.0, min_sz=1.0, tick_sz=0.01),
}
MARK = {BTC: 50_000.0, ETH: 2_000.0}


def plan(book: NettingBook, intents: list[Intent], equity: float = 1e9, frozen: set[str] | None = None,
         reduce_only: bool = False, now: float = 0.0) -> dict[str, float]:
    plans = book.compute_net_plan(intents, SPECS, MARK, equity, frozen or set(), reduce_only, now)
    return {p.inst_id: p.delta_contracts for p in plans}


def fill_all(book: NettingBook, intents: list[Intent]) -> None:
    for p in book.compute_net_plan(intents, SPECS, MARK, 1e9, set(), False, 0.0):
        book.apply_fill(p.inst_id, p.delta_contracts, p.contributors)


def test_tier_caps_constant() -> None:
    assert TIER_IMR_CAPS == {1: 0.65, 2: 0.70, 3: 0.85}


def test_aggregation_and_fill_attribution() -> None:
    book = NettingBook()
    intents = [Intent("a", "portfolio", 1, BTC, 3.0), Intent("b", "event", 2, BTC, -1.0)]
    plans = book.compute_net_plan(intents, SPECS, MARK, 1e9, set(), False, 0.0)
    assert len(plans) == 1 and plans[0].delta_contracts == pytest.approx(2.0)
    assert plans[0].side == "buy" and not plans[0].reduce_only
    # internal crossing already moved 1 contract from a to b
    assert book.net_position(BTC) == pytest.approx(0.0)
    book.apply_fill(BTC, 2.0, plans[0].contributors)
    assert book.positions_for("a")[BTC] == pytest.approx(3.0)
    assert book.positions_for("b")[BTC] == pytest.approx(-1.0)
    assert book.net_position(BTC) == pytest.approx(2.0)


def test_partial_fill_proportional() -> None:
    book = NettingBook()
    plans = book.compute_net_plan(
        [Intent("a", "portfolio", 1, BTC, 3.0), Intent("b", "portfolio", 1, BTC, 1.0)],
        SPECS, MARK, 1e9, set(), False, 0.0,
    )
    book.apply_fill(BTC, 2.0, plans[0].contributors)
    assert book.positions_for("a")[BTC] == pytest.approx(1.5)
    assert book.positions_for("b")[BTC] == pytest.approx(0.5)


def test_exclusive_oco_suppresses_non_owner_without_preemption() -> None:
    book = NettingBook()
    first = [Intent("ev", "event", 2, BTC, 1.0, exclusive_oco=True), Intent("pf", "portfolio", 1, BTC, 5.0)]
    assert plan(book, first) == {BTC: pytest.approx(1.0)}
    lease = book.lease_for(BTC)
    assert lease is not None and lease.plugin_id == "ev"
    # another exclusive plugin cannot preempt
    assert not book.acquire_lease("other", BTC, 1.0)
    second = [Intent("other", "event", 1, BTC, -4.0, exclusive_oco=True), Intent("ev", "event", 2, BTC, 1.0)]
    out = book.compute_net_plan(second, SPECS, MARK, 1e9, set(), False, 1.0)
    assert out[0].contributors == {"ev": pytest.approx(1.0)}
    lease2 = book.lease_for(BTC)
    assert lease2 is not None and lease2.plugin_id == "ev"


def test_lease_auto_release_when_flat_and_on_expiry() -> None:
    book = NettingBook()
    book.compute_net_plan([Intent("ev", "event", 2, BTC, 1.0, exclusive_oco=True)], SPECS, MARK, 1e9, set(), False, 0.0)
    assert book.lease_for(BTC) is not None
    book.compute_net_plan([Intent("ev", "event", 2, BTC, 0.0)], SPECS, MARK, 1e9, set(), False, 1.0)
    assert book.lease_for(BTC) is None
    assert book.acquire_lease("ev", ETH, 0.0, ttl_sec=10.0)
    assert not book.acquire_lease("x", ETH, 5.0)
    assert book.acquire_lease("x", ETH, 10.0)
    book.compute_net_plan([], SPECS, MARK, 1e9, set(), False, 11.0)
    assert book.lease_for(ETH) is None  # x is flat with no intent


def test_imr_tier_order_and_proportional_scaling() -> None:
    book = NettingBook(leverage=5.0)
    equity = 10_000.0
    # 1 BTC contract = 0.01 * 50k / 5 = 100 USD IMR
    intents = [
        Intent("t1", "portfolio", 1, BTC, 100.0),   # wants 10_000 USD IMR -> capped 6_500
        Intent("t2", "portfolio", 2, ETH, 10.0),    # 10*0.1*2000/5 = 400 USD -> room 7000-6500 = 500 OK
        Intent("t3", "portfolio", 3, ETH, 0.0),
    ]
    plans = {p.inst_id: p for p in book.compute_net_plan(intents, SPECS, MARK, equity, set(), False, 0.0)}
    assert plans[BTC].delta_contracts == pytest.approx(65.0)
    assert plans[ETH].delta_contracts == pytest.approx(10.0)
    for p in plans.values():
        book.apply_fill(p.inst_id, p.delta_contracts, p.contributors)
    imr = (65 * 0.01 * 50_000 + 10 * 0.1 * 2_000) / 5 / equity
    assert imr == pytest.approx(0.69)
    # tier 3 has room to 85%: 0.16*10000 = 1600 USD = 16 BTC contracts
    out = plan(book, [Intent("t3b", "event", 3, BTC, 100.0)], equity=equity)
    assert out[BTC] == pytest.approx(16.0)


def test_imr_scales_within_tier_and_reduction_bypasses() -> None:
    book = NettingBook()
    equity = 1_000.0  # tier1 cap 650 USD = 6.5 BTC contracts
    plans = book.compute_net_plan(
        [Intent("a", "portfolio", 1, BTC, 10.0), Intent("b", "portfolio", 1, BTC, 10.0)],
        SPECS, MARK, equity, set(), False, 0.0,
    )
    assert plans[0].delta_contracts == pytest.approx(6.5)
    assert plans[0].contributors == {"a": pytest.approx(3.25), "b": pytest.approx(3.25)}
    book.apply_fill(BTC, 6.5, plans[0].contributors)
    # equity collapses: reductions still go through
    out = plan(book, [Intent("a", "portfolio", 1, BTC, 0.0)], equity=1.0)
    assert out[BTC] == pytest.approx(-3.25)
    assert plan(book, [Intent("a", "portfolio", 1, BTC, 50.0)], equity=0.0) == {}


def test_reduce_only_global_blocks_increase_and_flip() -> None:
    book = NettingBook()
    fill_all(book, [Intent("a", "portfolio", 1, BTC, 2.0)])
    assert plan(book, [Intent("a", "portfolio", 1, BTC, 5.0)], reduce_only=True) == {}
    out = book.compute_net_plan([Intent("a", "portfolio", 1, BTC, -5.0)], SPECS, MARK, 1e9, set(), True, 0.0)
    assert out[0].delta_contracts == pytest.approx(-2.0) and out[0].reduce_only


def test_frozen_inst_gets_no_plan() -> None:
    book = NettingBook()
    assert plan(book, [Intent("a", "portfolio", 1, BTC, 2.0)], frozen={BTC}) == {}


def test_dust_lock() -> None:
    book = NettingBook()
    fill_all(book, [Intent("a", "portfolio", 1, ETH, 2.0)])
    assert plan(book, [Intent("a", "portfolio", 1, ETH, 2.4)]) == {}
    assert ETH in book.dust_insts
    assert plan(book, [Intent("a", "portfolio", 1, ETH, 3.0)]) == {ETH: pytest.approx(1.0)}
    assert ETH not in book.dust_insts


def test_drift_shrink_and_freeze() -> None:
    book = NettingBook()
    fill_all(book, [Intent("a", "portfolio", 1, BTC, 3.0), Intent("b", "portfolio", 2, BTC, 1.0)])
    alerts = book.reconcile_drift({BTC: 2.0}, set())
    assert [a.action for a in alerts] == ["shrink"]
    assert book.positions_for("a")[BTC] == pytest.approx(1.5)
    assert book.positions_for("b")[BTC] == pytest.approx(0.5)
    for exch in (3.0, -1.0):
        alerts = book.reconcile_drift({BTC: exch}, set())
        assert alerts[0].action == "freeze"
        assert book.net_position(BTC) == pytest.approx(2.0)
    eth = book.reconcile_drift({BTC: 2.0, ETH: 1.0}, set())
    assert [(a.inst_id, a.action) for a in eth] == [(ETH, "freeze")]
    assert book.reconcile_drift({BTC: 5.0}, {BTC}) == []
    assert book.reconcile_drift({BTC: 0.0}, set())[0].action == "shrink"
    assert book.net_position(BTC) == 0.0


def test_zero_plugin_intents_and_roundtrip() -> None:
    book = NettingBook()
    fill_all(book, [Intent("a", "portfolio", 1, BTC, 3.0), Intent("a", "portfolio", 1, ETH, -2.0)])
    book.acquire_lease("a", BTC, 0.0, 30.0)
    zs = book.zero_plugin_intents("a")
    assert {z.inst_id for z in zs} == {BTC, ETH}
    assert all(z.target_contracts == 0.0 and z.exec_mode == "IMMEDIATE_MARKET" for z in zs)
    clone = NettingBook.from_dict(book.to_dict())
    assert clone.to_dict() == book.to_dict()
    assert clone.positions_for("a") == book.positions_for("a")


def test_non_finite_rejected() -> None:
    book = NettingBook()
    with pytest.raises(ValueError):
        plan(book, [Intent("a", "portfolio", 1, BTC, math.nan)])
    with pytest.raises(ValueError):
        book.apply_fill(BTC, 1.0, {})


def test_dust_lock_tolerates_float_residue() -> None:
    book = NettingBook()
    fill_all(book, [Intent("a", "portfolio", 1, ETH, 1.0 - 1e-13)])
    out = plan(book, [Intent("a", "portfolio", 1, ETH, 0.0)])
    assert out == {ETH: pytest.approx(-1.0)} and ETH not in book.dust_insts


def test_reduce_only_forbids_increase_absorbing_reduction() -> None:
    book = NettingBook()
    fill_all(book, [Intent("a", "portfolio", 1, BTC, 2.0)])
    # a zeroes, b wants to open the same size: net zero, but b must not inherit a's exposure.
    out = book.compute_net_plan([Intent("a", "portfolio", 1, BTC, 0.0), Intent("b", "event", 2, BTC, 2.0)],
                                SPECS, MARK, 1e9, set(), True, 0.0)
    assert book.positions_for("b") == {}
    assert len(out) == 1 and out[0].reduce_only and out[0].delta_contracts == pytest.approx(-2.0)
    assert out[0].contributors == {"a": pytest.approx(-2.0)}


def test_imr_cap_breached_forbids_absorbing_reduction() -> None:
    book = NettingBook()
    fill_all(book, [Intent("a", "portfolio", 1, BTC, 2.0)])
    # equity 0 -> every tier cap breached (scale 0)
    out = book.compute_net_plan([Intent("a", "portfolio", 1, BTC, 0.0), Intent("b", "event", 1, BTC, 2.0)],
                                SPECS, MARK, 0.0, set(), False, 0.0)
    assert book.positions_for("b") == {}
    assert [p.delta_contracts for p in out] == [pytest.approx(-2.0)]


def test_crossing_staged_until_commit() -> None:
    book = NettingBook()
    out = book.compute_net_plan([Intent("a", "portfolio", 1, BTC, 3.0), Intent("b", "event", 2, BTC, -1.0)],
                                SPECS, MARK, 1e9, set(), False, 0.0, commit=False)
    assert book.positions_for("a") == {} and book.positions_for("b") == {}
    book.commit_crossings(set())
    assert book.positions_for("b") == {BTC: pytest.approx(-1.0)}
    assert out[0].delta_contracts == pytest.approx(2.0)


def test_leg_group_never_merged_with_unrelated_plugins() -> None:
    book = NettingBook()
    intents = [Intent("pair", "event", 3, BTC, 1.0, leg_group_id="g"), Intent("pf", "portfolio", 1, BTC, -1.0)]
    out = book.compute_net_plan(intents, SPECS, MARK, 1e9, set(), False, 0.0, commit=False)
    by_group = {p.leg_group_id: p for p in out}
    assert by_group["g"].contributors == {"pair": pytest.approx(1.0)}
    assert by_group[None].contributors == {"pf": pytest.approx(-1.0)}
    # A blocked group gets no plan and no crossing at all.
    out = book.compute_net_plan(intents, SPECS, MARK, 1e9, set(), False, 0.0, skip_groups={"g"})
    assert [p.leg_group_id for p in out] == [None]
    assert book.positions_for("pair") == {}


def test_lease_force_zeroes_silent_non_holder() -> None:
    book = NettingBook()
    fill_all(book, [Intent("pf", "portfolio", 1, BTC, 2.0)])
    out = book.compute_net_plan([Intent("ev", "event", 2, BTC, 1.0, exclusive_oco=True)],
                                SPECS, MARK, 1e9, set(), False, 0.0)
    assert book.last_targets[BTC] == {"ev": pytest.approx(1.0), "pf": 0.0}
    assert out[0].delta_contracts == pytest.approx(-1.0)
    assert book.positions_for("ev") == {BTC: pytest.approx(1.0)}  # crossed against pf's exit
