import pytest

from core.kernel import StrategyPlugin
from examples.demo_ma_cross import INST, MaCrossPlugin, run_demo, synthetic_prices


def test_demo_warms_up_then_follows_the_cross() -> None:
    plugin: StrategyPlugin = MaCrossPlugin(INST, fast=2, slow=4)  # static protocol conformance
    assert plugin.plugin_id == "demo_ma_cross"
    prices = [100.0, 101.0, 102.0, 103.0, 104.0, 100.0, 96.0, 92.0]
    path = run_demo(prices, MaCrossPlugin(INST, fast=2, slow=4))
    assert path[:3] == [0.0, 0.0, 0.0]
    assert path[3] == 1.0
    assert path[-1] == -1.0


def test_demo_is_deterministic_and_trades_both_sides() -> None:
    prices = synthetic_prices(120)
    path = run_demo(prices)
    assert path == run_demo(prices)
    assert set(path) == {0.0, 1.0, -1.0}


@pytest.mark.parametrize("fast,slow", [(0, 5), (5, 5), (6, 5)])
def test_demo_rejects_bad_windows(fast: int, slow: int) -> None:
    with pytest.raises(ValueError):
        MaCrossPlugin(INST, fast=fast, slow=slow)
