import math

import numpy as np
import pytest

from wfreferee import summarize


def test_worked_by_hand():
    s = summarize(np.array([1.0, -2.0, -1.0, 6.0]))
    assert s.mean == 1 and s.median == 0
    sd = math.sqrt((0 + 9 + 4 + 25) / 3)
    assert s.sharpe == pytest.approx(1 / sd)
    assert s.t == pytest.approx(2 / sd)
    assert s.share_positive == 0.5
    assert s.max_drawdown == 3
    assert s.worst_order_drawdown == 3


def test_a_loss_on_the_first_session_is_a_drawdown():
    assert summarize(np.array([-5.0, 1.0])).max_drawdown == 5


def test_no_ordering_of_the_sessions_beats_the_worst_order_drawdown():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(50)
    worst = summarize(x).worst_order_drawdown
    assert max(summarize(rng.permutation(x)).max_drawdown for _ in range(200)) <= worst
    assert summarize(np.sort(x)).max_drawdown == pytest.approx(worst)


@pytest.mark.parametrize(("value", "t"), [(0.0, 0.0), (0.1, math.inf), (-0.1, -math.inf)])
def test_a_constant_series(value, t):
    assert summarize(np.full(7, value)).t == t
