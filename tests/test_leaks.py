import numpy as np
import pytest

from wfreferee import find_lookahead

RETURNS = np.random.default_rng(1).standard_normal(300)
GRID = {"n": (1, 5, 20)}


def trailing(x, n):
    """The mean of the n values before each session (0 until there are n)."""
    total = np.concatenate([[0.0], np.cumsum(x)])
    out = np.zeros(len(x))
    out[n:] = (total[n:-1] - total[: -n - 1]) / n
    return out


def honest(x, n):
    return np.sign(trailing(x, n)) * x


def tomorrow(x, n):
    return np.sign(np.append(x[1:], 0.0)) * x


def whole_sample(x, n):
    """The usual slip: normalized with the mean and spread of every session."""
    return trailing((x - x.mean()) / x.std(), n) * x


def test_an_honest_rule_is_clean():
    found = find_lookahead(honest, RETURNS, GRID)
    assert found.clean and found.configs == 3 and len(found.cuts) == 10
    assert str(found).startswith("[pass]")


@pytest.mark.parametrize("rule", [tomorrow, whole_sample])
def test_a_rule_that_sees_the_future_is_caught_in_every_config(rule):
    found = find_lookahead(rule, RETURNS, GRID)
    assert [leak.config["n"] for leak in found.leaks] == [1, 5, 20]
    assert all(leak.session < leak.changed for leak in found.leaks)
    assert str(found).startswith("[FAIL] lookahead in 3 of 3 configs")


def test_a_peek_at_the_same_session_shows_in_the_decision_but_not_the_score():
    def decision(x, n):
        return np.sign(x)

    def score(x, n):
        return decision(x, n) * x

    assert find_lookahead(score, RETURNS, GRID).clean  # which is why the decision is checked too
    assert not find_lookahead(decision, RETURNS, GRID, reach=-1).clean
    assert find_lookahead(trailing, RETURNS, GRID, reach=-1).clean


def test_reach_allows_an_outcome_that_arrives_later_and_no_more():
    def held(x, days):  # the sum of this session and the next `days`
        padded = np.append(x, np.zeros(days))
        return sum(padded[k : k + len(x)] for k in range(days + 1))

    assert find_lookahead(held, RETURNS, {"days": [3]}, reach=3).clean
    assert not find_lookahead(held, RETURNS, {"days": [3]}, reach=2).clean


def test_warm_up_rows_before_the_first_session_line_up():
    def rule(rows, n):
        return honest(rows[:, 0], n)[50:]

    def peeks(rows, n):
        return tomorrow(rows[:, 0], n)[50:]

    rows = np.column_stack([RETURNS, RETURNS])
    assert find_lookahead(rule, rows, GRID).clean
    leak = find_lookahead(peeks, rows, GRID).leaks[0]
    assert leak.session == leak.changed - 1


def test_other_data_needs_a_change_function():
    data = {"r": RETURNS}

    def change(data, session):
        r = data["r"].copy()
        r[session:] *= -2
        return {"r": r}

    with pytest.raises(TypeError, match="change="):
        find_lookahead(lambda d, n: honest(d["r"], n), data, GRID)
    assert find_lookahead(lambda d, n: honest(d["r"], n), data, GRID, change=change).clean
    assert not find_lookahead(lambda d, n: tomorrow(d["r"], n), data, GRID, change=change).clean


def test_an_output_that_turns_nan_has_moved():
    def rule(x, n):
        return np.where(x.sum() == RETURNS.sum(), x, np.nan)

    assert not find_lookahead(rule, RETURNS, GRID).clean


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="empty"):
        find_lookahead(honest, RETURNS, {"n": ()})
    with pytest.raises(ValueError, match="cuts"):
        find_lookahead(honest, RETURNS, GRID, cuts=0)
    with pytest.raises(ValueError, match="too few"):
        find_lookahead(honest, RETURNS, GRID, reach=299)
    with pytest.raises(ValueError, match="one number per session"):
        find_lookahead(lambda x, n: x[: 5 * n], RETURNS, GRID)
    with pytest.raises(ValueError, match="finite"):
        find_lookahead(lambda x, n: x * np.nan, RETURNS, GRID)
