import numpy as np
import pytest

from wfreferee import Panel, best_mean, judge, smoothed


def noise(seed, sessions=120, configs=30, edge=0.0):
    """Independent noise, with an optional real edge in one config."""
    scores = np.random.default_rng(seed).standard_normal((sessions, configs))
    scores[:, 7] += edge
    return Panel(scores, {"k": range(configs)})


def test_worked_by_hand():
    #        k=0  k=1    best so far, before the session
    scores = [
        [3, 0],  # -
        [0, 1],  # k=0 (3 v 0)
        [0, 5],  # k=0 (3 v 1)
        [4, 2],  # k=1 (3 v 6)
        [0, 2],
    ]  # k=1 (7 v 8)
    report = judge(Panel(scores, {"k": (0, 1)}), start=1)
    assert [pick["k"] for pick in report.picks] == [0, 0, 1, 1]
    assert report.walk_forward_scores.tolist() == [0, 0, 2, 2]
    assert report.best == {"k": 1}
    assert report.in_sample_scores.tolist() == [1, 5, 2, 2]
    assert report.haircut == pytest.approx(2.5 - 1.0)
    # even sessions 0, 2, 4 choose k=1 (7 v 3), which makes 1.5 on the odd ones;
    # odd sessions 1, 3 choose k=0 (4 v 3), which makes 1 on the even ones
    assert report.halves.picks == ({"k": 1}, {"k": 0})
    assert report.halves.gains == (1.5, 1.0)


def test_changing_the_future_changes_no_earlier_pick():
    panel = noise(0)
    before = judge(panel, start=20)
    for cut in (30, 75, 119):
        scores = panel.scores.copy()
        scores[cut:] = 100 * np.random.default_rng(cut).standard_normal(scores[cut:].shape)
        after = judge(Panel(scores, panel.grid), start=20)
        upto = cut - 20 + 1  # the pick FOR session `cut` was made before it
        assert after.picks[:upto] == before.picks[:upto]
        assert after.picks[upto:] != before.picks[upto:] or cut == 119


@pytest.mark.parametrize(
    ("window", "expected"),
    [(None, [(0, 4), (0, 7), (0, 10)]), (5, [(0, 4), (2, 7), (5, 10)])],
)
def test_the_tuner_sees_only_its_window_at_the_stated_cadence(window, expected):
    seen = []

    def spy(past):
        seen.append((int(past.scores[0, 0]), int(past.scores[-1, 0]) + 1))
        return 0

    rows = np.arange(12.0)  # each session's score is its own number
    judge(Panel(rows[:, None], {"k": (0,)}), tuner=spy, start=4, window=window, refit_every=3)
    assert seen[:3] == expected


def test_a_real_edge_holds_up():
    report = judge(noise(1, edge=1.0))
    assert report.holds_up
    assert report.best == {"k": 7}
    assert "=> HOLDS UP" in str(report)


def test_pure_noise_passes_no_more_often_than_the_t_bar_allows():
    reports = [judge(noise(seed), refit_every=5) for seed in range(400)]
    assert np.mean([r.in_sample_gain.t >= 2 for r in reports]) > 0.2  # a sweep's best fools you
    assert np.mean([r.holds_up for r in reports]) < 0.05
    assert abs(np.mean([r.gain.t for r in reports])) < 0.15  # and walk-forward is unbiased


def test_the_baseline_is_beaten_not_zero():
    scores = noise(2, edge=1.0).scores + 0.5
    panel = Panel(scores, {"k": range(30)})
    assert judge(panel, baseline={"k": 3}).holds_up
    against_itself = judge(panel, baseline={"k": 7})
    assert against_itself.gain.mean <= 0
    assert not against_itself.holds_up
    as_series = judge(panel, baseline=scores[:, 3])
    assert as_series.gain == judge(panel, baseline={"k": 3}).gain


@pytest.mark.parametrize(
    "bad",
    [
        {"start": 0},
        {"start": 119},
        {"refit_every": 0},
        {"window": 0},
        {"baseline": np.zeros(5)},
        {"baseline": {"k": 99}},
        {"tuner": lambda past: -1},
    ],
)
def test_bad_arguments_are_refused(bad):
    with pytest.raises(ValueError):
        judge(noise(0), **bad)


def test_smoothing_prefers_a_hill_to_a_lone_spike():
    surface = np.zeros((9, 9))
    surface[1:4, 1:4] = 1.0
    surface[7, 7] = 1.5
    panel = Panel(np.tile(surface.ravel(), (3, 1)), {"a": range(9), "b": range(9)})
    assert panel.config(best_mean(panel)) == {"a": 7, "b": 7}
    assert panel.config(smoothed(1.0)(panel)) == {"a": 2, "b": 2}


def test_smoothing_does_not_favor_or_punish_edges():
    panel = Panel(np.ones((2, 12)) * 3.0, {"a": range(3), "b": range(4)})
    tilted = Panel(panel.scores + np.repeat([0, 1, 2], 4), panel.grid)
    assert tilted.config(smoothed(1.0)(tilted))["a"] == 2
