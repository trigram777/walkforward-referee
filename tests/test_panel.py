import numpy as np
import pytest

from wfreferee import Panel

GRID = {"a": (1, 2), "b": ("x", "y", "z")}


def test_columns_run_through_the_grid_with_the_last_knob_fastest():
    panel = Panel.from_rule(lambda data, a, b: data * a + "xyz".index(b), np.arange(4.0), GRID)
    assert panel.scores.shape == (4, 6)
    for i in range(panel.configs):
        config = panel.config(i)
        assert panel.index(config) == i
        expected = np.arange(4.0) * config["a"] + "xyz".index(config["b"])
        np.testing.assert_array_equal(panel.scores[:, i], expected)


@pytest.mark.parametrize("scores", [np.zeros((4, 5)), np.zeros(6), np.full((4, 6), np.nan)])
def test_a_panel_that_does_not_fit_its_grid_is_refused(scores):
    with pytest.raises(ValueError):
        Panel(scores, GRID)


def test_a_repeated_knob_value_is_refused():
    with pytest.raises(ValueError, match="repeats"):
        Panel(np.zeros((4, 2)), {"a": (1, 1)})


@pytest.mark.parametrize("config", [{"a": 1}, {"a": 3, "b": "x"}, {"a": 1, "b": "x", "c": 0}])
def test_a_config_off_the_grid_is_refused(config):
    with pytest.raises(ValueError):
        Panel(np.zeros((4, 6)), GRID).index(config)


def test_scores_are_copied_and_read_only():
    mine = np.zeros((4, 6))
    panel = Panel(mine, GRID)
    mine[0, 0] = 1
    assert panel.scores[0, 0] == 0
    with pytest.raises(ValueError):
        panel.take(slice(0, 2)).scores[0, 0] = 1
