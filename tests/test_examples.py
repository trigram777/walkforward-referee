import re
from pathlib import Path

import numpy as np
from ma_crossover import WARMUP, crossover, example, prices

README = Path(__file__).parent.parent / "README.md"


def test_the_toy_rule_has_no_lookahead():
    close = prices(seed=5)
    whole = crossover(close, 4, 50)
    cut = 300  # rewrite every close from session `cut` on
    changed = close.copy()
    changed[WARMUP + cut :] *= np.linspace(1.1, 3.0, len(close) - WARMUP - cut)
    again = crossover(changed, 4, 50)
    np.testing.assert_array_equal(again[:cut], whole[:cut])
    # session `cut` itself: the return moves, the position taken into it does not
    flipped = close.copy()
    flipped[WARMUP + cut] = close[WARMUP + cut - 1] * 1.02
    position = crossover(flipped, 4, 50)[cut] / 2
    assert np.sign(position) == np.sign(
        whole[cut] * (close[WARMUP + cut] - close[WARMUP + cut - 1])
    )


def test_the_readme_shows_what_the_example_prints():
    _, report = example()
    shown = re.search(r"```text\n(.*?)\n```", README.read_text(), re.S).group(1)
    assert shown == str(report)
    assert not report.holds_up
