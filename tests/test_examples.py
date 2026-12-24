import re
from pathlib import Path

from ma_crossover import GRID, crossover, example, position, prices

from wfreferee import find_lookahead

README = Path(__file__).parent.parent / "README.md"


def test_the_toy_rule_has_no_lookahead():
    close = prices(seed=5)
    assert find_lookahead(crossover, close, GRID).clean
    assert find_lookahead(position, close, GRID, reach=-1).clean


def test_the_readme_shows_what_the_example_prints():
    _, report = example()
    shown = re.search(r"```text\n(.*?)\n```", README.read_text(), re.S).group(1)
    assert shown == str(report)
    assert not report.holds_up
