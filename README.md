# walk-forward referee

Sweep enough settings and one of them will look good. This package takes the whole sweep and
reports whether its best result holds up on data it was never fitted to.

It re-runs the choice the way it would have been made at the time: before each session, pick the
best setting using only the sessions before it, then score that pick on the next one. It compares
the result with the in-sample figure, and checks that a peak found in one half of the sample is
still a gain in the other.

The input is a table of scores, one row per session and one column per setting. The example is a
trading rule, but the scores can be anything measured over time: forecast skill, the margin on a
pricing rule, an evaluation run nightly.

There is an [interactive demo](https://hepteract.com/demo/) of the same arithmetic.

## A worked example, ending in "no"

[`examples/ma_crossover.py`](https://github.com/trigram777/walkforward-referee/blob/main/examples/ma_crossover.py) tunes a moving-average crossover: long while
the fast average is above the slow one, short otherwise. It tries 720 pairs of averages on 750
sessions of synthetic prices. The prices are a random walk, so **no setting has an edge**.

![Left: a heatmap of the mean score of every setting, nearly all above zero, with the best one circled. Right: that setting's cumulative score climbs in sample, while the walk-forward line over the same sessions ends where it began.](https://raw.githubusercontent.com/trigram777/walkforward-referee/main/docs/ma_crossover.png)

The sweep looks encouraging anyway: nearly every setting is above zero, and the best is 7 and 35
sessions. Read back on the last 500 sessions, that setting makes 0.059% a session. Choosing each
day's setting without the future makes 0.0001%.

```text
720 configs, 750 sessions; the last 500 scored walking forward
best in sample: fast=7, slow=35; walking forward used 8 different configs

per session                mean   median       t   sharpe share>0   max dd  worst dd
in sample                0.0589  -0.0371    1.18    0.053     49%    17.54    167.09
walk-forward             0.0001  -0.0669    0.00    0.000     47%    37.22    181.78
baseline                 0.0000   0.0000    0.00    0.000      0%     0.00      0.00
gain, in sample          0.0589  -0.0371    1.18    0.053     49%    17.54    167.09
gain, walk-forward       0.0001  -0.0669    0.00    0.000     47%    37.22    181.78

haircut (in sample - walk-forward): 0.0588
correlation of the two halves' surfaces: -0.74

[FAIL] walk-forward gain over the baseline: +0.0001 a session, t = 0.00 (needs 2)
[FAIL] each half's pick beats the baseline on the other half: -0.0134 and -0.0792 a session
=> NOT SHOWN TO HOLD UP
```

The haircut is the whole result: everything the sweep appeared to find came from seeing the
answers. The tables are in percent per session, with no trading costs.

One random walk proves little, and a lucky one can fool the referee too. This one was not picked for
its looks: it is the most typical of the 1,000 in the next section, the closest to the median on
both the in-sample and walk-forward t.

## How often is the referee right?

[`examples/calibration.py`](https://github.com/trigram777/walkforward-referee/blob/main/examples/calibration.py) runs the same sweep on 4,000 synthetic
worlds where the answer is known, 1,000 for each row. In the first row every pass is a mistake. In the
others a real trend of increasing strength is planted, and every pass is correct.

| planted trend | in-sample t ≥ 2 | walk-forward t ≥ 2 | both halves | holds up |
|---|---|---|---|---|
| none (random walk) | 15.6% | 2.3% | 25.9% | 2.3% |
| 0.1 | 38.7% | 11.7% | 49.0% | 10.3% |
| 0.2 | 77.2% | 47.9% | 82.9% | 46.4% |
| 0.3 | 94.0% | 78.1% | 96.9% | 77.4% |

- **False alarms are at the rate the bar implies.** A t of 2 should let through about 2.3% of
  worthless sweeps, and does. Trusting the in-sample figure lets through 15.6%.
- **It misses real effects.** At a trend of 0.2 it passes fewer than half. A fail means "not shown
  on this much data", never "shown to be worthless", so the report says `NOT SHOWN TO HOLD UP`.
- **The split-half check is a weak test alone.** A quarter of worthless sweeps pass it. The
  walk-forward does nearly all the work here.

(The trend is a slowly wandering drift; its strength is its standard deviation as a share of the
daily noise.)

## Using it

Python 3.11 or later; NumPy is the only dependency.

```bash
pip install git+https://github.com/trigram777/walkforward-referee
```

```python
from wfreferee import Panel, judge, smoothed

# rule(data, fast=..., slow=...) returns one score per session, oldest first
panel = Panel.from_rule(rule, data, {"fast": range(2, 22), "slow": range(25, 201, 5)})
# or, with the sweep already run: Panel(scores, grid), the last knob varying fastest

report = judge(
    panel,
    baseline={"fast": 10, "slow": 50},  # what it has to beat, chosen beforehand
    refit_every=5,  # as often as you would really refit
)
print(report)
report.holds_up, report.haircut, report.gain.t
```

The arguments of `judge`:

| argument | meaning | default |
|---|---|---|
| `baseline` | a setting on the grid, or a series of scores | a score of 0 |
| `tuner` | how a setting is chosen from the past: any function from a `Panel` to a column. `smoothed(1.0)` prefers a hill to a lone spike | `best_mean` |
| `start` | the first session scored | a third of the way in |
| `window` | fit on only this many recent sessions | all of the past |
| `refit_every` | sessions between refits | 1 |
| `t_bar` | the t that the walk-forward gain must reach | 2.0 |

The report also gives, for each series, the median, Sharpe ratio (per session, not annualized),
share of positive sessions, the maximum drawdown (`max dd`), and the drawdown if every losing
session came back to back (`worst dd`), which doesn't depend on the order luck dealt.

## Does the rule see the future?

If a session's score uses information from after the decision, every figure above is wrong and looks
excellent. `find_lookahead` tests the rule itself: it changes the later data, and demands that the
earlier scores don't move.

```python
from wfreferee import find_lookahead

print(find_lookahead(rule, data, grid))
print(find_lookahead(position, data, grid, reach=-1))
```

**Check the decision as well as the score.** A score rightly holds its own session's outcome, so the
first line can't tell when the decision peeked at that outcome too. The second can: `position` is the
part of your rule that decides, and `reach=-1` says that it may use only the sessions before its own.
[`tests/test_examples.py`](https://github.com/trigram777/walkforward-referee/blob/main/tests/test_examples.py) checks the toy rule both ways.

If an outcome takes `h` more sessions to arrive, pass `reach=h`. The data is a NumPy array whose last
row is the last session; for anything else, pass `change(data, session)`, which returns a copy with
everything from that session on altered.

## What it can't tell you

- **That there is no lookahead at all.** The check changes the data from 10 sessions by default
  (`cuts`), so a peek that happens on few sessions can slip through. Nor can it see a leak that is
  already in the data, such as figures revised after the fact.
- **How many sweeps you ran.** It accounts for the choice within one sweep. Referee ten ideas and
  report the best, and you have made an eleventh choice that it knows nothing about.
- **Whether you chose the grid after seeing this data.** Walking forward doesn't undo that.
- **Anything about dependent sessions.** The t assumes that sessions are roughly independent.
  Overlapping holding periods make it too large.

## Development

```bash
uv run pytest
uv run ruff check
uv run python examples/calibration.py              # the table above; about half a minute on 8 cores
uv run --group plot python examples/ma_crossover.py --plot docs/ma_crossover.png
```

One test compares the report above with what the example prints, so the two can't drift apart.

## License

MIT. By [Chris Coleman](https://hepteract.com). Everything here runs on synthetic data, and nothing
in it is investment advice.
