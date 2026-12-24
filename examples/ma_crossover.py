"""A worked example: tune a moving-average crossover on prices that cannot be predicted.

The prices are a random walk, so no setting has an edge. The sweep finds a "best" one anyway.

    python examples/ma_crossover.py                       print the referee's report
    python examples/ma_crossover.py --plot docs/out.png   also draw it (needs matplotlib)
"""

from __future__ import annotations

import argparse

import numpy as np

from wfreferee import Panel, Report, judge

SESSIONS = 750  # about three years of days
WARMUP = 200  # prices before the first session, so every average is full from day one
GRID = {"fast": range(2, 22), "slow": range(25, 201, 5)}  # 20 x 36 = 720 configs
START = 250
SEED = 494  # the most typical of 1,000 random walks, as calibration.py picks it


def prices(seed: int, trend: float = 0.0) -> np.ndarray:
    """Synthetic closes with heavy-tailed 1% daily moves.

    trend 0 is a random walk. Above 0, a slowly wandering drift is added, whose standard
    deviation is that fraction of the daily noise: something a trend rule can really find.
    """
    rng = np.random.default_rng(seed)
    n = WARMUP + SESSIONS
    noise = rng.standard_t(4, n) / np.sqrt(2)  # unit variance
    drift = np.empty(n)
    shocks = rng.standard_normal(n)
    drift[0] = shocks[0]
    for i in range(1, n):
        drift[i] = 0.98 * drift[i - 1] + np.sqrt(1 - 0.98**2) * shocks[i]
    return 100 * np.exp(np.cumsum(0.01 * (noise + trend * drift)))


def position(close: np.ndarray, fast: int, slow: int) -> np.ndarray:
    """Long (1) while the fast average is above the slow, else short (-1).

    The position for session t uses closes up to t - 1 only.
    """
    total = np.concatenate([[0.0], np.cumsum(close)])

    def average(n: int) -> np.ndarray:  # of the n closes before each session
        end = np.arange(WARMUP, len(close))
        return (total[end] - total[end - n]) / n

    return np.where(average(fast) > average(slow), 1.0, -1.0)


def crossover(close: np.ndarray, fast: int, slow: int) -> np.ndarray:
    """Percent return per session of holding the position."""
    returns = close[WARMUP:] / close[WARMUP - 1 : -1] - 1
    return 100 * position(close, fast, slow) * returns


def example(seed: int = SEED, trend: float = 0.0) -> tuple[Panel, Report]:
    panel = Panel.from_rule(crossover, prices(seed, trend), GRID)
    return panel, judge(panel, start=START)


def plot(panel: Panel, report: Report, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, muted, rule = "#191919", "#666666", "#dddddd"
    blue, orange = "#257de0", "#f47230"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.edgecolor": rule,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1, 1.15])

    surface = panel.scores.mean(axis=0).reshape(panel.shape)
    limit = np.abs(surface).max()
    diverging = LinearSegmentedColormap.from_list("rb", ["#ec4647", "#f0f0f0", blue])
    fast, slow = (np.array(values) for values in panel.grid.values())
    mesh = left.pcolormesh(slow, fast, surface, cmap=diverging, vmin=-limit, vmax=limit)
    left.plot(report.best["slow"], report.best["fast"], "o", ms=10, mfc="none", mec=ink, mew=2)
    left.set(xlabel="slow average (sessions)", ylabel="fast average (sessions)")
    left.set_yticks([2, 5, 10, 15, 20])
    left.set_title("All 750 sessions, best setting circled", loc="left", color=ink)
    bar = fig.colorbar(mesh, ax=left, label="mean % per session")
    bar.outline.set_visible(False)

    x = np.arange(report.start, report.sessions)
    for scores, color, name in (
        (report.in_sample_scores, orange, "in sample"),
        (report.walk_forward_scores, blue, "walk-forward"),
    ):
        total = scores.cumsum()
        right.plot(x, total, color=color, lw=2)
        right.annotate(
            name,
            (x[-1], total[-1]),
            xytext=(6, 8),
            textcoords="offset points",
            va="center",
            color=ink,
        )
    right.axhline(0, color=muted, lw=1)
    right.grid(axis="y", color=rule, lw=0.6)
    right.set_axisbelow(True)
    right.spines[["top", "right", "left"]].set_visible(False)
    right.set_xlim(x[0], x[-1] + 85)
    right.set_xticks([250, 350, 450, 550, 650, 750])
    right.set(xlabel="session", ylabel="cumulative % (sum)")
    right.set_title("The same sessions, chosen with and without the future", loc="left", color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", metavar="PATH", help="write the figure here")
    args = parser.parse_args()
    panel, report = example()
    print(report)
    if args.plot:
        plot(panel, report, args.plot)
