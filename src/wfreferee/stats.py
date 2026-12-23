"""Summary statistics of one series of per-session scores."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stats:
    sessions: int
    mean: float
    median: float
    t: float
    """Mean over its standard error. Assumes sessions are roughly independent."""
    sharpe: float
    """Mean over standard deviation, per session, not annualized."""
    share_positive: float
    max_drawdown: float
    """The deepest fall of the running total from its high, starting from 0."""
    worst_order_drawdown: float
    """The drawdown if every losing session came back to back: the sum of the losses."""


def summarize(x: np.ndarray) -> Stats:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("need a one-dimensional series of at least 2 sessions")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    if np.ptp(x) > 0:
        sharpe = mean / sd
    else:  # a constant series: no spread to divide by
        sharpe = math.copysign(math.inf, mean) if mean else 0.0
    total = np.concatenate([[0.0], np.cumsum(x)])
    return Stats(
        sessions=len(x),
        mean=mean,
        median=float(np.median(x)),
        t=sharpe * math.sqrt(len(x)),
        sharpe=sharpe,
        share_positive=float((x > 0).mean()),
        max_drawdown=float((np.maximum.accumulate(total) - total).max()),
        worst_order_drawdown=float(np.abs(x[x < 0]).sum()),
    )
