"""The referee: in sample against walk-forward, and the split-half test."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .panel import Panel
from .stats import Stats, summarize
from .tuners import Tuner, best_mean


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class Halves:
    """The sample split into alternate sessions, each half's pick scored on the other half."""

    picks: tuple[dict[str, Any], dict[str, Any]]
    gains: tuple[float, float]
    """Mean gain over the baseline of each pick, on the half that did not choose it."""
    correlation: float
    """Between the halves' mean scores, config by config. A surface with real shape repeats.
    NaN when either half's surface is flat."""


@dataclass(frozen=True, eq=False)
class Report:
    sessions: int
    configs: int
    start: int
    best: dict[str, Any]
    """The config chosen with every session in view."""
    picks: list[dict[str, Any]]
    """The config used on each scored session."""
    in_sample_scores: np.ndarray
    walk_forward_scores: np.ndarray
    baseline_scores: np.ndarray
    in_sample: Stats
    walk_forward: Stats
    baseline: Stats
    in_sample_gain: Stats
    gain: Stats
    """Walk-forward minus baseline, paired session by session."""
    halves: Halves
    checks: tuple[Check, ...]

    @property
    def haircut(self) -> float:
        """In-sample mean minus walk-forward mean: what seeing the answers was worth."""
        return self.in_sample.mean - self.walk_forward.mean

    @property
    def holds_up(self) -> bool:
        return all(check.passed for check in self.checks)

    def __str__(self) -> str:
        def row(name: str, s: Stats) -> str:
            return (
                f"{name:<22}{s.mean:>9.4f}{s.median:>9.4f}{s.t:>8.2f}{s.sharpe:>9.3f}"
                f"{s.share_positive:>8.0%}{s.max_drawdown:>9.2f}{s.worst_order_drawdown:>10.2f}"
            )

        best = ", ".join(f"{knob}={value}" for knob, value in self.best.items())
        distinct = len({tuple(pick.values()) for pick in self.picks})
        lines = [
            f"{self.configs:,} configs, {self.sessions:,} sessions; "
            f"the last {len(self.picks):,} scored walking forward",
            f"best in sample: {best}; walking forward used {distinct} different configs",
            "",
            f"{'per session':<22}{'mean':>9}{'median':>9}{'t':>8}{'sharpe':>9}"
            f"{'share>0':>8}{'max dd':>9}{'worst dd':>10}",
            row("in sample", self.in_sample),
            row("walk-forward", self.walk_forward),
            row("baseline", self.baseline),
            row("gain, in sample", self.in_sample_gain),
            row("gain, walk-forward", self.gain),
            "",
            f"haircut (in sample - walk-forward): {self.haircut:.4f}",
            f"correlation of the two halves' surfaces: {self.halves.correlation:.2f}",
            "",
            *(f"[{'pass' if c.passed else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks),
            f"=> {'HOLDS UP' if self.holds_up else 'NOT SHOWN TO HOLD UP'}",
        ]
        return "\n".join(lines)


def judge(
    panel: Panel,
    *,
    baseline: Mapping[str, Any] | np.ndarray | None = None,
    tuner: Tuner = best_mean,
    start: int | None = None,
    window: int | None = None,
    refit_every: int = 1,
    t_bar: float = 2.0,
) -> Report:
    """Referee the best result of a parameter sweep.

    baseline: what the tuner has to beat, chosen before looking at this data. A config on the
        grid, a series with one score per session, or None for a score of 0 (do nothing).
    tuner: how a config is chosen from past sessions.
    start: the first session scored walking forward (default: a third of the way in).
    window: fit on at most this many recent sessions (default: all of the past).
    refit_every: sessions between refits. Set it to how often you would really refit.
    t_bar: the t the walk-forward gain must reach.
    """
    n = panel.sessions
    start = n // 3 if start is None else start
    if not 1 <= start <= n - 2:
        raise ValueError(f"start must leave 1 session to fit and 2 to score, got {start} of {n}")
    if refit_every < 1 or (window is not None and window < 1):
        raise ValueError("refit_every and window must be at least 1")
    base = _baseline(panel, baseline)

    picks = np.empty(n - start, dtype=int)
    for u in range(start, n, refit_every):
        first = 0 if window is None else max(0, u - window)
        picks[u - start : u - start + refit_every] = _fit(tuner, panel.take(slice(first, u)))
    forward = panel.scores[np.arange(start, n), picks]

    best = _fit(tuner, panel)  # fitted on everything, then read back on the same sessions
    fitted = panel.scores[start:, best]

    gain = summarize(forward - base[start:])
    halves = _halves(panel, base, tuner)
    checks = (
        Check(
            "walk-forward gain over the baseline",
            gain.t >= t_bar,
            f"{gain.mean:+.4f} a session, t = {gain.t:.2f} (needs {t_bar:g})",
        ),
        Check(
            "each half's pick beats the baseline on the other half",
            min(halves.gains) > 0,
            f"{halves.gains[0]:+.4f} and {halves.gains[1]:+.4f} a session",
        ),
    )
    return Report(
        sessions=n,
        configs=panel.configs,
        start=start,
        best=panel.config(best),
        picks=[panel.config(pick) for pick in picks],
        in_sample_scores=fitted,
        walk_forward_scores=forward,
        baseline_scores=base[start:],
        in_sample=summarize(fitted),
        walk_forward=summarize(forward),
        baseline=summarize(base[start:]),
        in_sample_gain=summarize(fitted - base[start:]),
        gain=gain,
        halves=halves,
        checks=checks,
    )


def _fit(tuner: Tuner, past: Panel) -> int:
    pick = tuner(past)
    if not 0 <= pick < past.configs:
        raise ValueError(f"the tuner returned {pick}, which is not a column of the panel")
    return int(pick)


def _baseline(panel: Panel, baseline: Mapping[str, Any] | np.ndarray | None) -> np.ndarray:
    if baseline is None:
        return np.zeros(panel.sessions)
    if isinstance(baseline, Mapping):
        return panel.scores[:, panel.index(baseline)]
    series = np.asarray(baseline, dtype=float)
    if series.shape != (panel.sessions,) or not np.isfinite(series).all():
        raise ValueError(f"a baseline series needs {panel.sessions} finite scores")
    return series


def _halves(panel: Panel, base: np.ndarray, tuner: Tuner) -> Halves:
    even, odd = slice(0, None, 2), slice(1, None, 2)
    a, b = panel.take(even), panel.take(odd)
    pick_a, pick_b = _fit(tuner, a), _fit(tuner, b)
    mean_a, mean_b = a.scores.mean(axis=0), b.scores.mean(axis=0)
    flat = np.ptp(mean_a) == 0 or np.ptp(mean_b) == 0
    return Halves(
        picks=(panel.config(pick_a), panel.config(pick_b)),
        gains=(
            float(mean_b[pick_a] - base[odd].mean()),
            float(mean_a[pick_b] - base[even].mean()),
        ),
        correlation=float("nan") if flat else float(np.corrcoef(mean_a, mean_b)[0, 1]),
    )
