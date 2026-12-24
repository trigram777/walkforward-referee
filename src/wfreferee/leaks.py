"""The lookahead check: change the later data, and demand that earlier outputs don't move."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Leak:
    config: dict[str, Any]
    session: int
    """The latest session whose output moved, though it should not have."""
    changed: int
    """The data was changed from this session on."""


@dataclass(frozen=True)
class Lookahead:
    configs: int
    cuts: tuple[int, ...]
    """The sessions from which the data was changed, one trial each."""
    leaks: tuple[Leak, ...]
    """The first leak found in each config that has one."""

    @property
    def clean(self) -> bool:
        """No leak found. Evidence, not proof: a rule may peek only on sessions not tried."""
        return not self.leaks

    def __str__(self) -> str:
        tried = f"{self.configs:,} configs, later data changed from {len(self.cuts)} sessions"
        if self.clean:
            return f"[pass] no lookahead found: {tried}"
        leak = self.leaks[0]
        config = ", ".join(f"{knob}={value}" for knob, value in leak.config.items())
        return (
            f"[FAIL] lookahead in {len(self.leaks):,} of {tried}\n"
            f"first: {config}: session {leak.session} moved when the data changed "
            f"from session {leak.changed} on"
        )


def find_lookahead(
    rule: Callable[..., np.ndarray],
    data: Any,
    grid: Mapping[str, Sequence[Any]],
    *,
    reach: int = 0,
    cuts: int = 10,
    change: Callable[[Any, int], Any] | None = None,
) -> Lookahead:
    """Does ``rule(data, **config)`` use data from after the session it is scoring?

    rule: as for ``Panel.from_rule``, and deterministic. It may return anything with one number
        per session: the scores, or the decisions behind them.
    reach: the last session an output may use, relative to its own. 0 for a score, which holds
        its own session's outcome; -1 for a decision made before the session; h for a score
        whose outcome takes h more sessions to arrive.
    cuts: how many sessions to change the data from, spread over the sample.
    change: ``change(data, session)`` returns a copy of the data with everything from that
        session on altered. The default takes a NumPy array whose last row is the last session
        (earlier rows may be warm-up) and swaps the later rows for others drawn from the array.
    """
    if cuts < 1:
        raise ValueError("cuts must be at least 1")
    grid = {knob: tuple(values) for knob, values in grid.items()}
    configs = [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]
    if not grid or not configs:
        raise ValueError("the grid is empty")

    sessions = len(_outputs(rule, data, configs[0]))
    first = max(1, 1 + reach)  # the earliest cut that leaves an output to compare
    if first > sessions - 1:
        raise ValueError(f"{sessions} sessions are too few to check with reach={reach}")
    where = np.unique(np.linspace(first, sessions - 1, cuts).round().astype(int)).tolist()
    if change is None:
        change = _resample(data, sessions)
    trials = [(cut, change(data, cut)) for cut in where]

    leaks = []
    for config in configs:
        whole = _outputs(rule, data, config, sessions)
        if not np.isfinite(whole).all():
            raise ValueError(f"the rule's outputs must be finite, and are not for {config}")
        tolerance = 1e-9 * np.abs(whole).max()  # rounding, for rules that use an FFT or the like
        for cut, changed in trials:
            again = _outputs(rule, changed, config, sessions)
            fixed = slice(0, max(0, cut - reach))
            # written so that an output that turned NaN counts as moved
            moved = np.flatnonzero(~(np.abs(again[fixed] - whole[fixed]) <= tolerance))
            if len(moved):
                leaks.append(Leak(config, int(moved[-1]), cut))
                break
    return Lookahead(len(configs), tuple(where), tuple(leaks))


def _outputs(
    rule: Callable[..., np.ndarray], data: Any, config: dict[str, Any], sessions: int | None = None
) -> np.ndarray:
    out = np.array(rule(data, **config), dtype=float)  # a copy: a rule may return its input
    if out.ndim != 1 or (sessions is not None and len(out) != sessions):
        raise ValueError(f"the rule must return one number per session, got shape {out.shape}")
    return out


def _resample(data: Any, sessions: int) -> Callable[[Any, int], Any]:
    """Whole rows from elsewhere in the data stay plausible: a price is still a price, a high is
    still above its low, and a return can change sign."""
    if not isinstance(data, np.ndarray) or data.ndim < 1 or len(data) < sessions:
        raise TypeError(
            "the data is not a NumPy array with a row for every session; "
            "pass change=, which says how to alter it from a session on"
        )
    warmup = len(data) - sessions
    rng = np.random.default_rng(0)

    def change(data: np.ndarray, session: int) -> np.ndarray:
        row = warmup + session
        changed = data.copy()
        changed[row:] = data[rng.integers(0, len(data), len(data) - row)]
        return changed

    return change
