"""The session x config score matrix that everything else reads."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, eq=False)
class Panel:
    """One score per session (row, oldest first) per config (column).

    ``grid`` maps each knob to its values. Columns run through the grid in row-major order:
    the last knob varies fastest, as in ``itertools.product``.
    """

    scores: np.ndarray
    grid: Mapping[str, Sequence[Any]]

    def __post_init__(self) -> None:
        scores = np.array(self.scores, dtype=float)  # a copy, so freezing it is safe
        grid = {knob: tuple(values) for knob, values in self.grid.items()}
        configs = int(np.prod([len(v) for v in grid.values()]))
        if scores.ndim != 2 or scores.shape[1] != configs or not grid or not configs:
            raise ValueError(
                f"scores must be sessions x {configs} configs for this grid, got {scores.shape}"
            )
        if not np.isfinite(scores).all():
            raise ValueError("scores must be finite; score a session with no trade as 0")
        for knob, values in grid.items():
            if len(set(values)) != len(values):
                raise ValueError(f"knob {knob!r} repeats a value")
        scores.flags.writeable = False
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "grid", grid)

    @classmethod
    def from_rule(
        cls, rule: Callable[..., np.ndarray], data: Any, grid: Mapping[str, Sequence[Any]]
    ) -> Panel:
        """Score ``rule(data, **config)``, an array of per-session scores, for every config."""
        grid = {knob: tuple(values) for knob, values in grid.items()}
        columns = [
            rule(data, **dict(zip(grid, values, strict=True)))
            for values in itertools.product(*grid.values())
        ]
        return cls(np.column_stack(columns), grid)

    @property
    def sessions(self) -> int:
        return self.scores.shape[0]

    @property
    def configs(self) -> int:
        return self.scores.shape[1]

    @property
    def shape(self) -> tuple[int, ...]:
        """The grid's shape, one axis a knob."""
        return tuple(len(values) for values in self.grid.values())

    def config(self, index: int) -> dict[str, Any]:
        """The knob values of a column."""
        where = np.unravel_index(index, self.shape)
        return {knob: v[i] for (knob, v), i in zip(self.grid.items(), where, strict=True)}

    def index(self, config: Mapping[str, Any]) -> int:
        """The column of a full set of knob values."""
        if set(config) != set(self.grid):
            raise ValueError(f"a config names every knob: {list(self.grid)}")
        for knob, values in self.grid.items():
            if config[knob] not in values:
                raise ValueError(f"{knob}={config[knob]!r} is not on the grid")
        where = [values.index(config[knob]) for knob, values in self.grid.items()]
        return int(np.ravel_multi_index(where, self.shape))

    def take(self, rows: slice) -> Panel:
        """Only these sessions. What a tuner is handed, so it has no later row to read."""
        part = object.__new__(Panel)  # already validated and read-only: skip the copy
        object.__setattr__(part, "scores", self.scores[rows])
        object.__setattr__(part, "grid", self.grid)
        return part
