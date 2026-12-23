"""Tuners: ways of choosing a config from past sessions.

A tuner is any function from a Panel to a column index. The referee hands it only the
sessions it may learn from.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .panel import Panel

Tuner = Callable[[Panel], int]


def best_mean(past: Panel) -> int:
    """The config with the highest mean score: what "pick the best of the sweep" does."""
    return int(past.scores.mean(axis=0).argmax())


def smoothed(bandwidth: float) -> Tuner:
    """The highest mean after a Gaussian blur over the grid, ``bandwidth`` in grid steps.

    A config is then judged with its neighbors, which discounts a lone spike. It assumes that
    neighboring values of a knob behave alike, so it suits ordered knobs only.
    """
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive; use best_mean for no smoothing")

    def tuner(past: Panel) -> int:
        surface = past.scores.mean(axis=0).reshape(past.shape)
        for axis, n in enumerate(past.shape):
            steps = np.arange(n)
            weights = np.exp(-0.5 * ((steps[:, None] - steps) / bandwidth) ** 2)
            weights /= weights.sum(axis=1, keepdims=True)  # so edges are not pulled to 0
            surface = np.moveaxis(np.tensordot(weights, surface, axes=(1, axis)), 0, axis)
        return int(surface.argmax())

    return tuner
