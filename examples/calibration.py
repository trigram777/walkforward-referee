"""How often is the referee right? Worlds where the answer is known, judged by the thousand.

In a world with trend 0 the prices are a random walk, and every pass is a mistake. In the
others a real trend is planted, and every pass is correct.

    python examples/calibration.py            1,000 worlds a row, about half a minute
    python examples/calibration.py -n 50      a quick look
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from ma_crossover import example

TRENDS = (0.0, 0.1, 0.2, 0.3)


def world(seed: int, trend: float) -> tuple[float, float, float, bool, bool]:
    _, report = example(seed, trend)
    return (
        report.in_sample_gain.t,
        report.gain.t,
        report.haircut,
        report.checks[1].passed,
        report.holds_up,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", type=int, default=1000, help="worlds per trend (default 1000)")
    n = parser.parse_args().n
    print("| planted trend | in-sample t ≥ 2 | walk-forward t ≥ 2 | both halves | holds up |")
    print("|---|---|---|---|---|")
    typical = None
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:  # more only fight for memory
        for trend in TRENDS:
            rows = list(pool.map(partial(world, trend=trend), range(n), chunksize=10))
            in_t, wf_t, haircut, halves, holds = map(np.array, zip(*rows, strict=True))
            name = "none (random walk)" if trend == 0 else f"{trend:g}"
            shares = ((in_t >= 2).mean(), (wf_t >= 2).mean(), halves.mean(), holds.mean())
            print(f"| {name} | " + " | ".join(f"{share:.1%}" for share in shares) + " |")
            if trend == 0:
                # the world nearest the median on both t's: the README's worked example
                off = np.hypot(in_t - np.median(in_t), wf_t - np.median(wf_t))
                typical = int(off.argmin())
                medians = np.median(in_t), np.median(wf_t), np.median(haircut)
    print()
    print(
        "random walk, median world: in-sample t {:.2f}, walk-forward t {:.2f}, "
        "haircut {:.4f}".format(*medians)
    )
    print(f"the world nearest those two t's: seed {typical}")


if __name__ == "__main__":
    main()
