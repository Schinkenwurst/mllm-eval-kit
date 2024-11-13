from __future__ import annotations

import random


def bootstrap_ci(values: list[float], rounds: int = 500, alpha: float = 0.05, seed: int = 7) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)

    rng = random.Random(seed)
    means: list[float] = []
    n = len(values)

    for _ in range(rounds):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()
    low_idx = int((alpha / 2) * rounds)
    high_idx = int((1 - alpha / 2) * rounds) - 1
    low = means[max(0, min(low_idx, rounds - 1))]
    high = means[max(0, min(high_idx, rounds - 1))]
    return (round(low, 4), round(high, 4))
