"""Stopping rules for cached response sequences, with a common plurality decoder."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

from data.loader import Question
from features.state import entropy_bits


def fixed_samples(question: Question, n: int) -> int:
    if not 1 <= n <= len(question.ids) or not float(n).is_integer():
        raise ValueError("n must be within the available sampling budget")
    return int(n)


@lru_cache(maxsize=512)
def beta_confidence(first: int, second: int) -> float:
    """P(Beta(first+1, second+1) > 0.5), via the exact binomial sum."""
    n = first + second + 1
    return sum(comb(n, i) for i in range(first + 1)) / 2**n


def prefixes(ids, valid):
    """Yield winner, number of valid votes, top count, margin, entropy and Beta score."""
    counts = Counter()
    total = 0
    for slot, ok in zip(ids, valid):
        if ok:
            counts[int(slot)] += 1
            total += 1
        top = counts.most_common(2)
        winner, first = top[0] if top else (-1, 0)
        second = top[1][1] if len(top) == 2 else 0
        yield winner, total, first, first - second, entropy_bits(counts), beta_confidence(first, second)


@dataclass(frozen=True)
class Rule:
    method: str
    threshold: float

    def _stop(self, t, valid, first, margin, entropy, beta):
        """Apply the same decision to one prefix or a batch of cached prefixes."""
        if self.method == "First-to-K":
            stop = first >= self.threshold
        elif self.method == "Margin":
            stop = margin >= self.threshold
        elif self.method == "Entropy":
            stop = entropy <= self.threshold
        elif self.method == "AC":
            stop = beta >= self.threshold
        elif self.method == "Check-4":
            stop = (t == 4) & (first >= self.threshold)
        else:
            raise ValueError(f"Unknown rule: {self.method}")
        return stop & (valid >= 2)

    def steps(self, stats: np.ndarray) -> np.ndarray:
        """Select the first qualifying prefix per row, falling back to the budget."""
        n, horizon, _ = stats.shape
        if self.method == "SC":
            if not 1 <= self.threshold <= horizon or not float(self.threshold).is_integer():
                raise ValueError("Invalid fixed sampling budget")
            return np.full(n, int(self.threshold))
        _, valid, first, margin, entropy, beta = stats.transpose(2, 0, 1)
        stop = self._stop(np.arange(1, horizon + 1), valid, first, margin, entropy, beta)
        stop[:, -1] = True
        return stop.argmax(axis=1) + 1

    def __call__(self, question: Question) -> int:
        if self.method == "SC":
            return fixed_samples(question, self.threshold)
        for t, stats in enumerate(prefixes(question.ids, question.valid), start=1):
            if self._stop(t, *stats[1:]):
                return t
        return len(question.ids)


def first_to_repeat(question: Question) -> int:
    return Rule("First-to-K", 2)(question)


def experiment_rules() -> list[Rule]:
    """F2R is First-to-K with K=2. Entropy thresholds are in bits."""
    grid = {
        "SC": range(1, 17),
        "First-to-K": range(2, 9),
        "Margin": range(2, 9),
        "Entropy": (0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.95),
        "AC": (0.8, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999),
        "Check-4": (3, 4),
    }
    return [Rule(method, cutoff) for method, values in grid.items() for cutoff in values]
