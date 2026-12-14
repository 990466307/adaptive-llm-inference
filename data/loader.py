from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Question:
    ids: np.ndarray
    valid: np.ndarray
    tokens: np.ndarray
    x: np.ndarray
    sim_text: np.ndarray
    sim_hidden: np.ndarray
    correct: np.ndarray  # Indexed by answer slot, not by sampling step.


def load_dataset(path: Path, split: str) -> list[Question]:
    """Read one PGM v2 split from an input bank (e.g. qwen7b_math.npz)."""
    fields = Question.__annotations__
    with np.load(path, allow_pickle=False) as bank:
        columns = {key: bank[f"{split}.{key}"] for key in fields}
    return [
        Question(**{key: values[i] for key, values in columns.items()})
        for i in range(len(columns["ids"]))
    ]


def demo_question() -> Question:
    """Synthetic responses with one invalid answer and a change of leader."""
    similarity = np.array([
        [1.0, 0.0, 0.2, 0.1],
        [0.0, 1.0, 0.0, 0.0],
        [0.2, 0.0, 1.0, 0.6],
        [0.1, 0.0, 0.6, 1.0],
    ])
    return Question(
        ids=np.array([0, -1, 1, 1]),
        valid=np.array([True, False, True, True]),
        tokens=np.array([180, 120, 260, 210]),
        x=np.zeros((4, 3)),
        sim_text=similarity,
        sim_hidden=similarity.copy(),
        correct=np.array([False, True, False, False]),
    )
