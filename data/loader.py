from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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
    truncated: Optional[np.ndarray] = None


def load_dataset(path: Path, split: str, *, include_truncation: bool = False) -> list[Question]:
    """Read one PGM v2 split from an input bank (e.g. qwen7b_math.npz)."""
    fields = ("ids", "valid", "tokens", "x", "sim_text", "sim_hidden", "correct")
    with np.load(path, allow_pickle=False) as bank:
        columns = {key: bank[f"{split}.{key}"] for key in fields}
        if include_truncation:
            columns["truncated"] = load_truncation(
                Path(path).with_suffix(".parquet"), split,
                bank[f"{split}.question_id"], columns["ids"].shape[1],
            )
    return [
        Question(**{key: values[i] for key, values in columns.items()})
        for i in range(len(columns["ids"]))
    ]


def load_truncation(path: Path, split: str, question_ids: np.ndarray, steps: int) -> np.ndarray:
    """Align the raw flag with each response, even if Parquet rows are shuffled."""
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run python -m data.download --full")
    import duckdb

    rows = duckdb.execute(
        """SELECT question_id, sample_index, truncated
           FROM read_parquet(?) WHERE split = ?""", [str(path), split],
    ).fetchall()
    index = {qid: i for i, qid in enumerate(question_ids)}
    flags = np.full((len(question_ids), steps), -1, dtype=np.int8)
    for qid, t, flag in rows:
        if qid not in index or not 0 <= t < steps or flag is None:
            raise ValueError(f"Invalid truncation record: {qid}, {t}")
        if flags[index[qid], t] != -1:
            raise ValueError(f"Duplicate truncation record: {qid}, {t}")
        flags[index[qid], t] = flag
    if (flags == -1).any():
        raise ValueError(f"Incomplete truncation data for {split}")
    return flags.astype(bool)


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
