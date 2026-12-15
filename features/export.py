"""Cache train/dev states for the original sampling order without any labels."""

from pathlib import Path

import numpy as np

from data.loader import load_dataset
from features.state import FEATURE_NAMES, get_state


def export(bank: Path, split: str, target: Path):
    questions = load_dataset(bank, split, include_truncation=True)
    with np.load(bank, allow_pickle=False) as source:
        ids = source[f"{split}.question_id"]
    states = np.array([
        [get_state(q, t, profile="full") for t in range(1, len(q.ids) + 1)]
        for q in questions
    ])
    names = FEATURE_NAMES["full"]
    if states.shape[-1] != len(names) or not np.isfinite(states).all():
        raise ValueError(f"Invalid state matrix for {bank.name}/{split}")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, states=states, question_id=ids, feature_names=names)
    print(target.name, states.shape)


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "data"
    for dataset in ("math", "gsm8k"):
        for split in ("train", "dev"):
            export(data / "raw" / f"qwen7b_{dataset}.npz", split,
                   data / "processed" / f"qwen7b_{dataset}_{split}_states.npz")
