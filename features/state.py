from collections import Counter

import numpy as np

from data.loader import Question


def vote_counts(question: Question, t: int) -> Counter:
    if not 1 <= t <= len(question.ids):
        raise ValueError("t must be the number of responses already seen")
    observed = question.ids[:t][question.valid[:t]]
    return Counter(observed.tolist())


def majority_vote(question: Question, t: int) -> int:
    """Break ties in order of first valid appearance. -1 means no valid vote."""
    counts = vote_counts(question, t)
    return counts.most_common(1)[0][0] if counts else -1


def get_state(question: Question, t: int, use_diversity: bool = True) -> np.ndarray:
    """Only use information available after t responses."""
    counts = vote_counts(question, t)
    valid_votes = sum(counts.values())
    top_share = max(counts.values(), default=0) / max(1, valid_votes)
    state = [t / len(question.ids), top_share, len(counts), question.tokens[:t].sum() / 1000]
    if use_diversity:
        rows, cols = np.triu_indices(t, k=1)
        pairs = question.sim_text[rows, cols]
        usable = question.valid[rows] & question.valid[cols] & np.isfinite(pairs)
        state.append(1 - pairs[usable].mean() if usable.any() else 0.0)
    return np.asarray(state, dtype=np.float32)
