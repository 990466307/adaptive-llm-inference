from collections import Counter
from math import log2
from typing import Optional

import numpy as np

from data.loader import Question


BASIC = ("progress", "top_share", "unique_count", "tokens_k", "margin_share", "entropy_bits")
CONFIDENCE = BASIC + ("mean_bottom10_confidence", "min_window_confidence")
DIVERSITY = CONFIDENCE + ("text_distance", "hidden_distance", "same_answer_text_distance")
FEATURE_NAMES = {
    "basic": BASIC,
    "confidence": CONFIDENCE,
    "diversity": DIVERSITY,
    "full": DIVERSITY + ("truncated_share",),
}


def entropy_bits(counts: Counter) -> float:
    total = sum(counts.values())
    return -sum((n / total) * log2(n / total) for n in counts.values() if n)


def vote_counts(question: Question, t: int) -> Counter:
    if not 1 <= t <= len(question.ids):
        raise ValueError("t must be the number of responses already seen")
    observed = question.ids[:t][question.valid[:t]]
    return Counter(observed.tolist())


def majority_vote(question: Question, t: int) -> int:
    """Break ties in order of first valid appearance. -1 means no valid vote."""
    counts = vote_counts(question, t)
    return counts.most_common(1)[0][0] if counts else -1


def _distance(values: np.ndarray, mask: np.ndarray) -> float:
    usable = mask & np.isfinite(values)
    return 1 - values[usable].mean() if usable.any() else 0.0


def get_state(question: Question, t: int, use_diversity: bool = True, *,
              profile: Optional[str] = None) -> np.ndarray:
    """Encode only the observed prefix. No profile preserves the original 4/5 inputs."""
    if profile is not None and profile not in FEATURE_NAMES:
        raise ValueError(f"Unknown state profile: {profile}")
    counts = vote_counts(question, t)
    valid_votes = sum(counts.values())
    first, second = (sorted(counts.values(), reverse=True) + [0, 0])[:2]
    top_share = first / max(1, valid_votes)
    state = [t / len(question.ids), top_share, len(counts), question.tokens[:t].sum() / 1000]
    if profile is not None:
        state.extend([(first - second) / max(1, valid_votes), entropy_bits(counts)])
    if profile in ("confidence", "diversity", "full"):
        # x columns are bottom10_confidence, lowest_confidence and log_generated_tokens.
        state.extend([question.x[:t, 0].mean(), question.x[:t, 1].min()])
    if profile in ("diversity", "full") or (profile is None and use_diversity):
        rows, cols = np.triu_indices(t, k=1)
        valid = question.valid[rows] & question.valid[cols]
        text = question.sim_text[rows, cols]
        state.append(_distance(text, valid))
        if profile is not None:
            same_answer = question.ids[rows] == question.ids[cols]
            state.append(_distance(question.sim_hidden[rows, cols], valid))
            state.append(_distance(text, valid & same_answer))
    if profile == "full":
        if question.truncated is None:
            raise ValueError("Load the full profile with include_truncation=True")
        state.append(question.truncated[:t].mean())
    return np.asarray(state, dtype=np.float32)
