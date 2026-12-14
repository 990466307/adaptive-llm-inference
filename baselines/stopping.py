from data.loader import Question
from features.state import vote_counts


def fixed_samples(question: Question, n: int) -> int:
    if not 1 <= n <= len(question.ids):
        raise ValueError("n must be within the available sampling budget")
    return n


def first_to_repeat(question: Question) -> int:
    for t in range(2, len(question.ids) + 1):
        if max(vote_counts(question, t).values(), default=0) >= 2:
            return t
    return len(question.ids)
