import argparse
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from baselines.stopping import first_to_repeat, fixed_samples
from data.loader import Question, demo_question, load_dataset
from features.state import get_state, majority_vote
from rl.policy import Action, Policy


def policy_stop(question: Question, policy: Policy, use_diversity: bool = True, *,
                profile: Optional[str] = None) -> int:
    for t in range(1, len(question.ids)):
        action = policy.select_action(get_state(question, t, use_diversity, profile=profile))
        if Action(action) == Action.STOP:
            return t
    return len(question.ids)


def evaluate(questions: list[Question], stop: Callable[[Question], int]) -> dict:
    results = []
    for question in questions:
        t = stop(question)
        slot = majority_vote(question, t)
        correct = slot >= 0 and question.correct[slot]
        results.append((correct, t, question.tokens[:t].sum()))
    if not results:
        raise ValueError("Empty split")
    accuracy, samples, tokens = np.mean(results, axis=0)
    return dict(accuracy=float(accuracy), samples=float(samples), tokens=float(tokens))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    args = parser.parse_args()
    if args.bank:
        questions = load_dataset(args.bank, args.split)
    else:
        print("Synthetic smoke test only")
        questions = [demo_question()]
    for n in (1, 4, 8, 16):
        if n <= len(questions[0].ids):
            print(f"SC@{n}", evaluate(questions, lambda q: fixed_samples(q, n)))
    print("F2R", evaluate(questions, first_to_repeat))


if __name__ == "__main__":
    main()
