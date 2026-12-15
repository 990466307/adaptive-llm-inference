"""Replay a shared sampling order for all stopping rules on train and dev."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.stopping import experiment_rules, prefixes
from data.loader import Question, load_dataset
from evaluation.evaluate import evaluate, policy_stop


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "baselines"


def response_order(questions, rng):
    n = len(questions)
    horizon = len(questions[0].ids)
    order = np.broadcast_to(np.arange(horizon), (n, horizon))
    return order if rng is None else rng.permuted(order, axis=1)


def evaluate_agent_orders(questions, agent, profile, repeats=100, seed=20261214):
    """Evaluate a stateless policy on the same permutations as the baselines."""
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in range(repeats):
        reordered = []
        for q, order in zip(questions, response_order(questions, rng)):
            pair_indices = np.ix_(order, order)
            reordered.append(Question(
                ids=q.ids[order], valid=q.valid[order], tokens=q.tokens[order], x=q.x[order],
                sim_text=q.sim_text[pair_indices], sim_hidden=q.sim_hidden[pair_indices],
                correct=q.correct,  # labels refer to slots, not response positions
                truncated=None if q.truncated is None else q.truncated[order],
            ))
        metrics = evaluate(reordered, lambda q: policy_stop(q, agent, profile=profile))
        rows.append(dict(repeat=repeat, accuracy=metrics["accuracy"],
                         mean_samples=metrics["samples"], mean_tokens=metrics["tokens"]))
    return pd.DataFrame(rows)


def replay(questions, rules, rng=None):
    n = len(questions)
    order = response_order(questions, rng)

    # Cache each prefix once. Correctness is used only after choosing the stop step.
    stats = np.array([
        list(prefixes(q.ids[p], q.valid[p])) for q, p in zip(questions, order)
    ])
    tokens = np.stack([q.tokens[p] for q, p in zip(questions, order)]).cumsum(axis=1)
    labels = np.stack([q.correct for q in questions])
    rows = np.arange(n)
    for rule in rules:
        steps = rule.steps(stats)
        winner = stats[rows, steps - 1, 0].astype(int)
        correct = (winner >= 0) & labels[rows, np.maximum(winner, 0)]
        cost = tokens[rows, steps - 1]
        yield dict(method=rule.method, threshold=rule.threshold, n=n,
                   correct=int(correct.sum()), accuracy=correct.mean(),
                   mean_samples=steps.mean(), mean_tokens=cost.mean(),
                   token_saving=1 - cost.sum() / tokens[:, -1].sum())


def run(repeats=100, seed=20261214):
    rules = experiment_rules()
    original, shuffled = [], []
    for dataset in ("math", "gsm8k"):
        path = ROOT / "data" / "raw" / f"qwen7b_{dataset}.npz"
        for split in ("train", "dev"):
            questions = load_dataset(path, split)
            for result in replay(questions, rules):
                original.append(dict(dataset=dataset, split=split, **result))
            if split == "dev":
                rng = np.random.default_rng(seed)
                for i in range(repeats):
                    for result in replay(questions, rules, rng):
                        shuffled.append(dict(dataset=dataset, repeat=i, **result))

    trials = pd.DataFrame(shuffled)
    summary = trials.groupby(["dataset", "method", "threshold"], sort=False).agg(
        n=("n", "first"), repeats=("repeat", "size"),
        accuracy=("accuracy", "mean"), order_sd=("accuracy", "std"),
        mean_samples=("mean_samples", "mean"), mean_tokens=("mean_tokens", "mean"),
        token_saving=("token_saving", "mean"),
    ).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, frame in [("original", pd.DataFrame(original)), ("dev_orders", trials),
                            ("dev_summary", summary)]:
        frame.to_csv(OUT / f"{filename}.csv", index=False, float_format="%.9f")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two repeats to estimate order variation")
    summary = run(args.repeats, args.seed)
    print(f"Saved {len(summary)} validation results to {OUT}")
