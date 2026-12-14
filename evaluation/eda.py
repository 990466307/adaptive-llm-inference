"""Run python -m evaluation.eda after python -m data.download --full."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from data.loader import load_dataset
from features.state import get_state, majority_vote, vote_counts
from evaluation.eda_plots import plot_consensus, plot_diversity


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "eda"
BUDGETS = (1, 2, 3, 4, 5, 8, 16)


def question_rows(dataset, split, questions):
    bank = RAW / f"qwen7b_{dataset}.npz"
    with np.load(bank, allow_pickle=False) as data:
        ids = data[f"{split}.question_id"]
    # Link truncation flags by question ID, independent of Parquet row order.
    flags = duckdb.execute(
        """SELECT question_id, bool_or(truncated), count(DISTINCT sample_index)
           FROM read_parquet(?) WHERE split = ? AND sample_index BETWEEN 0 AND 3
           GROUP BY question_id""",
        [str(bank.with_suffix(".parquet")), split],
    ).fetchall()
    truncated = {qid: flag for qid, flag, count in flags if count == 4}
    if set(ids) != set(truncated) or len(ids) != len(truncated):
        raise ValueError(f"Unmatched records in {dataset}/{split}")

    rows = []
    for qid, question in zip(ids, questions):
        if len(question.ids) != 16 or not question.valid.all():
            raise ValueError(f"Expected 16 valid answers for {qid}")
        row = {
            "votes": max(vote_counts(question, 4).values()),
            "text": get_state(question, 4)[-1],
            "hidden": 1 - question.sim_hidden[np.triu_indices(4, k=1)].mean(),
            "truncated": truncated[qid],
        }
        for t in BUDGETS:
            slot = majority_vote(question, t)
            row[f"correct_{t}"] = question.correct[slot]
            row[f"cost_{t}"] = question.tokens[:t].sum()
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["rescued"] = ~frame.correct_4 & frame.correct_16
    frame["lost"] = frame.correct_4 & ~frame.correct_16
    return frame


def replay_orders(questions, repeats=100):
    """Shuffle within questions, reusing each order for all three policies."""
    rng = np.random.default_rng(20261214)
    ids = np.stack([q.ids for q in questions])
    costs = np.stack([q.tokens for q in questions])
    labels = np.stack([q.correct for q in questions])
    rows = []
    for repeat in range(repeats):
        order = rng.permuted(np.broadcast_to(np.arange(16), ids.shape), axis=1)
        answers = np.take_along_axis(ids, order, axis=1)
        tokens = np.take_along_axis(costs, order, axis=1).cumsum(axis=1)
        hits = {}
        for t in (4, 8, 16):
            # Count votes in response order so argmax resolves ties by first appearance.
            prefix = answers[:, :t]
            counts = (prefix[:, :, None] == prefix[:, None, :]).sum(axis=2)
            winner = prefix[np.arange(len(prefix)), counts.argmax(axis=1)]
            hits[t] = labels[np.arange(len(labels)), winner]
            if t == 4:
                stop = counts.max(axis=1) >= 3
        cost = np.where(stop, tokens[:, 3], tokens[:, 15])
        rows.append(dict(
            repeat=repeat, fixed_8=hits[8].mean(), fixed_16=hits[16].mean(),
            adaptive=np.where(stop, hits[4], hits[16]).mean(),
            tokens_8=tokens[:, 7].mean(), tokens_adaptive=cost.mean(),
            saving_vs_16=1 - cost.sum() / tokens[:, 15].sum(),
        ))
    return pd.DataFrame(rows)


def summarize(frame, group):
    return frame.groupby(group).agg(
        n=("votes", "size"), correct=("correct_4", "sum"),
        accuracy=("correct_4", "mean"), rescued=("rescued", "sum"),
        lost=("lost", "sum"), truncated_n=("truncated", "sum"),
    ).reset_index()


def budgets(frame):
    rows = []
    for t in BUDGETS:
        rows.append((f"fixed_{t}", t, frame[f"correct_{t}"], frame[f"cost_{t}"]))
    for threshold in (4, 3):
        early = frame.votes >= threshold
        correct = frame.correct_4.where(early, frame.correct_16)
        cost = frame.cost_4.where(early, frame.cost_16)
        rows.append((f"stop_at_{threshold}_of_4", np.where(early, 4, 16), correct, cost))
    return pd.DataFrame([
        dict(policy=policy, n=len(frame), correct=int(right.sum()), accuracy=right.mean(),
             mean_samples=np.mean(samples), mean_tokens=cost.mean(),
             token_saving=1 - cost.sum() / frame.cost_16.sum())
        for policy, samples, right, cost in rows
    ])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"consensus": [], "diversity": [], "cost": [], "truncation": [], "orders": []}
    for dataset in ("math", "gsm8k"):
        path = RAW / f"qwen7b_{dataset}.npz"
        train = question_rows(dataset, "train", load_dataset(path, "train"))
        dev_questions = load_dataset(path, "dev")
        dev = question_rows(dataset, "dev", dev_questions)
        tables["orders"].append(replay_orders(dev_questions).assign(dataset=dataset))
        thresholds = train.groupby("votes")[["text", "hidden"]].median()
        for split, frame in (("train", train), ("dev", dev)):
            tag = dict(dataset=dataset, split=split)
            tables["consensus"].append(summarize(frame, "votes").assign(**tag))
            tables["cost"].append(budgets(frame).assign(**tag))
            tables["truncation"].append(summarize(frame, "truncated").assign(**tag))
            for feature in ("text", "hidden"):
                cutoff = frame.votes.map(thresholds[feature])
                groups = frame.assign(high=frame[feature] > cutoff)
                summary = summarize(groups, ["votes", "high"])
                summary["train_median"] = summary.votes.map(thresholds[feature])
                tables["diversity"].append(summary.assign(feature=feature, **tag))

    results = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    for name, table in results.items():
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.8f")
    plot_consensus(results["consensus"], results["cost"], OUT)
    plot_diversity(results["diversity"], OUT)


if __name__ == "__main__":
    main()
