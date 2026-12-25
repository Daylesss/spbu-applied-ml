import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import softmax

SEED = 23
CLASSES = 3
WORKERS = 38


def generate(
    rng: np.random.Generator, *, extra_items: int = 0
) -> tuple[np.ndarray, ...]:
    size = 1800
    class_probabilities = [0.49, 0.32, 0.19]
    gold = rng.choice(CLASSES, size, p=class_probabilities)
    split = np.repeat(["control", "fit", "test"], [250, 650, 900])
    rng.shuffle(split)
    difficulty = rng.beta(2, 4, size)
    skill = rng.beta(9, 2, WORKERS)
    activity = rng.lognormal(0, 0.65, WORKERS)
    bias = rng.normal(0, 0.65, WORKERS)
    if extra_items:
        extra_rng = np.random.default_rng(SEED + 1)
        gold = np.r_[gold, extra_rng.choice(CLASSES, extra_items, p=class_probabilities)]
        difficulty = np.r_[difficulty, extra_rng.beta(2, 4, extra_items)]
        split = np.concatenate((split, np.full(extra_items, "extra")))
    votes = np.full((len(gold), WORKERS), -1)
    for i, label in enumerate(gold):
        overlap = rng.choice([3, 4, 5, 6, 7], p=[0.25, 0.25, 0.30, 0.15, 0.05])
        panel = rng.choice(WORKERS, overlap, replace=False, p=activity / activity.sum())
        for worker in panel:
            if worker < 4:
                vote = rng.choice(CLASSES, p=[0.62, 0.28, 0.10])
            elif rng.random() < skill[worker] * (1 - 0.83 * difficulty[i]):
                vote = label
            else:
                alternatives = np.arange(CLASSES)
                logits = -1.6 * abs(alternatives - label) + bias[worker] * alternatives
                logits[label] = -np.inf
                vote = rng.choice(alternatives, p=softmax(logits))
            votes[i, worker] = vote
    return votes, gold, split, difficulty


def one_hot(votes: np.ndarray) -> np.ndarray:
    return (votes[:, :, None] == np.arange(CLASSES)).astype(float)


def vote_scores(answers: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (answers * weights[None, :, None]).sum(axis=1)


def worker_weights(control_votes: np.ndarray, gold: np.ndarray) -> np.ndarray:
    matches = (control_votes == gold[:, None]).sum(axis=0)
    coverage = (control_votes >= 0).sum(axis=0)
    accuracy = (matches + 1) / (coverage + CLASSES)
    return np.maximum(0, np.log((CLASSES - 1) * accuracy / (1 - accuracy)))


def class_log_scores(
    answers: np.ndarray, confusion: np.ndarray, prior: np.ndarray
) -> np.ndarray:
    scores = np.tile(np.log(prior), (len(answers), 1))
    for worker, matrix in enumerate(confusion):
        scores += answers[:, worker] @ np.log(matrix).T
    return scores


def fit_dawid_skene(
    control: np.ndarray, labels: np.ndarray, fit: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    known = np.eye(CLASSES)[labels]
    training = np.concatenate([control, fit])
    posterior = np.vstack([known, softmax(fit.sum(1), axis=1)])
    by_worker = training.transpose(1, 0, 2)
    for step in range(1, 201):
        confusion = 0.5 + np.stack(
            [posterior.T @ worker_votes for worker_votes in by_worker]
        )
        confusion /= confusion.sum(axis=2, keepdims=True)
        prior = (posterior.sum(0) + 1) / (len(training) + CLASSES)
        fit_logits = class_log_scores(fit, confusion, prior)
        updated = softmax(fit_logits, axis=1)
        change = np.max(np.abs(updated - posterior[len(known) :]))
        posterior[len(known) :] = updated
        if change < 1e-6:
            break
    return confusion, prior, step


def dawid_skene(
    control: np.ndarray, labels: np.ndarray, fit: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, int]:
    confusion, prior, steps = fit_dawid_skene(control, labels, fit)
    return class_log_scores(test, confusion, prior), steps


def evaluate(pred: np.ndarray, gold: np.ndarray) -> dict:
    cm = np.bincount(gold * CLASSES + pred, minlength=CLASSES**2).reshape(
        CLASSES, CLASSES
    )
    return {
        "accuracy": float((gold == pred).mean()),
        "macro_f1": float((2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()),
        "confusion": cm.tolist(),
    }


def agreement(votes: np.ndarray) -> tuple[float, float]:
    counts = one_hot(votes).sum(1)
    overlap = counts.sum(1)
    observed = (counts * (counts - 1)).sum() / (overlap * (overlap - 1)).sum()
    pair_marginals = (counts * (overlap - 1)[:, None]).sum(axis=0)
    expected = ((pair_marginals / pair_marginals.sum()) ** 2).sum()
    return float(observed), float((observed - expected) / (1 - expected))


def describe(votes: np.ndarray, gold: np.ndarray, difficulty: np.ndarray) -> dict:
    seen = votes >= 0
    correct = votes == gold[:, None]
    overlap = seen.sum(1)
    observed, kappa = agreement(votes)
    thresholds = np.quantile(difficulty, [0.25, 0.75])
    panels = {
        "easy_quartile": difficulty <= thresholds[0],
        "hard_quartile": difficulty >= thresholds[1],
    }
    return {
        "items": len(gold),
        "votes": int(seen.sum()),
        "workers": WORKERS,
        "true_class_counts": np.bincount(gold).tolist(),
        "vote_class_counts": np.bincount(votes[seen]).tolist(),
        "overlap_counts": {
            str(n): int((overlap == n).sum()) for n in np.unique(overlap)
        },
        "jobs_per_worker_min_median_max": np.quantile(
            seen.sum(0), [0, 0.5, 1]
        ).tolist(),
        "worker_accuracy_min_median_max": np.quantile(
            correct.sum(0) / seen.sum(0),
            [0, 0.5, 1],
        ).tolist(),
        "unanimous_fraction": float((one_hot(votes).sum(1).max(1) == overlap).mean()),
        "pair_agreement": observed,
        "chance_corrected_agreement": kappa,
        "agreement_by_difficulty": {
            name: agreement(votes[mask])[0] for name, mask in panels.items()
        },
    }


def save_data(votes: np.ndarray, gold: np.ndarray, split: np.ndarray) -> None:
    with Path("items.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["item", "split", "gold"])
        writer.writerows(zip(range(len(gold)), split, gold))
    with Path("votes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["item", "worker", "vote"])
        writer.writerows((i, w, votes[i, w]) for i, w in zip(*np.where(votes >= 0)))


def main() -> None:
    rng = np.random.default_rng(SEED)
    votes, gold, split, difficulty = generate(rng)
    save_data(votes, gold, split)
    control, fit, test = (split == name for name in ("control", "fit", "test"))
    answers = one_hot(votes)
    weights = worker_weights(votes[control], gold[control])
    scores, steps = dawid_skene(
        answers[control], gold[control], answers[fit], answers[test]
    )
    class_order = np.argsort(-np.bincount(gold[control]), kind="stable")
    methods = {
        "MV": vote_scores(answers[test], np.ones(WORKERS)),
        "WMV": vote_scores(answers[test], weights),
        "DS": scores,
    }
    predictions = {
        name: class_order[values[:, class_order].argmax(1)]
        for name, values in methods.items()
    }
    truth = gold[test]
    draws = rng.integers(len(truth), size=(2000, len(truth)))
    intervals = {}
    for first, second in combinations(methods, 2):
        delta = (predictions[second] == truth).astype(float) - (
            predictions[first] == truth
        )
        intervals[f"{second}-{first}"] = np.quantile(
            delta[draws].mean(1), [0.025, 0.975]
        ).tolist()
    results = {
        "statistics": describe(votes, gold, difficulty),
        "ds_iterations": steps,
        "test": {name: evaluate(pred, truth) for name, pred in predictions.items()},
        "paired_accuracy_delta_95pct": intervals,
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
