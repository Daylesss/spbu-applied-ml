import csv
from pathlib import Path

import numpy as np

from aggregate import SEED, class_log_scores, fit_dawid_skene, generate, one_hot


def main() -> None:
    votes, gold, split, _ = generate(np.random.default_rng(SEED), extra_items=10_000)
    answers = one_hot(votes)
    control, fit = split == "control", split == "fit"
    order = np.argsort(-np.bincount(gold[control]), kind="stable")
    counts = answers.sum(axis=1)
    majority = order[counts[:, order].argmax(axis=1)]
    matrices, prior, _ = fit_dawid_skene(answers[control], gold[control], answers[fit])
    scores = class_log_scores(answers, matrices, prior)
    ds = order[scores[:, order].argmax(axis=1)]
    reversals = (majority == 2) & (ds == 0)
    for part in ("test", "fit", "control"):
        print(part, np.flatnonzero(reversals & (split == part)).tolist())

    harmed = reversals & (split == "extra") & (gold == 2)
    absolute_majority = counts[:, 2] > counts.sum(axis=1) / 2
    extra_item = np.flatnonzero(harmed & absolute_majority)[0]
    rows = []
    for item in (117, 809, 1219, extra_item):
        case_matrices, case_prior = matrices, prior
        if fit[item]:
            keep = fit & (np.arange(len(split)) != item)
            case_matrices, case_prior, _ = fit_dawid_skene(
                answers[control], gold[control], answers[keep]
            )
        workers = np.flatnonzero(votes[item] >= 0)
        labels = votes[item, workers]
        probabilities = case_matrices[workers, :, labels]
        log_votes = np.log(probabilities)
        total = np.log(case_prior) + log_votes.sum(axis=0)
        decision = order[total[order].argmax()]
        for worker, label, prob, log_vote in zip(
            workers, labels, probabilities, log_votes
        ):
            without = order[(total - log_vote)[order].argmax()]
            rows.append(
                {
                    "item": item,
                    "split": split[item],
                    "gold": gold[item],
                    "majority": majority[item],
                    "ds": decision,
                    "worker": worker,
                    "vote": label,
                    "p_vote_if_0": prob[0],
                    "p_vote_if_1": prob[1],
                    "p_vote_if_2": prob[2],
                    "odds_factor_0_over_2": prob[0] / prob[2],
                    "ds_without_vote": without,
                }
            )
    with Path("case_votes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
