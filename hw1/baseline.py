import argparse
from pathlib import Path

import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from data import load_data


def decode(tokens: torch.Tensor) -> list[str]:
    return [
        bytes(b - 2 for b in row if b).decode("utf-8", errors="ignore")
        for row in tokens.tolist()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locale", type=Path, default=Path("/usr/share/locale"))
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    source, labeled, _, _, test = load_data(args.locale, args.seed)
    model = make_pipeline(
        CountVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=False),
        MultinomialNB(),
    )
    model.fit(
        decode(source[0]) + decode(labeled[0]),
        torch.cat([source[1], labeled[1]]).numpy(),
    )
    correct = (model.predict(decode(test[0])) == test[1].numpy()).sum()
    print(f"Correct: {correct}/{len(test[1])} ({correct / len(test[1]):.2%})")


if __name__ == "__main__":
    main()
