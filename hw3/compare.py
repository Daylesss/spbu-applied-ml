import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from datasets import datasets
from quantizers import additive_quantize, product_quantize, reconstruct, tree_quantize


def compare(seed: int) -> list[dict]:
    rows = []
    for name, (train, test, silhouette) in datasets(seed).items():
        product_books, initial, test_codes = product_quantize(train, test, seed)
        representations = {
            "product": (product_books, test_codes),
            "additive": additive_quantize(train, test, initial),
            "tree": tree_quantize(train, test, initial),
        }
        for method, (books, codes) in representations.items():
            error = float(np.mean((test - reconstruct(books, codes)) ** 2))
            rows.append(
                {
                    "seed": seed,
                    "dataset": name,
                    "method": method,
                    "mse": error,
                    "relative_mse": error / np.mean(test**2),
                    "silhouette": silhouette,
                }
            )
    return rows


def main() -> None:
    with threadpool_limits(limits=1):
        rows = [row for seed in (17, 29, 47) for row in compare(seed)]
    with Path("results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
