import gettext
import random
import re
from pathlib import Path

import torch

LANGUAGES = ("de", "es", "fr", "it", "nl", "pt")
WIDTH = 128
Batch = tuple[torch.Tensor, torch.Tensor]
Group = tuple[str, tuple[str, ...]]


def normalize(text: str) -> str:
    text = re.sub(r"%([0-9]+\$)?[-+#0-9.*]*[a-zA-Z]", " ", text)
    return " ".join(re.findall(r"[^\W\d_]+", text.casefold()))


def read_groups(root: Path, package: str) -> list[Group]:
    catalogs = []
    for language in LANGUAGES:
        path = root / language / "LC_MESSAGES" / f"{package}.mo"
        with path.open("rb") as stream:
            catalog = gettext.GNUTranslations(stream)._catalog
        catalogs.append(
            {
                key: normalize(value)
                for key, value in catalog.items()
                if isinstance(key, str) and key and key != value
            }
        )

    groups = []
    for key in sorted(set.intersection(*(set(c) for c in catalogs))):
        texts = tuple(c[key] for c in catalogs)
        if all(16 <= len(t) <= 180 and len(t.split()) >= 3 for t in texts):
            groups.append((normalize(key), texts))
    return groups


def unique_groups(groups: list[Group], used: set[str]) -> list[Group]:
    result = []
    for key, texts in groups:
        strings = {key, *texts}
        if len(set(texts)) != len(LANGUAGES) or strings & used:
            continue
        result.append((key, texts))
        used.update(strings)
    return result


def pack(groups: list[Group]) -> Batch:
    rows, labels = [], []
    for _, translations in groups:
        for label, text in enumerate(translations):
            values = [b + 2 for b in text.encode()[:WIDTH]]
            rows.append(values + [0] * (WIDTH - len(values)))
            labels.append(label)
    return torch.tensor(rows), torch.tensor(labels)


def load_data(root: Path, seed: int) -> tuple[Batch, Batch, torch.Tensor, Batch, Batch]:
    used: set[str] = set()
    target = unique_groups(read_groups(root, "dpkg"), used)
    source = unique_groups(read_groups(root, "apt"), used)
    if min(len(target), len(source)) < 30:
        raise ValueError("Too few translated messages in the APT or dpkg catalogs.")
    random.Random(seed).shuffle(target)
    labeled_end, pool_end, valid_end = (
        len(target) * pct // 100 for pct in (40, 70, 85)
    )
    return (
        pack(source),
        pack(target[:labeled_end]),
        pack(target[labeled_end:pool_end])[0],
        pack(target[pool_end:valid_end]),
        pack(target[valid_end:]),
    )
