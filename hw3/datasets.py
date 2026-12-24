import unicodedata

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

DIM = 24
TRAIN_PER_GROUP = 72
TEST_PER_GROUP = 24
BLOCKS = [
    (0x2190, 0x21FF),
    (0x1FA00, 0x1FA6F),
    (0x1D100, 0x1D1FF),
    (0x2500, 0x257F),
    (0x25A0, 0x25FF),
    (0x1F030, 0x1F09F),
]


def text_vectors(rng: np.random.Generator, seed: int) -> tuple[np.ndarray, np.ndarray]:
    train, test = [], []
    for low, high in BLOCKS:
        names = [
            name for i in range(low, high + 1) if (name := unicodedata.name(chr(i), ""))
        ]
        chosen = rng.choice(names, size=TRAIN_PER_GROUP + TEST_PER_GROUP, replace=False)
        train.extend(chosen[:TRAIN_PER_GROUP])
        test.extend(chosen[TRAIN_PER_GROUP:])
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
    svd = TruncatedSVD(n_components=DIM, random_state=seed)
    x_train = normalize(svd.fit_transform(vectorizer.fit_transform(train)))
    x_test = normalize(svd.transform(vectorizer.transform(test)))
    return x_train, x_test


def datasets(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    train_labels = np.repeat(np.arange(len(BLOCKS)), TRAIN_PER_GROUP)
    test_labels = np.repeat(np.arange(len(BLOCKS)), TEST_PER_GROUP)
    centers = rng.normal(size=(len(BLOCKS), DIM))
    text_train, text_test = text_vectors(rng, seed)
    pairs = {
        "gaussian": (
            rng.normal(size=(len(train_labels), DIM)),
            rng.normal(size=(len(test_labels), DIM)),
        ),
        "unicode": (text_train, text_test),
        "centers": (
            centers[train_labels] + rng.normal(0, 0.22, size=(len(train_labels), DIM)),
            centers[test_labels] + rng.normal(0, 0.22, size=(len(test_labels), DIM)),
        ),
    }
    result = {}
    for name, (train, test) in pairs.items():
        permutation = rng.permutation(DIM)
        center, scale = train.mean(0), np.sqrt(train.var(0).mean())
        train = (train - center)[:, permutation] / scale
        test = (test - center)[:, permutation] / scale
        silhouette = (
            None if name == "gaussian" else float(silhouette_score(test, test_labels))
        )
        result[name] = train, test, silhouette
    return result
