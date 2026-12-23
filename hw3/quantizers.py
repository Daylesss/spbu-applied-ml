from itertools import combinations, product

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

M = 4
K = 8
EDGES = list(combinations(range(M), 2))
GRID = np.array(list(product(range(K), repeat=M)))


def reconstruct(books: np.ndarray, codes: np.ndarray) -> np.ndarray:
    return books[np.arange(M), codes].sum(axis=1)


def product_quantize(
    train: np.ndarray, test: np.ndarray, seed: int
) -> tuple[np.ndarray, ...]:
    books = np.zeros((M, K, train.shape[1]))
    train_codes, test_codes = [], []
    for m, dims in enumerate(np.array_split(np.arange(train.shape[1]), M)):
        model = KMeans(K, n_init=5, random_state=seed + m).fit(train[:, dims])
        books[m][:, dims] = model.cluster_centers_
        train_codes.append(model.labels_)
        test_codes.append(model.predict(test[:, dims]))
    return books, np.column_stack(train_codes), np.column_stack(test_codes)


def design(codes: np.ndarray) -> np.ndarray:
    return np.eye(K)[codes].reshape(len(codes), -1)


def additive_codes(x: np.ndarray, books: np.ndarray) -> np.ndarray:
    candidates = reconstruct(books, GRID)
    return GRID[cdist(x, candidates, "sqeuclidean").argmin(1)]


def additive_quantize(
    train: np.ndarray, test: np.ndarray, initial: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    codes = initial.copy()
    for _ in range(20):
        weights = np.linalg.lstsq(design(codes), train, rcond=1e-10)[0]
        books = weights.reshape(M, K, -1)
        updated = additive_codes(train, books)
        if np.array_equal(codes, updated):
            break
        codes = updated
    return books, additive_codes(test, books)


def is_tree(edge_ids: tuple[int, ...]) -> bool:
    reached = {0}
    for _ in range(M - 1):
        for i in edge_ids:
            left, right = EDGES[i]
            if left in reached or right in reached:
                reached.update((left, right))
    return len(reached) == M


TREES = [tree for tree in combinations(range(len(EDGES)), M - 1) if is_tree(tree)]


def fit_tree(train: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, list]:
    weights, errors = [], []
    for left, right in EDGES:
        matrix = design(codes[:, [left, right]])
        pair = np.linalg.lstsq(matrix, train, rcond=1e-10)[0]
        weights.append(pair.reshape(2, K, -1))
        errors.append(((train - matrix @ pair) ** 2).sum(0))
    losses = np.asarray(errors)
    best = min(TREES, key=lambda ids: losses[list(ids)].min(0).sum())
    assignment = np.asarray(best)[losses[list(best)].argmin(0)]
    books = np.zeros((M, K, train.shape[1]))
    for edge_id in best:
        dims = assignment == edge_id
        for side, vertex in enumerate(EDGES[edge_id]):
            books[vertex][:, dims] = weights[edge_id][side][:, dims]
    return books, [EDGES[i] for i in best]


def tree_codes(x: np.ndarray, books: np.ndarray, edges: list) -> np.ndarray:
    order = [0]
    parent = {}
    for node in order:
        for a, b in edges:
            if node in (a, b):
                neighbor = b if node == a else a
                if neighbor not in order:
                    parent[neighbor] = node
                    order.append(neighbor)
    cost = [(b * b).sum(1) - 2 * x @ b.T for b in books]
    backtrack = {}
    for child in reversed(order[1:]):
        p = parent[child]
        pair = 2 * books[p] @ books[child].T
        options = cost[child][:, None, :] + pair
        cost[p] += options.min(axis=2)
        backtrack[child] = options.argmin(axis=2)
    codes = np.zeros((len(x), M), dtype=int)
    codes[:, 0] = cost[0].argmin(1)
    for child in order[1:]:
        codes[:, child] = backtrack[child][np.arange(len(x)), codes[:, parent[child]]]
    return codes


def tree_quantize(
    train: np.ndarray, test: np.ndarray, initial: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    codes = initial.copy()
    for _ in range(20):
        books, edges = fit_tree(train, codes)
        updated = tree_codes(train, books, edges)
        if np.array_equal(codes, updated):
            break
        codes = updated
    return books, tree_codes(test, books, edges)
