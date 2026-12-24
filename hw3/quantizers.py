from itertools import combinations, product

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

N_BOOKS = 4
BOOK_SIZE = 8
Edge = tuple[int, int]
EDGES = list(combinations(range(N_BOOKS), 2))
CODE_GRID = np.array(list(product(range(BOOK_SIZE), repeat=N_BOOKS)))


def reconstruct(books: np.ndarray, codes: np.ndarray) -> np.ndarray:
    return books[np.arange(N_BOOKS), codes].sum(axis=1)


def product_quantize(
    train: np.ndarray, test: np.ndarray, seed: int
) -> tuple[np.ndarray, ...]:
    books = np.zeros((N_BOOKS, BOOK_SIZE, train.shape[1]))
    train_codes, test_codes = [], []
    for m, dims in enumerate(np.array_split(np.arange(train.shape[1]), N_BOOKS)):
        model = KMeans(BOOK_SIZE, n_init=5, random_state=seed + m).fit(train[:, dims])
        books[m][:, dims] = model.cluster_centers_
        train_codes.append(model.labels_)
        test_codes.append(model.predict(test[:, dims]))
    return books, np.column_stack(train_codes), np.column_stack(test_codes)


def code_indicators(codes: np.ndarray) -> np.ndarray:
    return np.eye(BOOK_SIZE)[codes].reshape(len(codes), -1)


def additive_codes(x: np.ndarray, books: np.ndarray) -> np.ndarray:
    candidates = reconstruct(books, CODE_GRID)
    return CODE_GRID[cdist(x, candidates, "sqeuclidean").argmin(1)]


def additive_quantize(
    train: np.ndarray, test: np.ndarray, initial: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    codes = initial.copy()
    for _ in range(20):
        weights = np.linalg.lstsq(code_indicators(codes), train, rcond=1e-10)[0]
        books = weights.reshape(N_BOOKS, BOOK_SIZE, -1)
        updated = additive_codes(train, books)
        if np.array_equal(codes, updated):
            break
        codes = updated
    return books, additive_codes(test, books)


def rooted_edges(edges: list[Edge]) -> list[Edge]:
    neighbors = [[] for _ in range(N_BOOKS)]
    for left, right in edges:
        neighbors[left].append(right)
        neighbors[right].append(left)
    order = []
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for child in neighbors[node]:
            if child not in seen:
                seen.add(child)
                order.append((node, child))
                stack.append(child)
    return order


def spanning_trees() -> list[np.ndarray]:
    trees = []
    for ids in combinations(range(len(EDGES)), N_BOOKS - 1):
        edges = [EDGES[i] for i in ids]
        if len(rooted_edges(edges)) == N_BOOKS - 1:
            trees.append(np.array(ids))
    return trees


TREES = spanning_trees()


def fit_tree(train: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, list[Edge]]:
    weights, errors = [], []
    for left, right in EDGES:
        matrix = code_indicators(codes[:, [left, right]])
        pair = np.linalg.lstsq(matrix, train, rcond=1e-10)[0]
        weights.append(pair.reshape(2, BOOK_SIZE, -1))
        errors.append(((train - matrix @ pair) ** 2).sum(0))
    losses = np.asarray(errors)
    best = min(TREES, key=lambda ids: losses[ids].min(axis=0).sum())
    cheapest_in_tree = losses[best].argmin(axis=0)
    assignment = best[cheapest_in_tree]
    books = np.zeros((N_BOOKS, BOOK_SIZE, train.shape[1]))
    for edge_id in best:
        dims = assignment == edge_id
        for side, vertex in enumerate(EDGES[edge_id]):
            books[vertex][:, dims] = weights[edge_id][side][:, dims]
    return books, [EDGES[i] for i in best]


def tree_codes(x: np.ndarray, books: np.ndarray, edges: list[Edge]) -> np.ndarray:
    order = rooted_edges(edges)
    # Squared distance has one term per book and one interaction per tree edge.
    costs = [(book**2).sum(axis=1) - 2 * x @ book.T for book in books]
    best_child = {}
    for parent, child in reversed(order):
        interaction = 2 * books[parent] @ books[child].T
        options = costs[child][:, None, :] + interaction
        costs[parent] += options.min(axis=2)
        best_child[child] = options.argmin(axis=2)

    codes = np.zeros((len(x), N_BOOKS), dtype=int)
    codes[:, 0] = costs[0].argmin(axis=1)
    for parent, child in order:
        codes[:, child] = best_child[child][np.arange(len(x)), codes[:, parent]]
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
