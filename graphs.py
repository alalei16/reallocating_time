import numpy as np
from scipy.sparse import coo_matrix


def sparse_graph(n, u, v):
    mat = coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)).tocsr()
    mat = mat + mat.T
    mat.setdiag(0)
    mat.eliminate_zeros()
    mat.data[:] = 1
    return mat


def regular(n, k, rng):
    if n * k % 2 or k >= n:
        raise ValueError("infeasible regular degree")
    for _ in range(100):
        stubs = np.repeat(np.arange(n), k)
        used = set()
        while len(stubs) > 0:
            rng.shuffle(stubs)
            remain = []
            for u, v in stubs.reshape(-1, 2):
                edge = (min(u, v), max(u, v))
                if u == v or edge in used:
                    remain.extend([u, v])
                else:
                    used.add(edge)
            if remain and len(remain) == len(stubs):
                nodes = np.unique(remain)
                if not any(
                    (u, v) not in used
                    for j, u in enumerate(nodes)
                    for v in nodes[j + 1 :]
                ):
                    break
            stubs = np.array(remain, dtype=int)
        else:
            edges = np.array(sorted(used))
            return sparse_graph(n, *edges.T)
    raise RuntimeError("regular generator exhausted restarts")


def graph(n, k, kind, rng):
    if kind == "Regular":
        return regular(n, k, rng)
    if kind == "ER":
        ends = np.cumsum(np.arange(n - 1, 0, -1))
        total = ends[-1]
        ids = []
        last = -1
        while last < total:
            block = last + np.cumsum(rng.geometric(k / (n - 1), n))
            ids.extend(block[block < total])
            last = block[-1]
        idx = np.array(ids, dtype=int)
        u = np.searchsorted(ends, idx, side="right")
        return sparse_graph(n, u, u + 1 + idx - np.r_[0, ends][u])
    if kind == "BA":
        m = k // 2
        u, v = np.triu_indices(m + 1, 1)
        edges = list(zip(u.tolist(), v.tolist()))
        pool = np.empty(2 * (len(edges) + n * m), int)
        pool[: 2 * len(edges)] = np.array(edges).ravel()
        size = 2 * len(edges)
        for node in range(m + 1, n):
            targets = set()
            while len(targets) < m:
                targets.add(pool[rng.integers(size)])
            new = [(node, int(t)) for t in sorted(targets)]
            edges.extend(new)
            pool[size : size + 2 * m] = np.array(new).ravel()
            size += 2 * m
        return sparse_graph(n, *np.array(edges).T)
    raise ValueError(kind)


def configuration(n, mean, shape, rng):
    if shape == 0:
        return regular(n, mean, rng)
    deg = rng.negative_binomial(shape, shape / (shape + mean), size=n)
    deg[0] += deg.sum() % 2
    stubs = np.repeat(np.arange(n), deg)
    rng.shuffle(stubs)
    return sparse_graph(n, *stubs.reshape(-1, 2).T)
