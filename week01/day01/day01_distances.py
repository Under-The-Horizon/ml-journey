import time
import timeit
import numpy as np


def dist_loops(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances with explicit loops. Shape (n, m)."""
    nA, nB = A.shape[0], B.shape[0]
    D = np.zeros((nA, nB), dtype=np.float64)
    for i in range(nA):
        for j in range(nB):
            for k in range(A.shape[1]):
                D[i, j] += (A[i, k] - B[j, k]) ** 2
            D[i, j] = np.sqrt(D[i, j])
    return D


def dist_broadcast(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances via broadcasting to (n, m, d)."""
    D = np.sqrt(np.sum((A[:, np.newaxis, :] - B[np.newaxis, :, :]) ** 2, axis=2))
    return D


def dist_vec(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances via |a|^2 + |b|^2 - 2 a.b (matrix form)."""
    sq_dists = np.sum(A**2, axis=1)[:, np.newaxis] + np.sum(B**2, axis=1) - 2 * (A @ B.T)
    D = np.sqrt(np.maximum(sq_dists, 0.0))
    return D


def main() -> None:
    rng = np.random.default_rng(42)
    A = rng.normal(size=(500, 8))
    B = rng.normal(size=(300, 8))

    loops = dist_loops(A, B)
    broadcast = dist_broadcast(A, B)
    vectorized = dist_vec(A, B)
    if np.allclose(loops, broadcast) and np.allclose(loops, vectorized):
        print("All methods produce the same result.")

    t0 = time.perf_counter()
    dist_loops(A, B)
    t_loops = time.perf_counter() - t0

    t_bcast = min(timeit.repeat(lambda: dist_broadcast(A, B), number=20, repeat=3)) / 20
    t_vec = min(timeit.repeat(lambda: dist_vec(A, B), number=50, repeat=3)) / 50

    print(f"loops:     {t_loops:.4f} s")
    print(f"broadcast: {t_bcast * 1e3:.2f} ms  ({t_loops / t_bcast:.0f}x speedup)")
    print(f"vec:       {t_vec * 1e3:.2f} ms  ({t_loops / t_vec:.0f}x speedup)")


if __name__ == "__main__":
    main()