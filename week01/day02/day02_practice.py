from __future__ import annotations
import numpy as np

def exercise_easy(M: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Replace negative with 0 on copy, count replacement and get row argmax."""
    M_clipped = np.where( M < 0, 0, M)
    count_replaced = np.sum(M < 0)
    row_argmax = np.argmax(M_clipped, axis=1)
    return M_clipped, count_replaced, row_argmax

def exercise_medium(S: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Extract true-class scores and compute top-1 accuracy."""
    true_class_scores = S[np.arange(S.shape[0]), y]
    top1_accuracy = np.mean(np.argmax(S, axis=1) == y)
    return true_class_scores, top1_accuracy

def exercise_hard(X: np.ndarray, w: int) -> np.ndarray:
    """Compute 1-D moving average with window w using np.cumsum (O(n) time)."""
    cumsum = np.cumsum(np.insert(X, 0, 0)) 
    moving_avg = (cumsum[w:] - cumsum[:-w]) / w
    return moving_avg

if __name__ == "__main__":
    # --- Easy check ---
    M = np.array([[3, -1, 4], [1, 5, -9], [-2, -6, 5]])
    M_orig = M.copy()
    M_clipped, count, row_max_idx = exercise_easy(M)

    assert np.array_equal(M, M_orig)
    assert not np.shares_memory(M, M_clipped)
    assert count == int((M < 0).sum()) == 4
    assert np.array_equal(row_max_idx, np.array([2, 1, 2]))
    print("Easy passed:", count, row_max_idx)

    # --- Medium check (4x3 hand-made example) ---
    S = np.array([
        [0.1, 0.7, 0.2],  # argmax=1, y=1 (correct)
        [0.8, 0.1, 0.1],  # argmax=0, y=2 (wrong)
        [0.2, 0.3, 0.5],  # argmax=2, y=2 (correct)
        [0.6, 0.4, 0.0],  # argmax=0, y=0 (correct)
    ])
    y = np.array([1, 2, 2, 0])
    true_scores, acc = exercise_medium(S, y)

    assert true_scores.shape == (4,)
    assert np.allclose(true_scores, [0.7, 0.1, 0.5, 0.6])
    assert np.isclose(acc, 0.75)
    print("Medium passed:", true_scores, acc)

    # --- Hard check ---
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    w = 3
    ma = exercise_hard(x, w)
    expected = np.convolve(x, np.ones(w) / w, mode="valid")

    assert len(ma) == len(x) - w + 1
    assert np.allclose(ma, expected)
    print("Hard passed:", ma)