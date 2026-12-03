import numpy as np

rng=np.random.default_rng(42)

# Easy
X=rng.normal(5, 2, size=(100, 3))
X_std = (X - X.mean(axis=0)) / X.std(axis=0)

assert np.allclose(X_std.mean(axis=0), 0.0)
assert np.allclose(X_std.std(axis=0), 1.0)

print("Easy passed — mean:", X_std.mean(axis=0).round(6), "std:", X_std.std(axis=0).round(6))

# Medium
y = np.array([0, 2, 1, 2])
K = 3
one_hot = np.eye(K, dtype=int)[y]

assert one_hot.shape == (len(y), K)
assert np.all(one_hot.sum(axis=1) == 1)
assert np.all(one_hot[np.arange(len(y)), y] == 1)
print("Medium passed:\n", one_hot)

# Hard
def softmax(Z: np.ndarray) -> np.ndarray:
    """Row-wise softmax with max-shift for numerical stability."""
    shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)
Z = np.array([[1000.0, 1001.0, 1002.0]])
probs = softmax(Z)

assert probs.shape == Z.shape
assert not np.isnan(probs).any() and not np.isinf(probs).any()
assert np.allclose(probs.sum(axis=1), 1.0)
print("Hard passed:\n", probs)