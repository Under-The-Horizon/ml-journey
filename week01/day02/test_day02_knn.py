import numpy as np
from day02_knn import KNNClassifier, Standardizer, confusion_matrix, train_val_test_split

def test_split_properties() -> None:
    """Split sizes sum to n, sets are disjoint, and seeding is deterministic."""
    n = 100
    X = np.arange(n * 2, dtype=np.float64).reshape(n, 2)
    y = np.arange(n)

    X_tr, y_tr, X_val, y_val, X_te, y_te = train_val_test_split(X, y, (0.6, 0.2), seed=42)

    assert len(y_tr) == 60
    assert len(y_val) == 20
    assert len(y_te) == 20
    assert len(y_tr) + len(y_val) + len(y_te) == n

    # Disjoint and covers all elements 0..n-1
    combined = np.concatenate([y_tr, y_val, y_te])
    assert np.array_equal(np.sort(combined), np.arange(n))

    # Same seed -> identical; different seed -> different
    _, y_tr_same, _, _, _, _ = train_val_test_split(X, y, (0.6, 0.2), seed=42)
    _, y_tr_diff, _, _, _, _ = train_val_test_split(X, y, (0.6, 0.2), seed=99)
    assert np.array_equal(y_tr, y_tr_same)
    assert not np.array_equal(y_tr, y_tr_diff)

def test_standardizer_zero_mean_unit_std() -> None:
    """Standardizer produces zero mean and unit std on training data."""
    n = 100
    X = np.random.rand(n, 5) * 10 + 5  # Random data in range [5, 15)
    standardizer = Standardizer()
    standardizer.fit(X)
    X_std = standardizer.transform(X)

    assert np.allclose(np.mean(X_std, axis=0), 0, atol=1e-7)
    assert np.allclose(np.std(X_std, axis=0), 1, atol=1e-7)

def test_standardizer_constant_column_and_new_data() -> None:
    """Standardizer handles constant columns and new data correctly."""
    X_train = np.array([[1, 2, 3], [1, 5, 6], [1, 8, 9]], dtype=np.float64)  # First column is constant
    standardizer = Standardizer()
    standardizer.fit(X_train)
    X_train_std = standardizer.transform(X_train)

    # First column should be all zeros after standardization
    assert np.allclose(X_train_std[:, 0], 0)

    # New data with the same constant column
    X_new = np.array([[1, 4, 5], [1, 7, 8]], dtype=np.float64)
    X_new_std = standardizer.transform(X_new)

    # First column should still be all zeros
    assert np.allclose(X_new_std[:, 0], 0)

def test_knn_handmade_1d() -> None:
    """KNNClassifier on a simple 1D dataset."""
    X = np.array([[1], [2], [3], [4], [5]], dtype=np.float64)
    y = np.array([0, 0, 1, 1, 1])
    knn = KNNClassifier(k=3)
    knn.fit(X, y)

    # Test predictions
    assert knn.predict(np.array([[1.5]])) == 0
    assert knn.predict(np.array([[3.5]])) == 1
    assert knn.predict(np.array([[5.0]])) == 1

def test_knn_k1_memorizes_training_set() -> None:
    """k=1 evaluated on distinct training points returns exact training labels."""
    rng = np.random.default_rng(1)
    X_train = rng.normal(size=(30, 5))
    y_train = rng.integers(0, 4, size=30)

    clf = KNNClassifier(k=1).fit(X_train, y_train)
    preds = clf.predict(X_train)

    assert np.array_equal(preds, y_train)
    assert clf.score(X_train, y_train) == 1.0

def test_confusion_matrix_properties() -> None:
    """Confusion matrix is square, non-negative, and sums to n."""
    y_true = np.array([0, 1, 2, 1, 0, 2])
    y_pred = np.array([0, 2, 1, 1, 0, 2])
    cm = confusion_matrix(y_true, y_pred, n_classes=3)

    assert cm.shape[0] == cm.shape[1]
    assert np.all(cm >= 0)
    assert cm.sum() == len(y_true)