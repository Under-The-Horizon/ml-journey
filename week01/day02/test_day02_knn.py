from __future__ import annotations

import numpy as np
import pytest
from day02_knn import KNNClassifier, Standardizer, confusion_matrix, train_val_test_split


def test_split_properties() -> None:
    """Split sizes sum to n, sets are disjoint, and seeding is deterministic."""
    n = 100
    X = np.arange(n * 2, dtype=np.float64).reshape(n, 2)
    y = np.arange(n)

    X_tr, y_tr, X_val, y_val, X_te, y_te = train_val_test_split(
        X, y, fractions=(0.6, 0.2), seed=42
    )

    assert len(y_tr) == 60
    assert len(y_val) == 20
    assert len(y_te) == 20
    assert len(y_tr) + len(y_val) + len(y_te) == n

    combined = np.concatenate([y_tr, y_val, y_te])
    assert np.array_equal(np.sort(combined), np.arange(n))

    _, y_tr_same, _, _, _, _ = train_val_test_split(X, y, fractions=(0.6, 0.2), seed=42)
    _, y_tr_diff, _, _, _, _ = train_val_test_split(X, y, fractions=(0.6, 0.2), seed=99)
    assert np.array_equal(y_tr, y_tr_same)
    assert not np.array_equal(y_tr, y_tr_diff)


def test_standardizer_zero_mean_unit_std() -> None:
    """Non-constant columns have mean ~0 and std ~1 after fit and transform."""
    rng = np.random.default_rng(0)
    X = rng.normal(loc=5.0, scale=3.0, size=(200, 4))

    scaler = Standardizer().fit(X)
    X_std = scaler.transform(X)

    assert np.allclose(X_std.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(X_std.std(axis=0), 1.0, atol=1e-7)


def test_standardizer_constant_column_and_new_data() -> None:
    """Constant columns stay finite, and transform() uses training mean/std on new data."""
    X_train = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    scaler = Standardizer().fit(X_train)

    X_train_std = scaler.transform(X_train)
    assert np.all(np.isfinite(X_train_std))
    assert np.allclose(X_train_std[:, 1], 0.0)

    X_new = np.array([[7.0, 5.0]])
    X_new_std = scaler.transform(X_new)
    expected_col0 = (7.0 - 3.0) / np.std([1.0, 3.0, 5.0])
    assert np.isclose(X_new_std[0, 0], expected_col0)
    assert np.isclose(X_new_std[0, 1], 0.0)


def test_unfitted_raises_value_error() -> None:
    """Calling transform/predict/score before fit() raises ValueError."""
    X = np.array([[1.0, 2.0]])
    y = np.array([0])

    with pytest.raises(ValueError):
        Standardizer().transform(X)

    with pytest.raises(ValueError):
        KNNClassifier(k=1).predict(X)

    with pytest.raises(ValueError):
        KNNClassifier(k=1).score(X, y)


def test_knn_handmade_1d() -> None:
    """Tiny hand-made dataset: 0.0 -> class 0, 10.0 -> class 1; checks shape and dtype."""
    X_train = np.array([[0.0], [10.0]])
    y_train = np.array([0, 1])

    clf = KNNClassifier(k=1).fit(X_train, y_train)
    preds = clf.predict(np.array([[1.0], [9.0]]))

    assert preds.shape == (2,)
    assert np.issubdtype(preds.dtype, np.integer)
    assert np.array_equal(preds, np.array([0, 1]))


def test_knn_k1_memorizes_training_set() -> None:
    """k=1 evaluated on distinct training points returns exact training labels."""
    rng = np.random.default_rng(1)
    X_train = rng.normal(size=(30, 5))
    y_train = rng.integers(0, 4, size=30)

    clf = KNNClassifier(k=1).fit(X_train, y_train)
    preds = clf.predict(X_train)

    assert preds.shape == y_train.shape
    assert np.issubdtype(preds.dtype, np.integer)
    assert np.array_equal(preds, y_train)
    assert clf.score(X_train, y_train) == 1.0


def test_confusion_matrix_properties() -> None:
    """Confusion matrix sums to n and its trace equals the number of correct predictions."""
    y_true = np.array([0, 1, 2, 1, 0, 2])
    y_pred = np.array([0, 2, 1, 1, 0, 2])

    cm = confusion_matrix(y_true, y_pred, n_classes=3)

    assert cm.shape == (3, 3)
    assert cm.sum() == len(y_true)
    assert np.trace(cm) == int(np.sum(y_true == y_pred))