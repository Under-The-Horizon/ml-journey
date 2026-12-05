from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

# Point to week01/day01
day01_dir = Path(__file__).resolve().parent.parent / "day01"
sys.path.append(str(day01_dir))

from day01_distances import dist_vec # type: ignore

def train_val_test_split(
        X: np.ndarray,
        y: np.ndarray,
        fraction_train: tuple[float, float] = (0.6, 0.2),
        seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split the dataset into train, validation and test sets.

    Parameters
    ----------
    X : np.ndarray
        The input features.
    y : np.ndarray
        The target labels.
    fraction_train : tuple[float, float], optional
        The fraction of the dataset to use for training and validation. The default is (0.6, 0.2).
    seed : int, optional
        The random seed for reproducibility. The default is 0.

    Returns
    -------
    X_train : np.ndarray
        The training input features.
    y_train : np.ndarray
        The training target labels.
    X_val : np.ndarray
        The validation input features.
    y_val : np.ndarray
        The validation target labels.
    X_test : np.ndarray
        The test input features.
    y_test : np.ndarray
        The test target labels.
    """
    np.random.seed(seed)
    n_samples = X.shape[0]
    indices = np.random.permutation(n_samples)
    n_train = int(n_samples * fraction_train[0])
    n_val = int(n_samples * fraction_train[1])
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    return(
        X[train_indices], y[train_indices],
        X[val_indices], y[val_indices],
        X[test_indices], y[test_indices]
    )

class Standardizer:
    """Standardizes the input features by removing the mean and scaling to unit variance."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.y_train_idx: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> Standardizer:
        """Compute the mean and standard deviation of the input features."""
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        # Avoid division by zero
        self.std = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize the input features."""
        if self.mean is None or self.std is None:
            raise ValueError("Standardizer has not been fitted yet.")
        return (X - self.mean) / self.std

class KNNClassifier:
    """K-Nearest Neighbours classifier."""

    def __init__(self, k: int =3) -> None:
        if k < 1:
            raise ValueError("k must be a positive integer.")
        self.k = k
        self.X_train = np.ndarray | None
        self.y_train = np.ndarray | None
        self.classes = np.ndarray | None
        self.y_train_idx: np.ndarray | None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifier:
        """Store the training data and labels."""
        X = np.asarray(X)
        y = np.asarray(y)
        if self.k > X.shape[0]:
            raise ValueError("k cannot be greater than the number of training samples.")
        self.X_train = X.copy()
        self.y_train = y.copy()
        self.classes, self.y_train_idx = np.unique(y, return_inverse=True)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the class labels for the input features."""
        if self.X_train is None or self.y_train is None:
            raise ValueError("The classifier has not been fitted yet.")
        X = np.asarray(X)
        distances = dist_vec(X, self.X_train)
        nearest_indices = np.argpartition(distances, self.k - 1, axis=1)[:, : self.k]
        nearest_labels = self.y_train_idx[nearest_indices]
        predictions_idx = np.array([np.bincount(row).argmax() for row in nearest_labels])
        return self.classes[predictions_idx]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on the given test data and labels."""
        if self.X_train is None or self.y_train is None:
            raise ValueError("The classifier has not been fitted yet.")
        y_pred = self.predict(X)
        return np.mean(y_pred == y)

def confusion_matrix(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        n_classes: int | None       
) -> np.ndarray:
    """Compute the confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    encoded = y_true * n_classes + y_pred
    return np.bincount(encoded, minlength=n_classes * n_classes).reshape(n_classes, n_classes)