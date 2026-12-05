from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier

from day02_knn import KNNClassifier, Standardizer, confusion_matrix, train_val_test_split


def main() -> None:
    """Execute the validation sweep, test evaluation, plotting, and sklearn check."""
    # 1. Load data and inspect class balance
    X, y = load_digits(return_X_y=True)
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Class counts:  {np.bincount(y)}\n")

    # 2. Seeded 60/20/20 split
    X_tr, y_tr, X_val, y_val, X_te, y_te = train_val_test_split(
        X, y, fraction_train=(0.6, 0.2), seed=0
    )

    # 3. Leakage-free standardization (fit on train only)
    scaler = Standardizer().fit(X_tr)
    X_tr_std = scaler.transform(X_tr)
    X_val_std = scaler.transform(X_val)
    X_te_std = scaler.transform(X_te)

    # 4. Validation sweep over k and scaling
    k_values = [1, 3, 5, 7, 9, 15, 25]
    raw_train_accs, raw_val_accs = [], []
    std_train_accs, std_val_accs = [], []

    print(f"{'k':>3} | {'Val Acc (Raw)':>14} | {'Val Acc (Std)':>14}")
    print("-" * 39)

    best_val_acc = -1.0
    best_cfg: tuple[int, bool] = (1, False)  # (k, use_std)

    for k in k_values:
        clf_raw = KNNClassifier(k=k).fit(X_tr, y_tr)
        tr_raw = clf_raw.score(X_tr, y_tr)
        val_raw = clf_raw.score(X_val, y_val)
        raw_train_accs.append(tr_raw)
        raw_val_accs.append(val_raw)

        clf_std = KNNClassifier(k=k).fit(X_tr_std, y_tr)
        tr_std = clf_std.score(X_tr_std, y_tr)
        val_std = clf_std.score(X_val_std, y_val)
        std_train_accs.append(tr_std)
        std_val_accs.append(val_std)

        print(f"{k:>3} | {val_raw:>14.4f} | {val_std:>14.4f}")

        if val_raw > best_val_acc:
            best_val_acc = val_raw
            best_cfg = (k, False)
        if val_std > best_val_acc:
            best_val_acc = val_std
            best_cfg = (k, True)

    best_k, use_std = best_cfg
    scaling_label = "Standardized" if use_std else "Raw"
    print(f"\nBest config on validation: k={best_k}, scaling={scaling_label} (val acc={best_val_acc:.4f})")

    # 5. Save train vs validation accuracy plot
    plot_path = Path(__file__).resolve().parent / "knn_accuracy_vs_k.png"
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, raw_train_accs, "o--", label="Train (Raw)")
    plt.plot(k_values, raw_val_accs, "o-", label="Val (Raw)")
    plt.plot(k_values, std_train_accs, "s--", label="Train (Std)")
    plt.plot(k_values, std_val_accs, "s-", label="Val (Std)")
    plt.xlabel("k (number of neighbours)")
    plt.ylabel("Accuracy")
    plt.title("k-NN Digits: Train & Validation Accuracy vs k")
    plt.xticks(k_values)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved plot to {plot_path.name}")

    # 6. Evaluate chosen config on test set ONCE
    X_tr_best = X_tr_std if use_std else X_tr
    X_te_best = X_te_std if use_std else X_te

    final_clf = KNNClassifier(k=best_k).fit(X_tr_best, y_tr)
    y_pred = final_clf.predict(X_te_best)
    test_acc = float(np.mean(y_pred == y_te))
    print(f"\nFinal Test Accuracy (touched once): {test_acc:.4f}")

    # 7. Confusion matrix, per-class recall, and top-3 off-diagonal errors
    n_classes = 10
    cm = confusion_matrix(y_te, y_pred, n_classes=n_classes)
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm)

    recalls = np.diag(cm) / cm.sum(axis=1)
    print("\nPer-class recall:")
    for digit, rec in enumerate(recalls):
        print(f"  Digit {digit}: {rec:.4f}")

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_top3 = np.argsort(cm_off.ravel())[::-1][:3]
    print("\nTop 3 confusions (true -> predicted : count):")
    for idx in flat_top3:
        true_cls, pred_cls = divmod(int(idx), n_classes)
        count = cm_off[true_cls, pred_cls]
        if count > 0:
            print(f"  {true_cls} -> {pred_cls} : {count}")

    # 8. Cross-check against scikit-learn
    sk_clf = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean").fit(X_tr_best, y_tr)
    sk_pred = sk_clf.predict(X_te_best)
    agreement = float(np.mean(y_pred == sk_pred))
    print(f"\nAgreement with scikit-learn KNeighborsClassifier: {agreement * 100:.2f}%")


if __name__ == "__main__":
    main()