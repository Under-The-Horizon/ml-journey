# Week 01, Day 02 — NumPy in Depth & k-NN from Scratch

## Validation Sweep (`digits`, 60/20/20 split, `seed=0`)

| k | Val Acc (Raw) | Val Acc (Standardized) |
|---:|---:|---:|
| 1 | 0.9833 | <!-- paste value --> |
| 3 | <!-- paste value --> | <!-- paste value --> |
| 5 | 0.9833 | <!-- paste value --> |
| 7 | 0.9833 | <!-- paste value --> |
| 9 | <!-- paste value --> | <!-- paste value --> |
| 15 | <!-- paste value --> | <!-- paste value --> |
| 25 | <!-- paste value --> | <!-- paste value --> |

**Selected configuration:** `k = 1`, Raw pixels (`val_acc = 0.9833`).  
*Note on ties:* The validation set has 359 samples (1 sample ≈ 0.28 percentage points, binomial standard error ≈ 0.7 points at 98%), so `k = 1`, `5`, and `7` (all `0.9833`) are statistically indistinguishable. The sweep selects `k = 1` only because it is evaluated first; k-fold cross-validation would be needed to separate them reliably.

![Train and Validation Accuracy vs k](knn_accuracy_vs_k.png)

## Final Test Evaluation (Touched Once)

- **Test Accuracy:** `0.9806`
- **Agreement with `sklearn.neighbors.KNeighborsClassifier`:** `100.00%`
- **Top Confusions:** `8 → 1` (2), `9 → 8` (1)

### Confusion Matrix & Per-Class Recall

```text
Confusion Matrix (rows=true, cols=pred):
[[39  0  0  0  0  0  0  0  0  0]
 [ 0 37  0  0  0  0  0  0  0  0]
 [ 0  0 47  0  0  0  0  0  0  0]
 [ 0  0  0 27  0  0  0  0  0  1]
 [ 0  2  0  0 40  0  0  0  0  0]
 [ 0  0  0  0  0 32  0  0  0  0]
 [ 0  1  0  0  0  0 35  0  1  0]
 [ 0  0  0  0  0  0  0 27  0  0]
 [ 0  0  0  1  0  0  0  0 29  0]
 [ 0  0  0  0  0  1  0  0  1 39]]

 Per-class recall:
  Digit 0: 1.0000
  Digit 1: 1.0000
  Digit 2: 1.0000
  Digit 3: 0.9643
  Digit 4: 0.9524
  Digit 5: 1.0000
  Digit 6: 0.9459
  Digit 7: 1.0000
  Digit 8: 0.9667
  Digit 9: 0.9512