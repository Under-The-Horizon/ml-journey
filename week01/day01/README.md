# Week 01 — Day 01: Pairwise Euclidean Distances

Implements pairwise Euclidean distance computation between two point sets $A$ (`500 x 8`) and $B$ (`300 x 8`) using three methods: nested Python loops, NumPy broadcasting, and the vectorized matrix identity ($\|a\|^2 + \|b\|^2 - 2a \cdot b$) with a `NaN` guard.

## How to Run
Run the benchmark with `python week01/day01_distances.py` and the test suite with `pytest -q` from the project root.

## Timing Results
| Method | Time | Speedup |
| :--- | :--- | :--- |
| `dist_loops` | `0.8547 s` | `1x` |
| `dist_broadcast` | `12.39 ms` | `69x` |
| `dist_vec` | `1.58 ms` | `542x` |