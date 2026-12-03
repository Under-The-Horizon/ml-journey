import numpy as np
from day01_distances import dist_broadcast, dist_loops, dist_vec


def _make_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    A = rng.normal(size=(500, 8))
    B = rng.normal(size=(300, 8))
    return A, B


def test_output_shapes() -> None:
    A, B = _make_data()
    assert dist_loops(A, B).shape == (500, 300)
    assert dist_broadcast(A, B).shape == (500, 300)
    assert dist_vec(A, B).shape == (500, 300)


def test_methods_agree() -> None:
    A, B = _make_data()
    ref = dist_loops(A, B)
    assert np.allclose(dist_broadcast(A, B), ref)
    assert np.allclose(dist_vec(A, B), ref)


def test_self_distance_no_nan_and_zero_diag() -> None:
    A, _ = _make_data()
    D = dist_vec(A, A)
    assert not np.isnan(D).any()
    assert np.allclose(np.diag(D), 0.0, atol=1e-6)


def test_hand_checkable_3_4_5() -> None:
    A = np.array([[0.0, 0.0]])
    B = np.array([[3.0, 4.0]])
    for fn in (dist_loops, dist_broadcast, dist_vec):
        D = fn(A, B)
        assert D.shape == (1, 1)
        assert np.isclose(D[0, 0], 5.0)