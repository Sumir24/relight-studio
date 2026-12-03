import pytest

pytest.importorskip("lpips")
pytest.importorskip("skimage")

import numpy as np

from eval.metrics import edge_halo, rgb_errors


def test_halo_measures_boundary_crossing_and_ignores_interior_gradient():
    edit = np.array([[False, True, True], [False, True, True]])
    error = np.broadcast_to(np.array([0.0, 0.3, 0.9], np.float32)[None, :, None], (2, 3, 3))
    np.testing.assert_allclose(edge_halo(error, edit), 0.3)
    assert edge_halo(error, np.ones_like(edit)) is None
    np.testing.assert_allclose(rgb_errors(np.array([0.0, 0.5], np.float32)), (0.25, np.sqrt(0.125)))
