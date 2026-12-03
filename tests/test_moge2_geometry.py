import numpy as np
import pytest

from relight_engine.adapters.moge2 import convert_geometry
from relight_engine.confidence import relightability
from relight_engine.contracts import CameraModel
from relight_engine.geometry import backproject_depth


def test_moge_geometry_preserves_metric_depth_alignment_and_validity():
    depth = np.full((3, 4), 2.5, np.float32)
    expected = backproject_depth(depth, CameraModel(4, 4, 1.5, 1))
    mask = np.ones(depth.shape, bool)
    mask[0, 0] = False
    raw = {
        "intrinsics": np.array([[1, 0, 0.5], [0, 4 / 3, 0.5], [0, 0, 1]]),
        "depth": np.where(mask, depth, np.inf),
        "points": expected * np.array([1, -1, 1]),
        "normal": np.broadcast_to([0, -0.6, 0.8], expected.shape),
        "mask": mask,
    }
    pred = convert_geometry(raw, depth.shape)
    assert pred.depth.kind == "metric"
    np.testing.assert_array_equal(pred.validity, mask)
    np.testing.assert_array_equal(pred.depth.depth, np.where(mask, depth, 0))
    np.testing.assert_allclose(pred.points[mask], expected[mask])
    np.testing.assert_allclose(pred.normals[1, 1], [0, -0.6, -0.8])
    raw["points"][1, 1, 0] += 0.25
    with pytest.raises(ValueError, match="reproject"):
        convert_geometry(raw, depth.shape)


def test_secondary_confidence_reduces_weight_without_hiding_valid_geometry():
    valid = np.array([False, True, True])
    geometry = np.array([1.0, 0.5, 0.5])
    np.testing.assert_allclose(
        relightability(valid, geometry, [1, 0, 1], source=0),
        [0, 0.275, 0.375],
    )
    np.testing.assert_allclose(relightability(valid, geometry), [0, 0.5, 0.5])
