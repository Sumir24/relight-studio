import numpy as np

from relight_engine.contracts import CameraModel, EngineSettings, Light, LightingRig, SceneBuffers
from relight_engine.geometry import backproject_depth
from relight_engine.lighting import evaluate_rig


def test_ring_rim_and_hemisphere_have_spatial_response():
    depth = np.full((5, 9), 2.0, np.float32)
    camera = CameraModel(10, 10, 4, 2)
    scene = SceneBuffers(np.full((5, 9, 3), 0.5, np.float32), depth, np.ones_like(depth), np.ones_like(depth), "metric")
    points = backproject_depth(depth, camera)
    normals = np.broadcast_to(np.array([0, 0, -1], np.float32), points.shape).copy()
    settings = EngineSettings()

    def diffuse(light):
        light.validate()
        rig = LightingRig(ambient_strength=0, lights=(light,))
        return evaluate_rig(scene, camera, points, normals, rig, settings)[0]

    ring = diffuse(Light("ring", "ring", direction=(0, 0, 1), position=(0, 0, 0.6), radius=0.3, samples=12, casts_shadows=False))
    np.testing.assert_allclose(ring[:, :4], ring[:, -1:-5:-1], rtol=1e-6)
    assert ring[2, 4, 0] > ring[2, 0, 0] > 0
    assert np.all(diffuse(Light("front", "hemisphere", direction=(0, 0, -1))) > 0)
    assert not diffuse(Light("back", "hemisphere", direction=(0, 0, 1))).any()
    normals[:, :4] = (0.8, 0, -0.6)
    rim = diffuse(Light("rim", "rim", direction=(0.8, 0, -0.6), casts_shadows=False))
    assert rim[2, 1, 0] > rim[2, 4, 0] == 0
