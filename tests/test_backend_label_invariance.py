from dataclasses import replace

import numpy as np

from relight_engine.contracts import CameraModel, EngineSettings, Light, LightingRig, SceneBuffers
from relight_engine.engine import relight


def test_label_names_cannot_change_render_with_legacy_switches():
    h, w = 30, 32
    mask = np.zeros((h, w), np.float32)
    mask[5:25, 5:25] = 1
    depth = 3 - mask
    rgb = np.broadcast_to(np.array([0.64, 0.39, 0.27], np.float32), (h, w, 3)).copy()
    scene = SceneBuffers(rgb, depth, np.ones_like(depth), np.ones_like(depth), "relative", semantic_masks={"sky": mask})
    renamed = replace(scene, semantic_masks={"skin": mask})
    camera = CameraModel(30, 30, 15.5, 14.5)
    settings = EngineSettings(semantic_material_priors=True, auto_conductor_calibration=True)
    source = LightingRig()
    target = LightingRig(lights=(Light(name="key", kind="directional", direction=(0, 0, -1)),))
    a = relight(scene, camera, source, target, settings).rgb_srgb
    b = relight(renamed, camera, source, target, settings).rgb_srgb
    assert np.any(a != rgb)
    np.testing.assert_array_equal(a, b)
