"""Confidence weights for photographic compositing."""
import numpy as np


def relightability(valid, geometry, material=None, source=None):
    """Hard-gate validity and apply a bounded reduction for secondary uncertainty."""
    material = 1.0 if material is None else np.clip(material, 0, 1)
    source = 1.0 if source is None else np.clip(source, 0, 1)
    secondary = 0.55 + 0.20 * material + 0.25 * source
    return np.where(valid, np.clip(geometry, 0, 1) * secondary, 0).astype(np.float32)
