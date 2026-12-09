"""Angular deviation and quiet-window thresholds shared with calibration."""

import numpy as np


MOTION_WINDOW_FRAMES = 30
DEFAULT_STABLE_RMS_DEG = 1.0
STABLE_HOLD_S = 1.0


def rotation_rms_degrees(unit_quats: np.ndarray) -> np.ndarray:
    """Per-IMU RMS about its mean orientation, using unit XYZW quaternions."""
    # q and -q are the same rotation. Align to the newest observation before
    # averaging, as in the calibration buffer (which is read newest-first).
    dots = np.sum(unit_quats * unit_quats[0], axis=-1, keepdims=True)
    mean = np.where(dots >= 0, unit_quats, -unit_quats).mean(axis=0)
    norms = np.linalg.norm(mean, axis=-1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("Cannot average rotations: quaternion mean is near zero")
    mean /= norms
    # The shorter of the two quaternion chords also stays accurate near zero.
    chord = np.minimum(np.linalg.norm(unit_quats - mean, axis=-1),
                       np.linalg.norm(unit_quats + mean, axis=-1))
    angles = np.degrees(4 * np.arcsin(np.minimum(1.0, chord * .5)))
    return np.sqrt(np.mean(angles ** 2, axis=0))
