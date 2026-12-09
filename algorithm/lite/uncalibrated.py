"""Calibration-free, neutral-on-first-frame MANO preview.

This is a diagnostic visualization fallback, not a replacement for formal
root/installation/contact calibration.  It preserves hand identity, USB
mapping and live motion well enough to validate launchers and bimanual layout.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from algorithm.lite.hand import HandNumpy
from common.enums import MoCapHandIDEnum


class UncalibratedGlove21Solver:
    PARENTS = np.asarray([0, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14])

    def __init__(self, side: str):
        self.side = MoCapHandIDEnum(side)
        self.mano = HandNumpy(side=self.side.value, npz_path="assets/hand")
        self.shape = np.zeros(10, np.float32)
        self._base: R | None = None
        self.neutral_imu_quaternions = np.tile(
            np.array([0.0, 0.0, 0.0, 1.0]), (16, 1))

    def neutral_joints(self):
        joints = self.mano.forward(np.zeros((16, 3)), self.shape).joints
        return joints - joints[0:1]

    def solve(self, imu_rotations: R, uninitialized_mask=None):
        quaternions = np.asarray(imu_rotations.as_quat(), dtype=float).reshape(16, 4)
        if self._base is None:
            self._base = R.from_quat(quaternions)
            self.neutral_imu_quaternions = quaternions.copy()
        current = R.from_quat(quaternions)
        global_delta = current * self._base.inv()
        pose = np.zeros((16, 3), dtype=np.float64)
        pose[0] = global_delta[0].as_rotvec()
        for index in range(1, 16):
            parent = int(self.PARENTS[index])
            pose[index] = (global_delta[parent].inv() * global_delta[index]).as_rotvec()
        # Diagnostic fallback: bound extreme uncalibrated axes before FK.
        norms = np.linalg.norm(pose, axis=1, keepdims=True)
        pose *= np.minimum(1.0, np.deg2rad(120.0) / np.maximum(norms, 1e-9))
        joints = self.mano.forward(pose, self.shape).joints
        joints -= joints[0:1]
        return joints, {
            "kinematics": "uncalibrated_mano",
            "contact": None,
            "safety_intervened": False,
            "uncalibrated": True,
        }
