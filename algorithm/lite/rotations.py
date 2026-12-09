"""Numpy ports of manotorch's rotation helpers (``manotorch/utils/geometry.py``).

The project's calibrated MANO pipeline relies on these exact conventions, so we
port them operation-for-operation instead of delegating to scipy.  All functions
operate on trailing ``(..., 3, 3)`` rotation matrices and ``(..., 3)`` rotvecs /
Euler angles exactly like the torch originals.

References:
    https://github.com/lixiny/manotorch  utils/geometry.py
"""

from __future__ import annotations

import numpy as np


def _index_from_letter(letter: str) -> int:
    if letter == "X":
        return 0
    if letter == "Y":
        return 1
    if letter == "Z":
        return 2
    raise ValueError("letter must be either X, Y or Z.")


def _angle_from_tan(axis, other_axis, data, horizontal, tait_bryan) -> np.ndarray:
    """Extract the first or third Euler angle from a rotation matrix.

    Direct port of torchgeometry3d's ``_angle_from_tan``.
    """
    i1, i2 = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
    if horizontal:
        i2, i1 = i1, i2
    even = (axis + other_axis) in ["XY", "YZ", "ZX"]
    if horizontal == even:
        return np.arctan2(data[..., i1], data[..., i2])
    if tait_bryan:
        return np.arctan2(-data[..., i2], data[..., i1])
    return np.arctan2(data[..., i2], -data[..., i1])


def _axis_angle_rotation(axis: str, angle: np.ndarray) -> np.ndarray:
    """Return the elementary rotation matrices for one Euler axis."""
    cos = np.cos(angle)
    sin = np.sin(angle)
    one = np.ones_like(angle)
    zero = np.zeros_like(angle)

    if axis == "X":
        r_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        r_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == "Z":
        r_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError("letter must be either X, Y or Z.")

    return np.stack(r_flat, -1).reshape(angle.shape + (3, 3))


def _sqrt_positive_part(x: np.ndarray) -> np.ndarray:
    ret = np.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = np.sqrt(x[positive_mask])
    return ret


def axis_angle_to_quaternion(axis_angle: np.ndarray) -> np.ndarray:
    """``(..., 3)`` rotvec -> ``(..., 4)`` quaternion, real part first (w, x, y, z)."""
    angles = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    half_angles = angles * 0.5
    eps = 1e-6
    small_angles = np.abs(angles) < eps
    sin_half_over_angles = np.empty_like(angles)
    sin_half_over_angles[~small_angles] = (
        np.sin(half_angles[~small_angles]) / angles[~small_angles])
    sin_half_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48)
    return np.concatenate(
        [np.cos(half_angles), axis_angle * sin_half_over_angles], axis=-1)


def quaternion_to_matrix(quaternions: np.ndarray) -> np.ndarray:
    """``(..., 4)`` quaternion (w, x, y, z) -> ``(..., 3, 3)`` matrix."""
    r, i, j, k = np.split(quaternions, 4, axis=-1)
    two_s = 2.0 / np.sum(quaternions * quaternions, axis=-1, keepdims=True)

    o = np.concatenate(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """``(..., 3)`` rotvec -> ``(..., 3, 3)`` matrix (Rodrigues)."""
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    """``(..., 3, 3)`` matrix -> ``(..., 4)`` quaternion, real part first."""
    batch_dim = matrix.shape[:-2]
    # Torch uses unbind(dim=-1), which drops the trailing dim; np.split keeps a
    # size-1 trailing dim, so index it off to match shapes downstream.
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = (
        v[..., 0] for v in np.split(matrix.reshape(batch_dim + (9,)), 9, axis=-1))

    q_abs = _sqrt_positive_part(
        np.stack(
            (
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ),
            axis=-1,
        ))

    # We produce the desired quaternion multiplied by each of r, i, j, k
    quat_by_rijk = np.stack(
        (
            np.stack((q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), axis=-1),
            np.stack((m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20), axis=-1),
            np.stack((m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21), axis=-1),
            np.stack((m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2), axis=-1),
        ),
        axis=-2,
    )

    # Best-conditioned candidate selection, mirroring the torch3d code path.
    flr = 0.1
    quat_candidates = quat_by_rijk / (2.0 * np.maximum(q_abs, flr)[..., None])
    argmax = np.argmax(q_abs, axis=-1)
    pick = np.take_along_axis(
        quat_candidates,
        np.expand_dims(argmax, axis=-1).repeat(4, axis=-1)[..., None, :],
        axis=-2,
    )
    return pick[..., 0, :]


def quaternion_to_axis_angle(quaternions: np.ndarray) -> np.ndarray:
    """``(..., 4)`` quaternion (w, x, y, z) -> ``(..., 3)`` rotvec."""
    norms = np.linalg.norm(quaternions[..., 1:], axis=-1, keepdims=True)
    half_angles = np.arctan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = np.abs(angles) < eps
    sin_half_over_angles = np.empty_like(angles)
    sin_half_over_angles[~small_angles] = (
        np.sin(half_angles[~small_angles]) / angles[~small_angles])
    sin_half_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48)
    return quaternions[..., 1:] / sin_half_over_angles


def rotation_to_axis_angle(rotation: np.ndarray) -> np.ndarray:
    return quaternion_to_axis_angle(matrix_to_quaternion(rotation))


def matrix_to_euler_angles(matrix: np.ndarray, convention: str) -> np.ndarray:
    """``(..., 3, 3)`` matrix -> ``(..., 3)`` Euler angles in radians."""
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    i0 = _index_from_letter(convention[0])
    i2 = _index_from_letter(convention[2])
    tait_bryan = i0 != i2
    if tait_bryan:
        central_angle = np.arcsin(matrix[..., i0, i2] * (-1.0 if i0 - i2 in [-1, 2] else 1.0))
    else:
        central_angle = np.arccos(np.clip(matrix[..., i0, i0], -1.0, 1.0))

    o = (
        _angle_from_tan(convention[0], convention[1], matrix[..., i2], False, tait_bryan),
        central_angle,
        _angle_from_tan(convention[2], convention[1], matrix[..., i0, :], True, tait_bryan),
    )
    return np.stack(o, -1)


def euler_angles_to_matrix(euler_angles: np.ndarray, convention: str) -> np.ndarray:
    """``(..., 3)`` Euler angles in radians -> ``(..., 3, 3)`` matrix."""
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    # Torch uses unbind(euler_angles, -1) (no trailing size-1 dim); np.split
    # would produce (..., 1) slices and add a spurious batch dim downstream.
    angles = np.asarray(euler_angles)
    matrices = [
        _axis_angle_rotation(c, angles[..., i])
        for i, c in enumerate(convention)
    ]
    # return functools.reduce(torch.matmul, matrices)
    return matrices[0] @ matrices[1] @ matrices[2]
