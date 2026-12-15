"""Four-finger alignment shared by live calibration and offline fitting."""
import numpy as np
from scipy.optimize import brentq

FINGERS = ("index", "middle", "ring", "little")
# MANO order: MCP then tip for index, middle, ring, little.
MCP_TIP = ((5, 8), (9, 12), (13, 16), (17, 20))
SCHEMA = "stouch-parallel-adduct-v1"
SEARCH_DEG = 45.0
FINGERS_IN_FILE = ["index", "middle", "ring", "little"]


def palm_lateral(joints):
    """Unit axis in the palm plane, index side positive."""
    wrist = joints[:, 0]
    middle = joints[:, 9] - wrist
    across = joints[:, 5] - joints[:, 17]
    length = middle / np.clip(np.linalg.norm(middle, axis=1, keepdims=True), 1e-9, None)
    span = across / np.clip(np.linalg.norm(across, axis=1, keepdims=True), 1e-9, None)
    normal = np.cross(length, span)
    normal /= np.clip(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9, None)
    lateral = np.cross(normal, length)
    return lateral / np.clip(np.linalg.norm(lateral, axis=1, keepdims=True), 1e-9, None)


def tip_extra_mm(joints):
    """How far each tip sits laterally past its own knuckle, in millimetres."""
    lateral = palm_lateral(joints)
    wrist = joints[:, 0]
    extra = []
    for mcp, tip in MCP_TIP:
        tip_mm = np.sum((joints[:, tip] - wrist) * lateral, axis=1) * 1000.0
        mcp_mm = np.sum((joints[:, mcp] - wrist) * lateral, axis=1) * 1000.0
        extra.append(tip_mm - mcp_mm)
    return np.stack(extra, axis=1)


def adjacent_gaps_mm(joints):
    lateral = palm_lateral(joints)
    wrist = joints[:, 0]
    tips = [8, 12, 16, 20]
    placed = [np.sum((joints[:, index] - wrist) * lateral, axis=1) * 1000.0 for index in tips]
    return np.stack([np.abs(placed[i] - placed[i + 1]) for i in range(3)], axis=1)


def solve_window(engine, imu, mask, limit=40):
    samples = imu[mask]
    if len(samples) > limit:
        samples = samples[np.linspace(0, len(samples) - 1, limit).astype(int)]
    joints = [engine.solve(sample).joints_m for sample in samples]
    return np.stack(joints).astype(np.float64)


def fit_offsets(engine, imu, mask):
    """One-dimensional root per finger: extra lateral millimetres crosses zero."""
    engine.set_root_limits_enabled(False)
    engine.set_fist_correction_enabled(False)
    engine.set_contact_controls(False, 0.0)
    engine.set_parallel_adduct_enabled(False)
    engine.set_parallel_adduct_stop_at_knuckle(False)
    engine.set_parallel_adduct_fade_with_abduction(False)
    before = solve_window(engine, imu, mask)
    before_extra = np.median(tip_extra_mm(before), axis=0)
    before_gaps = np.median(adjacent_gaps_mm(before), axis=0)

    offsets = np.zeros(4)

    def median_extra(finger, degrees):
        trial = offsets.copy()
        trial[finger] = np.radians(degrees)
        engine.set_parallel_adduct_offsets(trial)
        engine.set_parallel_adduct_enabled(True)
        solved = solve_window(engine, imu, mask)
        return float(np.median(tip_extra_mm(solved)[:, finger]))

    for finger in range(4):
        low = median_extra(finger, -SEARCH_DEG)
        high = median_extra(finger, SEARCH_DEG)
        if low == 0.0:
            offsets[finger] = np.radians(-SEARCH_DEG)
            continue
        if high == 0.0:
            offsets[finger] = np.radians(SEARCH_DEG)
            continue
        if low * high > 0.0:
            raise RuntimeError(
                f"{FINGERS[finger]} spread does not cross parallel within ±{SEARCH_DEG:.0f}° "
                f"(extra {low:.2f} mm .. {high:.2f} mm)")
        degrees = brentq(lambda value: median_extra(finger, value), -SEARCH_DEG, SEARCH_DEG, xtol=0.05)
        offsets[finger] = np.radians(degrees)

    engine.set_parallel_adduct_offsets(offsets)
    engine.set_parallel_adduct_enabled(True)
    after = solve_window(engine, imu, mask)
    return {
        "offsets_deg": np.degrees(offsets),
        "extra_mm_before": before_extra,
        "extra_mm_after": np.median(tip_extra_mm(after), axis=0),
        "gap_mm_before": before_gaps,
        "gap_mm_after": np.median(adjacent_gaps_mm(after), axis=0),
    }
