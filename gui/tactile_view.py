"""Pressure inputs for the viewport, in ADC counts and newtons."""

from dataclasses import dataclass

import numpy as np

from common.i18n import L


@dataclass(frozen=True)
class TactileInputs:
    adc: dict
    raw: dict
    force: dict
    corrected: bool | dict = False
    baselines: dict | None = None
    sources: dict | None = None

    @classmethod
    def recorded(cls, frame, sides, metadata, *, prefer_processed):
        from sdk.force import RAW_ADC_ZERO, fit_finger_force_matrix

        raw = _matrices(getattr(frame, "pressure_raw", None), sides)
        processed = _matrices(getattr(frame, "pressure", None), sides)
        adc = {}
        corrected = {}
        force = {}
        baselines = {}
        sources = {}
        calibration_by_side = metadata.get("force_calibration") or {}
        baseline_by_side = metadata.get("force_baseline") or {}
        for side in sides:
            use_processed = side in processed and (prefer_processed or side not in raw)
            adc[side] = processed[side] if use_processed else raw.get(side)
            corrected[side] = use_processed
            if side not in raw:
                continue
            calibration = (calibration_by_side.get(side)
                           if isinstance(calibration_by_side, dict) else None)
            baseline = (baseline_by_side.get(side)
                        if isinstance(baseline_by_side, dict) else None)
            try:
                force[side] = fit_finger_force_matrix(
                    raw[side], side, calibration, baseline=baseline)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
            sources[side] = "default" if calibration is None else "recorded"
            # The ADC threshold needs an unloaded zero even for compact fits,
            # whose own N conversion operates on the raw ADC counts.
            baselines[side] = (np.full((16, 16), RAW_ADC_ZERO, dtype=np.float32)
                               if baseline is None else np.asarray(baseline, dtype=np.float32))
        return cls(adc, raw, force, corrected, baselines, sources)

    def force_source_labels(self, sides):
        sources = self.sources or {}
        labels = {
            "default": L("SDK 默认系数估算", "SDK default estimate"),
            "recorded": L("录制标定", "Recorded calibration"),
            None: L("牛顿值不可用", "Force unavailable"),
        }
        return [f"{side[0].upper()} · {labels[sources.get(side)]}" for side in sides]


def _matrices(frames, sides):
    result = {}
    for side in sides:
        value = (frames or {}).get(side)
        if value is not None:
            matrix = np.asarray(value, dtype=np.float32)
            if matrix.shape == (16, 16) and np.isfinite(matrix).any():
                result[side] = np.where(np.isfinite(matrix), matrix, np.nan)
    return result
