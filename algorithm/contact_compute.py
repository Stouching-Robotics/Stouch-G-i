"""Pure-data contact fitting entry point for synchronous or spawned workers."""

import torch

from algorithm.hand.calibration import CalibrationQualityError, ContactConstraintCalibrator


_RETRY_CONTACTS = ('contact_index', 'contact_middle', 'contact_ring', 'contact_little')


def init_contact_worker():
    """Initialize only a dedicated worker process, never the parent process."""
    torch.set_num_threads(1)


def _compute_contact_job(request, include_calibrator=False):
    """Shared fitting implementation for local and spawned execution."""
    try:
        shape_params = torch.zeros(10, dtype=torch.float32)
        contact_calibrator = ContactConstraintCalibrator.fit(
            request['contact_anchors'], hand_category=request['side'],
            shape_params=shape_params, iter_num=400,
            compute_device=request['compute_device'])
        report = contact_calibrator.quality_report
        for name, stability in request['capture_quality'].items():
            report[name]['capture'] = stability
        worst_name, worst_report = max(report.items(), key=lambda item: item[1]['after_gap_mm'])
        if worst_report['after_gap_mm'] > 2.0:
            raise CalibrationQualityError(
                f"The {worst_name} contact constraint still has a "
                f"{worst_report['after_gap_mm']:.1f}mm gap; recapture the light contact",
                retry_steps=(f'contact_{worst_name}',))
        payload = {
            'mode': 'contact_constraints_v1',
            'params': shape_params.detach().cpu().numpy().tolist(),
            'depends_on': request['depends_on'],
            'shape_calibration_id': request['shape_calibration_id'],
            'contact_calibrator': contact_calibrator.encode(),
            'quality_report': report,
            'shape_fit_report': {'mode': 'neutral_shape_split_contact_v5', 'shape_abs_max': 0.0},
        }
        from algorithm.motion_refit_calibration import enhance_contact_payload
        payload = enhance_contact_payload(
            installation=request['installation'], contact_payload=payload,
            side=request['side'], hardware_id=request['hardware_id'],
            neutral_xyzw=request['neutral_xyzw'], contacts_xyzw=request['contacts_xyzw'])
        result = {'ok': True, 'payload': payload}
        return (result, contact_calibrator) if include_calibrator else result
    except Exception as exc:
        message = getattr(exc, 'user_message', None)
        if not message:
            message = (f"Fine contact calibration was rejected: {exc}; 无法唯一确定来源，请重采食指、中指、无名指、小指对指并重新计算 / "
                       "source is uncertain; recapture index, middle, ring and little contacts and compute again")
        result = {'ok': False, 'message': str(message),
                  'retry_steps': tuple(getattr(exc, 'retry_steps', ()) or _RETRY_CONTACTS)}
        return (result, None) if include_calibrator else result


def compute_contact_job(request: dict) -> dict:
    """Fit one hand from a detached snapshot; return only serializable data."""
    from common.i18n import get_lang, set_lang
    previous = get_lang()
    try:
        set_lang(request.get('lang', previous))
        return _compute_contact_job(request)
    finally:
        set_lang(previous)
