import threading
import torch
import numpy as np
import polyscope as ps
from common.resources import hand_assets_dir
from manotorch.manolayer import ManoLayer, MANOOutput
from scipy.spatial.transform import Rotation as R

from common.constants import trivial_mano_pose, trivial_mano_tensor, trivial_position

# PyInstaller 打包支持
_HAND_ASSETS = str(hand_assets_dir())
from common.datamodels import WristTrackerMsg
from common.enums import MoCapHandIDEnum, MoCapCalibrateShapeKeyPointType
from algorithm.utils import CoordinateFrame
from algorithm.hand.calibration import (
    ContactConstraintCalibrator,
    FingertipContactRefiner,
    Raw2MANOCalibrator,
    WristPoseCalibrator,
)


class ManoState:
    def __init__(
            self,
            identifier: str = "default",
            hand_id: MoCapHandIDEnum = MoCapHandIDEnum.RIGHT,
            device: torch.device = None
    ):
        # 标识符
        self.identifier: str = identifier
        self.hand_id: MoCapHandIDEnum = hand_id

        # 缓存
        self.cache_mano_output: MANOOutput = None

        # GUI控制的欧拉角
        self.pose_params_euler = np.zeros(shape=(16, 3))

        # 根标定参数
        self.calib_root_horizontal_pose = trivial_mano_pose
        self.calib_root_vertical_up_pose = trivial_mano_pose
        self.calib_root_vertical_down_pose = trivial_mano_pose
        self.calib_root_roll_pose = trivial_mano_pose
        self.calib_root_yaw_pose = trivial_mano_pose
        self.calib_root_pose_ready = {
            "horizontal": False,
            "vertical_up": False,
            "vertical_down": False,
            "roll": False,
            "yaw": False,
        }
        self.raw2mano_calibrator: Raw2MANOCalibrator | None = None

        # 安装标定参数
        self.calib_inst_pose_0 = trivial_mano_pose
        self.calib_inst_pose_2 = trivial_mano_pose
        self.calib_inst_pose_3 = trivial_mano_pose
        self.calib_inst_mano_pose_0 = trivial_mano_tensor  # 自然张开姿态
        self.calib_inst_mano_pose_2 = trivial_mano_tensor  # 四指姿态
        self.calib_inst_mano_pose_3 = trivial_mano_tensor  # 五指并拢触碰拇指姿态
        self.calib_inst_pose_ready = [False, False, False, False]

        # 手型标定参数
        self.calib_shape_index: list[R] = []
        self.calib_shape_middle: list[R] = []
        self.calib_shape_ring: list[R] = []
        self.calib_shape_little: list[R] = []
        self.calib_shape_keypoints: np.ndarray = np.zeros(shape=(len(MoCapCalibrateShapeKeyPointType), 3))
        self.calib_shape_keypoint_ready = [False] * 22
        self.shape_calibration_id: str | None = None
        self.contact_calibrator: ContactConstraintCalibrator | None = None
        self.contact_refiner: FingertipContactRefiner | None = None

        # 手腕标定参数
        self.calib_wrist_thumb_tip_pos = trivial_position
        self.calib_wrist_index_tip_pos = trivial_position
        self.calib_wrist_middle_tip_pos = trivial_position
        self.calib_wrist_ring_tip_pos = trivial_position
        self.calib_wrist_little_tip_pos = trivial_position
        self.wrist_calibrator: WristPoseCalibrator | None = None
        self.calib_wrist_pose_ready = [False] * 5

        self.calibration_lock = threading.RLock()
        self.last_calibration_message = "Not calibrated"
        self.last_calibration_ok = False
        self.last_calibration_retry_steps = ()
        # Monotonic completion token for asynchronous calibration commands.
        # The GUI must observe a failed command as a completed command too;
        # watching only the output calibration ID made failures look hung.
        self.calibration_result_revision = 0
        self.last_pose_projection_message = ""
        self.last_contact_constraint_message = ""
        self.last_imu_frame_age_ms: float = float("inf")
        self.last_imu_seq: int = -1

        # 用于计算目的的张量
        self.pose_params_cpt = torch.zeros(16, 3)
        self.shape_params_cpt = torch.zeros(10, )
        self.wrist_pos_params_cpt = torch.zeros(3, )
        self.wrist_rot_params_cpt = torch.eye(3, 3)
        self.tracker_input: WristTrackerMsg = None

        # 用于可视化目的的网格
        self.mano_layer = ManoLayer(
            use_pca=False,
            flat_hand_mean=True,
            side=self.hand_id.value,
            mano_assets_root=_HAND_ASSETS,
        )
        self.mano_mesh_vis: ps.SurfaceMesh | None = None
        self.wrist_coordinate_frame_vis: CoordinateFrame | None = None

        # GPU优化
        if device is None:
            self.compute_device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        else:
            self.compute_device = device
        self.mano_layer.to(self.compute_device)
        self.pose_params_cpt = self.pose_params_cpt.to(self.compute_device)
        self.shape_params_cpt = self.shape_params_cpt.to(self.compute_device)
        self.wrist_pos_params_cpt = self.wrist_pos_params_cpt.to(self.compute_device)
        self.wrist_rot_params_cpt = self.wrist_rot_params_cpt.to(self.compute_device)

    def get_calibrator(self) -> Raw2MANOCalibrator | None:
        with self.calibration_lock:
            return self.raw2mano_calibrator

    def set_calibrator(self, calibrator: Raw2MANOCalibrator | None):
        with self.calibration_lock:
            self.raw2mano_calibrator = calibrator

    def set_shape_params(self, shape_params: torch.Tensor):
        value = torch.as_tensor(shape_params, dtype=torch.float32, device=self.compute_device)
        if value.shape != (10,) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"shape parameters must be a finite (10,) tensor, got {tuple(value.shape)}")
        with self.calibration_lock:
            self.shape_params_cpt.copy_(value)
            self._rebuild_contact_refiner()

    def set_contact_calibrator(self, calibrator: ContactConstraintCalibrator | None):
        with self.calibration_lock:
            self.contact_calibrator = calibrator
            self.last_contact_constraint_message = ""
            self._rebuild_contact_refiner()

    def _rebuild_contact_refiner(self):
        """(Re)build the task-space contact refiner from the current shape.

        The Jacobian is linearised at ``anchor + correction`` for the current
        shape, so it must be rebuilt whenever the shape or contact calibration
        changes.  A failure here is non-fatal: the coarse correction still runs.
        """
        self.contact_refiner = None
        calibrator = getattr(self, "contact_calibrator", None)
        if calibrator is None:
            return
        try:
            self.contact_refiner = FingertipContactRefiner(
                self.mano_layer, calibrator, self.shape_params_cpt)
        except Exception:
            self.contact_refiner = None

    def apply_contact_refinement(self, pose: torch.Tensor,
                                 joints: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Closed-loop task-space contact correction (see FingertipContactRefiner)."""
        with self.calibration_lock:
            if self.contact_refiner is None:
                return pose, False
            return self.contact_refiner.refine(pose, joints)

    def apply_contact_constraints(self, pose: torch.Tensor) -> torch.Tensor:
        with self.calibration_lock:
            if self.contact_calibrator is None:
                self.last_contact_constraint_message = ""
                return pose
            corrected, report = self.contact_calibrator.apply(pose)
            if report["active_contact"] is None:
                self.last_contact_constraint_message = ""
            else:
                active = report.get("active_contacts", (report["active_contact"],))
                labels = "+".join(active)
                self.last_contact_constraint_message = (
                    f"Contact constraint: thumb to {labels} "
                    f"{report['weight'] * 100.0:.0f}%")
            return corrected

    def get_distal_pos(self):
        """
        获取 MANO 模型的远端关节位置。
        """
        mano_results: MANOOutput = self.mano_layer(torch.zeros(1, 48).to(self.compute_device), self.shape_params_cpt.unsqueeze(0))
        mano_joints = mano_results.joints[0]
        distal_ids = torch.tensor([4, 8, 12, 16, 20])
        mano_distal_pos = mano_joints[distal_ids].cpu().detach().numpy()
        return mano_distal_pos
