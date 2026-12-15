"""复用经本机验证的BEVLoc传感器几何；所有位姿来自VO，不接收GT轨迹。"""
import numpy as np
CAM2ENU = np.array([[.00328796,-.22472805,.97441597,0],[-.99971659,-.02371374,-.00209573,0],[.02357802,-.97413293,-.22474233,1.8],[0,0,0,1]],dtype=np.float32)
INTRINSIC = np.array([[477.6049499511719,0,499.5],[0,477.6049499511719,252],[0,0,1.]])

def window_ends(count, size):
    """输入帧数与窗口大小，输出固定非重叠窗口末帧索引，包含不足一窗的尾部。"""
    if count < 1 or size < 1:
        raise ValueError('帧数及窗口大小必须为正')
    return np.minimum(np.arange(size - 1, count + size - 1, size), count - 1)


def body_poses(motion, camera_frame=True):
    """输入相机或机体 SE3 CSV 行，输出与旧 PF 相同的相机外参共轭后位姿矩阵。"""
    from scipy.spatial.transform import Rotation
    poses = np.repeat(np.eye(4)[None], len(motion), axis=0)
    poses[:, :3, :3] = Rotation.from_quat(motion[:, 4:8]).as_matrix()
    poses[:, :3, 3] = motion[:, 1:4]
    if camera_frame:
        # manif SE3 将标定矩阵转换为四元数后再重建旋转；保持相同的正交化行为。
        transform = CAM2ENU.astype(np.float64)
        transform[:3, :3] = Rotation.from_matrix(transform[:3, :3]).as_matrix()
        raw_inverse = np.linalg.inv(CAM2ENU)
        inverse = raw_inverse.astype(np.float64)
        inverse[:3, :3] = Rotation.from_matrix(raw_inverse[:3, :3]).as_matrix()
        poses = transform @ poses @ inverse
    return poses


def planar_actions(poses):
    """输入机体 SE3 位姿，输出旧 PF 使用的逐帧局部 dx、dy、yaw，首帧为零。"""
    actions = np.zeros((len(poses), 3))
    if len(poses) > 1:
        relative = np.linalg.inv(poses[:-1]) @ poses[1:]
        actions[1:, :2] = relative[:, :2, 3]
        actions[1:, 2] = np.arctan2(relative[:, 1, 0], relative[:, 0, 0])
    return actions


def compose(pose, action):
    """输入 ENU 平面位姿和机体局部动作，输出组合后的 ENU 位姿。"""
    x, y, yaw = pose
    dx, dy, angle = action
    return np.array([x + np.cos(yaw)*dx - np.sin(yaw)*dy,
                     y + np.sin(yaw)*dx + np.cos(yaw)*dy,
                     np.arctan2(np.sin(yaw + angle), np.cos(yaw + angle))])


def accumulated_motion(actions, start, end):
    """输入逐帧 PF 动作及起止帧，输出保留所有中间动作的 SE2 窗口运动。"""
    pose = np.zeros(3)
    for action in actions[start + 1:end + 1]:
        pose = compose(pose, action)
    return pose


def camera_projection_matrices(poses, intrinsic):
    """输入同窗机体位姿和缩放内参，输出像素到末帧 FRD 的 K^-1、外参与逐帧变换。

    BEVLoc 网格采用前/右/下，PF 机体采用前/左/上；显式变基避免混用北向世界坐标。
    """
    from scipy.spatial.transform import Rotation
    transform = CAM2ENU.astype(np.float64).copy()
    transform[:3, :3] = Rotation.from_matrix(transform[:3, :3]).as_matrix()
    basis = np.diag([1., -1., -1., 1.])
    relative = np.linalg.inv(poses[-1]) @ poses
    return np.linalg.inv(intrinsic), basis @ transform, basis @ relative @ basis


class ProjectionFrame:
    """输入预计算投影矩阵，提供原 BEVNet 所需的 GroundRobot.get_P 接口。"""

    def __init__(self, inverse_k, camera_to_body, relative):
        """输入逆内参、相机到机体及机体到窗口末帧矩阵，无返回值。"""
        self.matrices = (inverse_k, camera_to_body, relative)

    def get_P(self, in_frame, out_frame, camera='0'):
        """输入原网络帧枚举，输出像素到共同窗口坐标的三个投影矩阵。"""
        return self.matrices


def load_window(images, depths, settings, device):
    """输入共同 RGB/毫米深度路径及原模型设置，输出原 BEVLoc 尺寸的张量和缩放内参。"""
    import cv2
    import torch
    from PIL import Image
    from torchvision.transforms import functional as TF
    colors, distance = [], []
    original_shape = None
    for image_path, depth_path in zip(images, depths):
        image = cv2.imread(str(image_path))
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if image is None or depth is None or depth.dtype != np.uint16 or depth.shape != image.shape[:2]:
            raise ValueError(f'无效同帧 RGB/毫米深度: {image_path}')
        if original_shape is not None and original_shape != image.shape[:2]:
            raise ValueError('同场景图像分辨率不一致')
        original_shape = image.shape[:2]
        # 原加载器保留 OpenCV BGR 顺序，经 PIL 缩放后转 [0,1]，沿用权重预处理。
        colors.append(TF.to_tensor(TF.resize(Image.fromarray(image), [384, 512])))
        depth = depth.astype(np.float32) / 1000.
        depth = cv2.resize(depth, (512, 384))
        sensor = settings['sensor']
        depth[(~np.isfinite(depth)) | (depth < sensor['min_depth']) | (depth > sensor['max_depth'])] = 0
        distance.append(torch.from_numpy(depth))
    intrinsic = INTRINSIC.copy()
    intrinsic[0] *= 512 / original_shape[1]
    intrinsic[1] *= 384 / original_shape[0]
    return (torch.stack(colors).unsqueeze(1).to(device),
            torch.stack(distance).to(device), intrinsic)

