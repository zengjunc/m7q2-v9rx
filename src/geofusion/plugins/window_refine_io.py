"""短窗口插件的 CSV/VO 适配；只读取指定预测和独立运动，不隐式加载参考轨迹。"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load_trajectory(path):
    """输入带表头轨迹路径，输出时间戳和 T×3 位姿；兼容 angle、yaw、yaw_rad 三种列名。"""
    rows = np.atleast_1d(np.genfromtxt(Path(path), delimiter=',', names=True, encoding='utf-8'))
    names = rows.dtype.names or ()
    heading = next((key for key in ('angle', 'yaw', 'yaw_rad') if key in names), None)
    if not {'timestamp', 'x', 'y'}.issubset(names) or heading is None or len(rows) == 0:
        raise ValueError('Expected nonempty timestamp,x,y,angle/yaw/yaw_rad CSV')
    timestamps = np.asarray(rows['timestamp'], dtype=float)
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError('Trajectory timestamps must be finite and strictly increasing')
    return timestamps, np.column_stack([rows['x'], rows['y'], rows[heading]])


def match_timestamps(source, target, tolerance=1e-5):
    """输入严格递增的源/目标时间戳，输出唯一匹配索引；拒绝错位、重复及隐式插值。"""
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    for values in (source, target):
        if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
            raise ValueError('Timestamp arrays must be nonempty, finite and strictly increasing')
    right = np.minimum(np.searchsorted(source, target), len(source) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(abs(source[left] - target) < abs(source[right] - target), left, right)
    if np.any(abs(source[indices] - target) > tolerance) or np.any(np.diff(indices) <= 0):
        raise ValueError('Timestamp mismatch; interpolation or repeated matches are not allowed')
    return indices


def load_actions(path, timestamps):
    """输入 timestamp,dx,dy[,dyaw] 机体系动作文件和预测时间戳，输出逐帧对应的平面动作。"""
    rows = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True, encoding='utf-8'))
    names = rows.dtype.names or ()
    if not {'timestamp', 'dx', 'dy'}.issubset(names):
        raise ValueError('Actions CSV requires timestamp,dx,dy[,dyaw]')
    indices = match_timestamps(rows['timestamp'], timestamps)
    if np.any(np.diff(indices) != 1):
        raise ValueError('Actions CSV must cover consecutive prediction frames; compose sparse actions explicitly')
    yaw = rows['dyaw'] if 'dyaw' in names else np.zeros(len(rows))
    actions = np.column_stack([rows['dx'], rows['dy'], yaw])[indices]
    if not np.isfinite(actions).all():
        raise ValueError('Actions must be finite')
    return actions


def actions_from_vo(path, timestamps, *, motion_frame, cam_to_robot=None, convention='official'):
    """输入独立四元数 VO、预测时间戳与坐标约定，输出机体系动作；稀疏预测组合中间动作。

    official 复用 BF/BEVLoc 的 float32 标定及四元数正交化约定；dataset
    对应通用 TartanDrive2Dataset 的 float64 外参共轭。首帧动作置零。
    """
    rows = np.atleast_2d(np.loadtxt(path, delimiter=',', skiprows=1))
    if rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError('VO requires finite timestamp,x,y,z,qx,qy,qz,qw; planar GT is not VO')
    indices = match_timestamps(rows[:, 0], timestamps)
    if convention not in ('official', 'dataset'):
        raise ValueError('Unknown VO convention')
    poses = np.repeat(np.eye(4)[None], len(rows), axis=0)
    poses[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    poses[:, :3, 3] = rows[:, 1:4]
    if motion_frame == 'camera':
        transform = np.asarray(cam_to_robot, dtype=float)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError('Camera VO requires a finite 4x4 cam_to_robot calibration')
        if convention == 'official':
            raw = transform.astype(np.float32)
            transform = raw.astype(float)
            transform[:3, :3] = Rotation.from_matrix(transform[:3, :3]).as_matrix()
            inverse = np.linalg.inv(raw).astype(float)
            inverse[:3, :3] = Rotation.from_matrix(inverse[:3, :3]).as_matrix()
        else:
            inverse = np.linalg.inv(transform)
        poses = transform @ poses @ inverse
    elif motion_frame != 'robot':
        raise ValueError('motion_frame must be camera or robot')
    relative = np.linalg.inv(poses[:-1]) @ poses[1:]
    actions = np.zeros((len(rows), 3))
    actions[1:, :2] = relative[:, :2, 3]
    actions[1:, 2] = np.arctan2(relative[:, 1, 0], relative[:, 0, 0])
    selected = np.zeros((len(indices), 3))
    for i in range(1, len(indices)):
        # 与原模型的 SE(2) 动作组合一致，不用跨多帧 SE(3) 投影替代逐帧平面运动。
        total = np.zeros(3)
        for action in actions[indices[i - 1] + 1:indices[i] + 1]:
            c, s = np.cos(total[2]), np.sin(total[2])
            total[:2] += [c * action[0] - s * action[1], s * action[0] + c * action[1]]
            total[2] = np.arctan2(np.sin(total[2] + action[2]), np.cos(total[2] + action[2]))
        selected[i] = total
    return selected
