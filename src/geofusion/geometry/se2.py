"""双精度 SE(2) 操作；x 前、y 左，世界 x 东、y 北。"""
import numpy as np


def wrap_angle(angle):
    """输入标量或数组弧度，输出 [-pi, pi) 范围的角度。"""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def rotation(yaw):
    """输入任意批次航向弧度，输出 (...,2,2) 旋转矩阵。"""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def compose(a, b):
    """输入可广播 (...,3) 位姿，输出 a∘b；平移单位米。"""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    xy = np.einsum('...ij,...j->...i', rotation(a[..., 2]), b[..., :2]) + a[..., :2]
    return np.concatenate([xy, wrap_angle(a[..., 2] + b[..., 2])[..., None]], -1)


def inverse(pose):
    """输入 (...,3) SE(2) 位姿，输出逆位姿。"""
    pose = np.asarray(pose, dtype=np.float64)
    xy = -np.einsum('...ij,...j->...i', rotation(-pose[..., 2]), pose[..., :2])
    return np.concatenate([xy, wrap_angle(-pose[..., 2])[..., None]], -1)


def transform_points(points, pose, scale=1.0):
    """输入 M×2 局部点、单个位姿和共同尺度，输出世界平面点。"""
    return scale * np.asarray(points, dtype=np.float64) @ rotation(pose[2]).T + np.asarray(pose[:2])


def log_map(pose):
    """输入 (...,3) SE(2) 元素，输出真实 Lie log 残差 (...,3)。"""
    pose = np.asarray(pose, dtype=np.float64)
    angle = wrap_angle(pose[..., 2])
    a = np.sinc(angle / np.pi)
    b = angle / 2 * np.sinc(angle / (2*np.pi))**2
    denom = a*a + b*b
    x = (a*pose[..., 0] + b*pose[..., 1]) / denom
    y = (-b*pose[..., 0] + a*pose[..., 1]) / denom
    return np.stack([x, y, angle], -1)
