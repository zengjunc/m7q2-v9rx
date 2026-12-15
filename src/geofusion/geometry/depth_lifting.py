"""深度提升与明确相机外参转换。"""
import numpy as np


def lift_pixels(uv, depth, k, cam_to_robot, depth_scale=1.0, depth_type='metric_z'):
    """输入 M×2 像素、M 深度、K、4×4 外参；输出 M×3 机器人点和有效掩码。"""
    uv, depth = np.asarray(uv, dtype=np.float64), np.asarray(depth, dtype=np.float64)*depth_scale
    rays = np.concatenate([uv, np.ones((len(uv),1))], 1) @ np.linalg.inv(k).T
    if depth_type == 'metric_range':
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    elif depth_type not in ['metric_z', 'relative_z']:
        raise ValueError('Unknown depth type')
    valid = np.isfinite(uv).all(1) & np.isfinite(depth) & (depth>0)
    xyz = rays * np.where(valid, depth, 0)[:,None]
    xyz = xyz @ np.asarray(cam_to_robot)[:3,:3].T + np.asarray(cam_to_robot)[:3,3]
    xyz[~valid] = 0
    return xyz, valid
