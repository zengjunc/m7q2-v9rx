"""像素中心约定和完整仿射地理坐标变换。"""
import numpy as np
from pyproj import Transformer


def pixel_to_world(uv, affine, pixel_center=True):
    """输入 (...,2) 列行像素中心索引与 GeoTIFF 仿射，输出地图 CRS 平面坐标。"""
    uv = np.asarray(uv, dtype=np.float64) + (0.5 if pixel_center else 0.0)
    x, y = affine * (uv[..., 0], uv[..., 1])
    return np.stack([x, y], -1)


def world_to_pixel(xy, affine, pixel_center=True):
    """输入地图 CRS 坐标和仿射，输出像素中心索引；允许旋转/剪切。"""
    xy = np.asarray(xy, dtype=np.float64)
    u, v = (~affine) * (xy[..., 0], xy[..., 1])
    return np.stack([u, v], -1) - (0.5 if pixel_center else 0.0)


def reproject_xy(xy, src_crs, dst_crs):
    """输入坐标及明确的源/目标 CRS，输出投影坐标；不推断未知基准。"""
    xy = np.asarray(xy, dtype=np.float64)
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    x, y = tr.transform(xy[..., 0], xy[..., 1])
    return np.stack([x, y], -1)


def resize_intrinsics(k, old_hw, new_hw, half_pixel=True):
    """输入内参和 resize 前后高宽，输出符合 OpenCV 像素中心约定的内参。"""
    k = np.array(k, dtype=np.float64, copy=True)
    sx, sy = new_hw[1]/old_hw[1], new_hw[0]/old_hw[0]
    k[0, :] *= sx
    k[1, :] *= sy
    if half_pixel:
        k[0, 2] += (sx-1)/2
        k[1, 2] += (sy-1)/2
    return k
