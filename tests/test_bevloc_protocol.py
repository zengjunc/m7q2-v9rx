"""验证BEVLoc适配的几何与因果评分边界；不作为真实模型测评结果。"""
import importlib.util
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/bevloc'))
from geometry import map_offset, position_in_chip
from sensor_math import window_ends, accumulated_motion, compose

spec = importlib.util.spec_from_file_location('bevloc_runner', ROOT / 'scripts/run_bevloc_author_baseline.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_rotated_map_geometry_roundtrip():
    """输入不同朝向的带符号地图像素，验证地图ENU位置和旋转块像素互逆。"""
    center = np.array([602000., 4480000.])
    best = np.array([207.3, 149.2])
    for angle in [0., 0.7, -1.5, np.pi]:
        offset, _ = map_offset(best, (384, 384), angle, [.3, -.3])
        actual = position_in_chip(center + offset, center, (384, 384), angle, [.3, -.3])
        np.testing.assert_allclose(actual, best, atol=1e-7)
    np.testing.assert_allclose(map_offset(best, (384, 384), 0., [.3, -.3])[0], [4.59, 12.84])
    np.testing.assert_allclose(map_offset(best, (384, 384), np.pi / 2, [.3, -.3])[0], [12.84, -4.59])


def test_windows_cover_tail_without_reusing_old_images():
    """输入不足整窗的长度，验证最后短窗只定位最后帧且不重复评分。"""
    np.testing.assert_array_equal(window_ends(10, 8), [7, 9])
    np.testing.assert_array_equal(window_ends(1, 8), [0])
    np.testing.assert_array_equal(window_ends(16, 8), [7, 15])


def test_causal_vo_does_not_use_future_visual_pose():
    """输入转弯VO，验证中间帧仅依赖上次校正及顺序动作，未把窗口末匹配回填历史。"""
    actions = np.zeros((8, 3))
    actions[1:] = [1., .2, .1]
    initial = np.array([10., 20., .4])
    actual = runner.propagate_before_visual_update(initial, actions, 0, 7)
    angles = .4 + .1 * np.arange(6)
    displacements = np.column_stack([np.cos(angles) - .2 * np.sin(angles),
                                     np.sin(angles) + .2 * np.cos(angles)])
    expected = np.column_stack([initial[:2] + np.cumsum(displacements, axis=0), .4 + .1 * np.arange(1, 7)])
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(compose(initial, accumulated_motion(actions, 0, 6)), actual[-1])


def test_camera_points_follow_chronological_vo():
    """输入前进2米的三帧VO和主点深度，验证物理相机点投到末帧并保持原图像顺序。"""
    from sensor_math import camera_projection_matrices, INTRINSIC
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0., 1., 2.]
    kinv, extrinsic, transforms = camera_projection_matrices(poses, INTRINSIC)
    ray = kinv @ np.array([499.5, 252., 1.]) * 3.
    projected = np.stack([(t @ extrinsic @ np.r_[ray, 1.])[:3] for t in transforms])
    # 3米光轴点经标定后位于前方约2.923米、右方0.006米、上方1.126米。
    np.testing.assert_allclose(projected[-1], [2.92324791, .00628719, -1.12577301], atol=2e-5)
    np.testing.assert_allclose(projected[:, 0], [.92324791, 1.92324791, 2.92324791], atol=2e-5)
    np.testing.assert_allclose(transforms[-1], np.eye(4), atol=1e-12)


def test_camera_relative_motion_is_in_latest_body_axes():
    """输入末帧左转90度的VO，验证旧帧2米世界位移投到末帧右轴，避免世界/机体混淆。"""
    from sensor_math import camera_projection_matrices, INTRINSIC
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[-1, :2, :2] = [[0., -1.], [1., 0.]]
    poses[-1, 0, 3] = 2.
    _, _, transforms = camera_projection_matrices(poses, INTRINSIC)
    np.testing.assert_allclose(transforms[0, :3, 3], [0., -2., 0.], atol=1e-12)
    np.testing.assert_allclose(transforms[-1], np.eye(4), atol=1e-12)


def test_native_crop_matches_full_opencv_warp_pixelwise():
    """输入随机纹理、亚像素中心、旋转和边界，验证局部定点采样与官方整图变换逐像素相同。"""
    import cv2
    from native_crop import native_chip
    image = np.random.default_rng(42).integers(0, 256, (768, 1024, 3), dtype=np.uint8)
    for center in [(499.5, 252.), (500.27, 404.16), (30., 50.)]:
        for angle in [0., .3945383267948965, -2.1234, np.pi/2]:
            for size in [(32, 32), (384, 384)]:
                cx, cy = center
                half = np.asarray(size)//2
                matrix = cv2.getRotationMatrix2D(center, angle*180/np.pi, 1.)
                expected = cv2.warpAffine(image, matrix, (1024, 768))[
                    int(np.round(cy-half[1])):int(np.round(cy+half[1])),
                    int(np.round(cx-half[0])):int(np.round(cx+half[0]))]
                np.testing.assert_array_equal(native_chip(image, cx, cy, angle, size), expected)
