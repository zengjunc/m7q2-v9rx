"""左右一致性软权重：迁移原SGBM规则，缓存按输入内容和算法版本隔离，不写数据目录。"""
import hashlib
import json
from pathlib import Path
import uuid

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
FOCAL_BASELINE = 100.14994812011719


def stereo_conflict(depth_m, left, right, focal_baseline=FOCAL_BASELINE, threshold_px=1.):
    """输入原生分辨率米制左深度及校正灰度左右图，输出可检验且残差超阈值的布尔矛盾mask。"""
    if depth_m.ndim != 2 or left.shape != depth_m.shape or right.shape != depth_m.shape:
        raise ValueError('Rectified left/right/depth must have the same native HxW shape')
    if not np.isfinite(focal_baseline) or focal_baseline <= 0 or not np.isfinite(threshold_px) or threshold_px <= 0:
        raise ValueError('Expected positive finite calibration and residual threshold')
    matcher = cv2.StereoSGBM_create(minDisparity=-127, numDisparities=128, blockSize=5,
        P1=200, P2=800, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
        speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    right_disp = matcher.compute(right, left).astype(np.float32) / 16
    valid = np.isfinite(depth_m) & (depth_m >= .1) & (depth_m <= 65.5)
    disparity = np.divide(focal_baseline, depth_m, out=np.zeros_like(depth_m), where=valid)
    x = np.rint(np.arange(depth_m.shape[1])[None, :] - disparity).astype(np.int32)
    sampled = np.take_along_axis(right_disp, x.clip(0, depth_m.shape[1] - 1), axis=1)
    checked = valid & (x >= 0) & (x < depth_m.shape[1]) & (sampled < 0) & (sampled >= -127)
    return checked & (np.abs(disparity + sampled) > threshold_px)


class StereoQualityProvider:
    """输入原始RGB-D路径，输出指定尺寸像素质量；仅缓存矛盾mask，q调整无需重算。"""

    def __init__(self, cache_root=None, conflict_weight=.25, focal_baseline=FOCAL_BASELINE, threshold_px=1., depth_scale=.001):
        """输入缓存根、q、标定与深度比例；输出惰性提供器，不扫描或写入源数据。"""
        if not np.isfinite(conflict_weight) or not 0 < conflict_weight <= 1:
            raise ValueError('conflict_weight must be finite and in (0,1]')
        if not all(np.isfinite(value) and value > 0 for value in [focal_baseline, threshold_px, depth_scale]):
            raise ValueError('Invalid calibration, threshold or depth unit scale')
        self.cache_root = Path(cache_root) if cache_root is not None else ROOT / 'outputs/cache/stereo_pooling'
        self.conflict_weight = conflict_weight
        self.rule = dict(version='m7q2_lr_sgbm_v2_compressed_content_cache', focal_baseline=focal_baseline,
                         threshold_px=threshold_px, depth_scale=depth_scale, opencv=cv2.__version__)

    def quality(self, depth_path, shape, left_path=None, right_path=None):
        """输入深度路径与目标HW，可显式指定配对左右图；输出CPU float32质量，不读取GT。"""
        depth_path = Path(depth_path)
        scene = depth_path.parent.parent
        paths = [depth_path, Path(left_path) if left_path else scene / 'left' / depth_path.name,
                 Path(right_path) if right_path else scene / 'right' / depth_path.name]
        payloads = [path.read_bytes() for path in paths]
        source_hashes = [hashlib.sha256(value).hexdigest() for value in payloads]
        identity = dict(rule=self.rule, sources=source_hashes)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        target = self.cache_root / scene.name / f'{key}.npz'
        depth = cv2.imdecode(np.frombuffer(payloads[0], np.uint8), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2:
            raise ValueError(f'Unreadable single-channel depth: {depth_path}')
        if target.exists():
            with np.load(target,allow_pickle=False) as archive:
                conflict=archive['conflict']
            if conflict.dtype != np.bool_ or conflict.shape != depth.shape:
                raise ValueError(f'Invalid stereo cache: {target}')
        else:
            left, right = [cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_GRAYSCALE) for value in payloads[1:]]
            if left is None or right is None:
                raise ValueError('Unreadable rectified stereo image')
            conflict = stereo_conflict(depth.astype(np.float32) * self.rule['depth_scale'], left, right,
                                       self.rule['focal_baseline'], self.rule['threshold_px'])
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,conflict=conflict)
            temporary.replace(target)
            metadata = dict(identity, paths=[str(path.resolve()) for path in paths])
            metadata_tmp = temporary.with_suffix('.json.tmp')
            metadata_tmp.write_text(json.dumps(metadata, indent=2))
            metadata_tmp.replace(target.with_suffix('.json'))
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError('Expected positive target H,W')
        resized = cv2.resize(conflict.astype(np.uint8), (int(shape[1]), int(shape[0])), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(np.where(resized, self.conflict_weight, 1.).astype(np.float32))
