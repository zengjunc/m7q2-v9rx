"""BEVLoc专用体素适配：保留原体素求和尺度及高度聚合，仅过滤深度和重分配体素内贡献。"""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import MethodType

import torch

ROOT = Path(__file__).resolve().parents[3]


def relative_voxel_features(features, ranks, quality):
    """输入点特征、体素rank与(0,1]质量，输出n*q/sum(q)重加权特征，保留原体素求和量级。"""
    if quality.shape != ranks.shape or len(features) != len(ranks):
        raise ValueError('Voxel quality and feature/rank counts differ')
    quality = quality.to(device=features.device, dtype=torch.float32).detach()
    if not bool(torch.isfinite(quality).all() & (quality > 0).all() & (quality <= 1).all()):
        raise ValueError('Expected finite voxel quality in (0,1]')
    if not len(ranks):
        return features
    _, inverse, counts = torch.unique(ranks, return_inverse=True, return_counts=True)
    totals = torch.zeros(len(counts), device=features.device, dtype=torch.float32)
    totals.scatter_add_(0, inverse, quality)
    factors = quality * counts[inverse].float() / totals[inverse]
    return features * factors[:, None]


def safe_cumsum(operator, features, geometry, ranks):
    """输入原QuickCumsum与已筛选点，空点集直接返回，非空时调用原聚合而不改变排序或累加。"""
    return (features, geometry) if not len(features) else operator.apply(features, geometry, ranks)


def patched_lift_forward(original, namespace, quality_reader, stereo):
    """输入官方源码、运行命名空间及当窗质量读取器，输出已审计的原适配版和新增插件版函数。"""
    tree = ast.parse(original)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'BEVLiftNet')
    function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    source = ast.unparse(function)
    before = 'grid_locs_filt = grid_locs[msk]'
    summation = 'out, geom_feats = QuickCumsum.apply(out, geom_feats, ranks)'
    if source.count(before) != 1 or source.count(summation) != 1:
        raise RuntimeError('Unrecognized official BEVLoc lift source')
    # 已验收paper_training.py已有的两项兼容修正，必须原样保留。
    baseline = source.replace(before, 'msk = msk & (depths.reshape(B * N, H * W) > 0)\n    ' + before)
    baseline = baseline.replace(summation, 'out, geom_feats = QuickCumsum.apply(out.float(), geom_feats, ranks)')
    scope = namespace.copy()
    exec(compile(baseline, '<bevloc_reviewed_baseline>', 'exec'), scope)
    reference = scope['forward']
    candidate = baseline.replace('msk = msk & (depths.reshape(B * N, H * W) > 0)',
        'msk = msk & torch.isfinite(depths.reshape(B * N, H * W)) & (depths.reshape(B * N, H * W) > 0)')
    if stereo:
        anchor = 'sorts = ranks.argsort()'
        if candidate.count(anchor) != 1:
            raise RuntimeError('Unrecognized voxel rank ordering')
        candidate = candidate.replace(anchor, '''quality = _depth_quality_reader()
    if quality is None or quality.numel() != depths.numel():
        raise ValueError('Stereo mode requires explicit same-window quality for every depth pixel')
    quality = quality.to(device=depths.device).reshape(B * N, H * W)
    feats_filt = _relative_voxel_features(feats_filt, ranks, quality[msk])
    ''' + anchor)
    candidate = candidate.replace('QuickCumsum.apply(out.float(), geom_feats, ranks)',
                                  '_safe_cumsum(QuickCumsum, out.float(), geom_feats, ranks)')
    scope.update(_depth_quality_reader=quality_reader, _relative_voxel_features=relative_voxel_features,
                 _safe_cumsum=safe_cumsum)
    exec(compile(candidate, '<bevloc_depth_plugin>', 'exec'), scope)
    return reference, scope['forward'], candidate


class BEVLocDepthPlugin:
    """输入已验收BEVLoc模型，显式替换同实例lift前向；每窗用with传质量，关闭后恢复原方法。"""

    def __init__(self, model, mode='none', source_path=None):
        """输入none/mask/stereo及可选官方路径，验证当前前向仍为已验收版本，不新增参数。"""
        if mode not in ('none', 'mask', 'stereo'):
            raise ValueError('Expected none, mask or stereo')
        self.mode, self.closed = mode, False
        self.quality = ContextVar(f'bevloc_quality_{id(self)}', default=None)
        self.source = None
        if mode == 'none':
            return
        self.lift = model.bev_net.bev_lift
        self.original = self.lift.forward
        source_path = Path(source_path or ROOT / 'external/BEVLoc/aeromatch/models/ground_networks.py')
        reference, forward, self.source = patched_lift_forward(source_path.read_text(), self.original.__func__.__globals__,
                                                             self.quality.get, mode == 'stereo')
        current = self.original.__func__.__code__
        if current.co_code != reference.__code__.co_code or current.co_names != reference.__code__.co_names:
            raise RuntimeError('Current lift differs from audited paper-training adapter; refuse replacing another variant')
        self.installed = MethodType(forward, self.lift)
        self.lift.forward = self.installed

    @contextmanager
    def use_quality(self, quality):
        """输入当窗按时间排列的BHW质量，建立限于本次test_step的上下文，异常时也清理。"""
        token = self.quality.set(quality)
        try:
            yield self
        finally:
            self.quality.reset(token)

    def close(self):
        """无输入，幂等恢复原实例forward，不修改官方类及文件。"""
        if not self.closed and self.mode != 'none':
            if self.lift.forward is not self.installed:
                raise RuntimeError('Lift changed externally; refuse overwriting')
            self.lift.forward = self.original
        self.closed = True
