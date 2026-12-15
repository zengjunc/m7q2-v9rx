"""Loc²独立深度插件入口：保留原几何有效性筛选，按显式组件处理定位结果。"""
import numpy as np
import torch

from .loc2_paper_adapter import Loc2PaperAdapter
from geofusion.plugins.independent_depth import IndependentDepthPlugins


class IndependentLoc2DepthAdapter(Loc2PaperAdapter):
    """输入原权重与两个开关，输出独立屏蔽校验和双目求解后的原格式定位结果。"""

    def __init__(self, *args, depth_mode='none', **kwargs):
        """输入原构造参数和兼容模式，安装独立组件，不重新初始化模型参数。"""
        modes = {'none': (False, False), 'mask': (True, False), 'stereo-only': (False, True), 'stereo': (True, True)}
        if depth_mode not in modes:
            raise ValueError('Unknown depth mode')
        super().__init__(*args, **kwargs)
        self._depth_components = {}
        self.depth_plugins = IndependentDepthPlugins(self, 'loc2', *modes[depth_mode])

    @torch.inference_mode()
    def __call__(self, frame, roi, max_matches=1024, depth_quality=None):
        """输入无GT帧、ROI与可选质量，执行原对应选择，再按独立插件处理结果。"""
        result = super().__call__(frame, roi, max_matches=max_matches)
        result['unweighted_match_confidence'] = result['match_confidence'].copy()
        result['baseline_estimated_pose'] = None if result['estimated_pose'] is None else result['estimated_pose'].copy()
        result['depth_quality_selected'] = np.ones(len(result['match_confidence']), dtype=np.float64)
        for key in ['mask', 'stereo']:
            plugin = self._depth_components.get(key)
            if plugin is not None:
                result = plugin.process(result, depth_quality)
        if 'stereo' not in self._depth_components and depth_quality is not None:
            raise ValueError('Quality supplied while stereo is disabled')
        return result
