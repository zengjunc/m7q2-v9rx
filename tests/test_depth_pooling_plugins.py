"""迁移行为回归：真实官方mapper对照、参数兼容、异常清理及左右一致性缓存身份。"""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'external/bev-patch-pf/src')]
from model.bev_mapper import LiftSplatBEVMapper
from geofusion.plugins.depth_pooling import DepthPoolingMapper, DepthPoolingPlugin
from geofusion.plugins.stereo_quality import StereoQualityProvider


class SmallModel(nn.Module):
    """输入特征与同帧info，调用真实官方mapper；避免引入大型骨干或GPU。"""

    def __init__(self):
        """无输入，构造单格投影的真实注意力mapper，输出可控模型。"""
        super().__init__()
        self.bev_mapper = LiftSplatBEVMapper(16, (2, 2))
        for parameter in self.bev_mapper.feat_attn.parameters():
            parameter.data.zero_()
        self.bev_mapper.compute_geometry = self.geometry

    def geometry(self, depth, *args):
        """输入BHW深度，输出每批独立的单格映射，不改变待测深度过滤与归一化。"""
        valid = torch.ones(depth.numel(), dtype=torch.bool, device=depth.device)
        indices = torch.arange(len(depth), device=depth.device).repeat_interleave(depth[0].numel()) * 4
        return valid, indices

    def forward(self, x, depth, aerial, info, pose):
        """输入原BF签名参数，输出真实mapper特征与mask，用于插件上下文检查。"""
        return self.bev_mapper(x, depth, info['K'], info['cam2enu'], info['resolution'])


def inputs(batch=1):
    """输入批大小，输出四个可分辨像素、正深度及BF投影信息。"""
    x = torch.arange(4.).reshape(1, 1, 2, 2).expand(batch, 16, 2, 2).clone()
    depth = torch.ones(batch, 2, 2)
    info = dict(K=torch.eye(3)[None].expand(batch, -1, -1),
                cam2enu=torch.eye(4)[None].expand(batch, -1, -1), resolution=torch.full((batch,), .3))
    return x, depth, None, info, None


def test_disabled_exact_identity_and_no_rng_change():
    """默认关闭时原模块、随机状态、输出和参数对象均不改变。"""
    model = SmallModel().eval()
    values = inputs()
    expected = model(*values)
    original = model.bev_mapper
    rng = torch.get_rng_state()
    with DepthPoolingPlugin(model):
        assert model.bev_mapper is original
        assert torch.equal(rng, torch.get_rng_state())
        assert all(torch.equal(a, b) for a, b in zip(expected, model(*values)))


def test_relative_weights_and_strict_state_dict():
    """混合q得到网格内相对加权平均，同格共同因子抵消，参数键与对象保持不变。"""
    model = SmallModel().eval()
    values = inputs()
    keys = list(model.state_dict())
    parameters = list(model.parameters())
    state = {key: value.clone() for key, value in model.state_dict().items()}
    original = model.bev_mapper
    with DepthPoolingPlugin(model, 'stereo'):
        assert list(model.state_dict()) == keys
        assert all(a is b for a, b in zip(parameters, model.parameters()))
        model.load_state_dict(state, strict=True)
        for q in [1., .25]:
            values[3]['depth_quality'] = torch.full_like(values[1], q)
            assert model(*values)[0][0, 0, -1, -1].item() == 1.5
        values[3]['depth_quality'] = torch.tensor([[[1., .25], [1., .25]]])
        assert model(*values)[0][0, 0, -1, -1].item() == pytest.approx(1.2)
    assert model.bev_mapper is original
    assert not model._forward_hooks and not model._forward_pre_hooks


def test_invalid_depth_empty_and_batch_isolation():
    """0、负数、NaN和Inf不能贡献特征；空批安全输出零，不影响其它样本。"""
    model = SmallModel().eval()
    values = inputs(2)
    values[1][0] = torch.tensor([[0., -1.], [float('nan'), float('inf')]])
    values[1][1, :, 1] = 0
    with DepthPoolingPlugin(model, 'mask'):
        bev, mask = model(*values)
        assert bev[0].count_nonzero() == mask[0].count_nonzero() == 0
        assert bev[1, 0, -1, -1].item() == 1.
        values[1].zero_()
        values[0].requires_grad_()
        bev, mask = model(*values)
        assert bev.count_nonzero() == mask.count_nonzero() == 0
        bev.sum().backward()
        assert torch.isfinite(values[0].grad).all()


def test_missing_invalid_quality_and_exception_cleanup():
    """缺失或非法质量必须报错；失败后不保留上一帧质量，插件可继续使用并卸载。"""
    model = SmallModel().eval()
    values = inputs()
    with DepthPoolingPlugin(model, 'stereo') as handle:
        with pytest.raises(ValueError, match='same-frame'):
            model(*values)
        assert handle.quality.get() is None and not handle.tokens.get()
        for q in [0., -1., 2., float('nan')]:
            values[3]['depth_quality'] = torch.full_like(values[1], q)
            with pytest.raises(ValueError, match='depth_quality'):
                model(*values)
            assert handle.quality.get() is None
        values[3]['depth_quality'] = torch.ones_like(values[1])
        model(*values)
        with pytest.raises(ValueError, match='already installed'):
            DepthPoolingPlugin(model, 'mask')
    handle.close()


def test_unknown_architecture_refused():
    """不将BF注意力平均聚合静默套到BEVLoc等不同架构。"""
    with pytest.raises(TypeError, match='BEVLoc'):
        DepthPoolingPlugin(nn.Identity(), 'stereo')


def test_stereo_rules_cache_reuse_and_input_invalidation(tmp_path):
    """一致与未知点保留、矛盾点降权；q变更复用缓存，输入变更自动生成新缓存。"""
    scene = tmp_path / 'scene'
    for name in ['depth', 'left', 'right']:
        (scene / name).mkdir(parents=True)
    depth = np.zeros((2, 16), dtype=np.uint16)
    depth[0, 12:15] = 10015
    cv2.imwrite(str(scene / 'depth/000.png'), depth)
    for name in ['left', 'right']:
        cv2.imwrite(str(scene / name / '000.png'), np.zeros_like(depth, dtype=np.uint8))
    disparity = np.full(depth.shape, -128, dtype=np.int16)
    disparity[0, 2:4] = [-10, -8]
    matcher = SimpleNamespace(compute=lambda right, left: disparity * 16)
    module = 'geofusion.plugins.stereo_quality.cv2.StereoSGBM_create'
    cache = tmp_path / 'cache'
    with patch(module, return_value=matcher):
        quality = StereoQualityProvider(cache).quality(scene / 'depth/000.png', depth.shape)
    assert quality[0, 12:15].tolist() == [1., .25, 1.]
    assert not (scene / 'stereo_conflict').exists()
    with patch(module, side_effect=AssertionError('cache must be reused')):
        quality = StereoQualityProvider(cache, .5).quality(scene / 'depth/000.png', depth.shape)
        assert quality[0, 13] == .5
    depth[0, 0] = 1000
    cv2.imwrite(str(scene / 'depth/000.png'), depth)
    with patch(module, return_value=matcher):
        StereoQualityProvider(cache).quality(scene / 'depth/000.png', depth.shape)
    assert len(list(cache.rglob('*.npz'))) == 2
    with pytest.raises(FileNotFoundError):
        StereoQualityProvider(cache).quality(scene / 'depth/missing.png', depth.shape)
