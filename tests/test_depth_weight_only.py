"""仅加权消融的语义检查：原mapper、零深度贡献、相对权重及钩子异常恢复。"""
from pathlib import Path
import sys

import math
import unittest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'external/bev-patch-pf/src')]
from model.bev_mapper import LiftSplatBEVMapper
from geofusion.plugins.depth_pooling import DepthPoolingPlugin
from geofusion.plugins.independent_depth import StereoAggregationPlugin as StereoWeightOnlyPlugin


class SmallModel(nn.Module):
    """输入原BF签名，使用真实作者mapper及可控单格几何，输出BEV与mask。"""

    def __init__(self):
        """无输入，固定注意力为零以便手算各像素的相对贡献。"""
        super().__init__()
        self.bev_mapper = LiftSplatBEVMapper(16, (2, 2))
        for parameter in self.bev_mapper.feat_attn.parameters():
            parameter.data.zero_()
        self.bev_mapper.compute_geometry = self.geometry

    def geometry(self, depth, *args):
        """输入深度，全部投影至同一格，显式暴露额外mask与原几何规则的差别。"""
        return torch.ones(depth.numel(), dtype=torch.bool), torch.zeros(depth.numel(), dtype=torch.long)

    def forward(self, x, ground_depth, aerial, info, pose):
        """输入BF参数，输出不经其它变换的原mapper计算结果。"""
        return self.bev_mapper(x, ground_depth, info['K'], info['cam2enu'], info['resolution'])


def inputs():
    """无输入，返回四个可分辨像素和其中一个零深度，同格非均匀q用于手算。"""
    return [torch.arange(4.).reshape(1, 1, 2, 2).expand(1, 16, 2, 2).clone(),
            torch.tensor([[[1., 1.], [1., 0.]]]), None,
            dict(K=torch.eye(3)[None], cam2enu=torch.eye(4)[None], resolution=torch.tensor([.3]),
                 depth_quality=torch.tensor([[[1., .25], [1., 1.]]])), None]


def test_weighting_preserves_zero_depth_contribution_and_original_mapper():
    """非均匀q只改变相对贡献；零深度仍遵守原几何，能与mask+stereo明确区分。"""
    model, values = SmallModel().eval(), inputs()
    original = model.bev_mapper
    keys, parameters, rng = list(model.state_dict()), list(model.parameters()), torch.get_rng_state()
    with StereoWeightOnlyPlugin(model):
        assert model.bev_mapper is original
        assert list(model.state_dict()) == keys
        assert all(a is b for a, b in zip(parameters, model.parameters()))
        assert torch.equal(rng, torch.get_rng_state())
        bev, _ = model(*values)
        assert math.isclose(bev[0, 0, -1, -1].item(), 5.25 / 3.25, rel_tol=1e-6)
    with DepthPoolingPlugin(model, 'stereo'):
        bev, _ = model(*values)
        assert bev[0, 0, -1, -1].item() == (2.25 / 2.25)
    assert not original.feat_attn._forward_hooks


def test_unity_is_exact_official_with_zero_depth():
    """全部q=1时输出逐元素等于原版，覆盖额外mask会删除的零深度像素。"""
    model, values = SmallModel().eval(), inputs()
    expected = model(*values)
    values[3]['depth_quality'].fill_(1.)
    with StereoWeightOnlyPlugin(model):
        assert all(torch.equal(a, b) for a, b in zip(expected, model(*values)))


def test_weight_only_and_masked_stereo_agree_when_all_depth_valid():
    """正有限深度时两分支使用同一相对权重公式，隔离几何筛选这一消融变量。"""
    model, values = SmallModel().eval(), inputs()
    values[1].fill_(1.)
    with StereoWeightOnlyPlugin(model):
        expected = model(*values)
    with DepthPoolingPlugin(model, 'stereo'):
        assert all(torch.equal(a, b) for a, b in zip(expected, model(*values)))


def test_bad_quality_and_exception_restore_context():
    """缺质量、非法权重和重复安装明确报错；失败后可再次调用且不遗留上一帧权重。"""
    model, values = SmallModel().eval(), inputs()
    with StereoWeightOnlyPlugin(model) as plugin:
        with unittest.TestCase().assertRaisesRegex(ValueError, 'already installed'):
            StereoWeightOnlyPlugin(model)
        del values[3]['depth_quality']
        with unittest.TestCase().assertRaisesRegex(ValueError, 'same-frame'):
            model(*values)
        assert plugin.quality.get() is None and not plugin.tokens.get()
        for q in [0., -1., float('nan'), 2.]:
            values[3]['depth_quality'] = torch.full_like(values[1], q)
            with unittest.TestCase().assertRaisesRegex(ValueError, 'depth_quality'):
                model(*values)
            assert plugin.quality.get() is None and not plugin.tokens.get()
        values[3]['depth_quality'].fill_(1.)
        model(*values)
    assert not model._forward_pre_hooks and not model._forward_hooks


def load_tests(loader, tests, pattern):
    """输入标准库测试发现参数，输出四项真实mapper语义测试，无需新增测试依赖。"""
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in sorted(globals().items())
                              if name.startswith('test_') and callable(value))


if __name__ == '__main__':
    unittest.main()
