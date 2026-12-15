"""独立插件的四组合、安装顺序、卸载与原组合数值兼容性测试。"""
from contextlib import ExitStack
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'external/Loc2'))

from test_depth_weight_only import SmallModel, inputs
from test_bevloc_depth_pooling import model_and_inputs
from geofusion.plugins.depth_pooling import DepthPoolingPlugin
from geofusion.plugins.bevloc_depth_pooling import BEVLocDepthPlugin
from geofusion.plugins.independent_depth import InvalidDepthMaskPlugin, StereoAggregationPlugin
from geofusion.models.loc2_independent_depth import IndependentLoc2DepthAdapter
from geofusion.models.loc2_paper_adapter import Loc2PaperAdapter


@pytest.mark.parametrize('mask,stereo', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('reverse', [False, True])
def test_bf_four_combinations_and_install_order(mask, stereo, reverse):
    """输入真实作者mapper，验证屏蔽和双目贡献独立、两个安装顺序一致且参数与随机状态不变。"""
    model, values = SmallModel().eval(), inputs()
    original = model.bev_mapper
    params, keys, rng = list(model.parameters()), list(model.state_dict()), torch.get_rng_state()
    classes = ([InvalidDepthMaskPlugin] if mask else []) + ([StereoAggregationPlugin] if stereo else [])
    if reverse:
        classes.reverse()
    with ExitStack() as stack:
        for cls in classes:
            stack.enter_context(cls(model))
        output, _ = model(*values)
        expected = (2.25 / 2.25 if mask else 5.25 / 3.25) if stereo else (1. if mask else 1.5)
        assert output[0, 0, -1, -1].item() == pytest.approx(expected)
        assert all(a is b for a, b in zip(params, model.parameters()))
        assert keys == list(model.state_dict())
        assert torch.equal(rng, torch.get_rng_state())
    assert model.bev_mapper is original
    assert not model._forward_hooks and not model._forward_pre_hooks
    assert not original.feat_attn._forward_hooks


def test_bf_old_combination_exact_and_independent_removal():
    """输入相同非均匀质量，验证新组合与旧stereo完全一致，单独卸载任一组件仍可运行。"""
    model, values = SmallModel().eval(), inputs()
    with DepthPoolingPlugin(model, 'stereo'):
        expected = model(*values)
    mask = InvalidDepthMaskPlugin(model)
    stereo = StereoAggregationPlugin(model)
    assert all(torch.equal(a, b) for a, b in zip(expected, model(*values)))
    mask.close()
    assert model(*values)[0][0, 0, -1, -1].item() == pytest.approx(5.25 / 3.25)
    mask = InvalidDepthMaskPlugin(model)
    stereo.close()
    assert model(*values)[0][0, 0, -1, -1].item() == 1.
    mask.close()


def test_bf_quality_error_cleanup_and_identity():
    """输入缺失或非法权重，验证异常清理；q=1时仅双目与原版逐元素相同。"""
    model, values = SmallModel().eval(), inputs()
    values[3]['depth_quality'].fill_(1.)
    expected = model(*values)
    with StereoAggregationPlugin(model) as stereo:
        assert all(torch.equal(a, b) for a, b in zip(expected, model(*values)))
        with pytest.raises(ValueError, match='already installed'):
            StereoAggregationPlugin(model)
        for q in [0., -1., float('nan'), 2.]:
            values[3]['depth_quality'].fill_(q)
            with pytest.raises(ValueError, match='depth_quality'):
                model(*values)
            assert stereo.quality.get() is None and not stereo.tokens.get()


@pytest.mark.parametrize('reverse', [False, True])
def test_bevloc_composition_preserves_old_and_can_remove_independently(reverse):
    """输入原lift/cumsum，验证双组件和旧组合逐元素一致，任意顺序安装与单独卸载均恢复。"""
    model, lift, x, depth, frames = model_and_inputs()
    original = lift.forward
    q = torch.tensor([[[1., .25]], [[1., 1.]]])
    old = BEVLocDepthPlugin(model, 'stereo')
    with old.use_quality(q):
        expected = lift(x, depth, frames)
    old.close()
    if reverse:
        stereo = StereoAggregationPlugin(model, 'bevloc')
        mask = InvalidDepthMaskPlugin(model, 'bevloc')
    else:
        mask = InvalidDepthMaskPlugin(model, 'bevloc')
        stereo = StereoAggregationPlugin(model, 'bevloc')
    with stereo.use_quality(q):
        assert torch.equal(lift(x, depth, frames), expected)
    mask.close()
    with stereo.use_quality(q):
        assert torch.equal(lift(x, depth, frames), expected)
    mask = InvalidDepthMaskPlugin(model, 'bevloc')
    stereo.close()
    assert torch.isfinite(lift(x, depth, frames)).all()
    mask.close()
    assert lift.forward is original
    assert not hasattr(model, '_independent_depth_state')


def test_bevloc_stereo_only_retains_baseline_depth_predicate():
    """输入真实lift，验证仅双目不注入额外isfinite深度筛选，缺质量时异常且上下文清空。"""
    model, lift, x, depth, frames = model_and_inputs()
    original = lift.forward
    with StereoAggregationPlugin(model, 'bevloc') as stereo:
        assert 'torch.isfinite(depths' not in stereo.state.source
        with pytest.raises(ValueError, match='same-window'):
            with stereo.use_quality(None):
                lift(x, depth, frames)
        assert stereo.state.quality.get() is None and stereo.state.active == 0
        with stereo.use_quality(torch.ones_like(depth)):
            assert torch.equal(lift(x, depth, frames), original(x, depth, frames))


def test_bevloc_class_bound_forward_restores_descriptor():
    """输入类绑定的真实lift方法，验证不同bound-method对象不被误判为外部改动，卸载恢复原绑定。"""
    model, lift, x, depth, frames = model_and_inputs()
    function = lift.forward.__func__
    lift.__class__ = type('ClassBoundLift', (type(lift),), {'forward': function})
    del lift.forward
    original = lift.forward
    assert lift.forward is not original and lift.forward == original
    with InvalidDepthMaskPlugin(model, 'bevloc'), StereoAggregationPlugin(model, 'bevloc') as stereo:
        with stereo.use_quality(torch.ones_like(depth)):
            assert torch.isfinite(lift(x, depth, frames)).all()
    assert 'forward' not in lift.__dict__
    assert lift.forward == original


def test_loc2_mask_and_stereo_are_independent_callbacks():
    """输入可控对应，验证Loc²基础筛选不变、q=1恒等、单独插拔和相对加权求解兼容。"""
    model = object.__new__(IndependentLoc2DepthAdapter)
    model._depth_components = {}
    model.ground_hw, model.device, model.pose_solver = (2, 2), 'cpu', 'rigid'
    p = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    result = dict(valid_depth_mask=np.ones(4, dtype=bool), match_confidence=np.ones(4),
        estimated_pose=np.array([2., 3., 0.]), ground_uv=p.copy(), ground_points_2d=p,
        aerial_points_utm=p + np.array([2., 3.]), estimated_scale=1.)
    with patch.object(Loc2PaperAdapter, '__call__', lambda *args, **kwargs: copy.deepcopy(result)):
        mask = InvalidDepthMaskPlugin(model, 'loc2')
        stereo = StereoAggregationPlugin(model, 'loc2')
        np.testing.assert_array_equal(model(None, None, depth_quality=np.ones((2, 2)))['estimated_pose'], result['estimated_pose'])
        with pytest.raises(ValueError, match='same-frame'):
            model(None, None)
        mask.close()
        weighted = model(None, None, depth_quality=np.array([[1., .25], [1., 1.]]))
        np.testing.assert_array_equal(weighted['match_confidence'], [1., .25, 1., 1.])
        np.testing.assert_allclose(weighted['estimated_pose'], result['estimated_pose'], atol=1e-6)
        stereo.close()
        assert not model._depth_components
        np.testing.assert_array_equal(model(None, None)['estimated_pose'], result['estimated_pose'])
