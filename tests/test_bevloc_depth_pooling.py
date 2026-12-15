"""使用真实官方lift与QuickCumsum源码验证BEVLoc专用深度适配，不将合成测试当定位指标。"""
import ast
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from geofusion.plugins.bevloc_depth_pooling import BEVLocDepthPlugin, patched_lift_forward


class SmallFeatures(nn.Module):
    """输入小型多帧张量，输出同像素特征，保留一个参数用于检查权重兼容。"""

    def __init__(self):
        """无输入，初始化单位比例参数，不替代待测官方几何及聚合逻辑。"""
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def get_feature_maps(self, x, size):
        """输入BNC HW特征和原尺寸，输出BNCHW视图并保留梯度。"""
        return x.reshape(-1, x.shape[2], *size) * self.scale


def model_and_inputs():
    """无输入，加载真实官方lift/cumsum源码，构造两个不同时间片同体素点与单位投影。"""
    path = ROOT / 'external/BEVLoc/aeromatch/models/ground_networks.py'
    source = path.read_text()
    tree = ast.parse(source)
    cumsum = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'QuickCumsum')
    scope = dict(torch=torch, Frames=SimpleNamespace(IMG_FRAME=0, WORLD_FRAME=1))
    exec(compile(ast.Module(body=[cumsum], type_ignores=[]), str(path), 'exec'), scope)
    reference, _, _ = patched_lift_forward(source, scope, lambda: None, False)
    lift = nn.Module()
    lift.fe = SmallFeatures()
    lift.device, lift.img_feat_size, lift.marginalize_height = 'cpu', 1, 'max'
    lift.grid_size_pix = torch.tensor([4, 4, 2])
    lift.voxel_res = torch.tensor([10., 10., 10.])
    lift.forward = MethodType(reference, lift)
    model = nn.Module()
    model.bev_net = nn.Module()
    model.bev_net.bev_lift = lift
    x = torch.tensor([2., 6., 10., 14.]).reshape(2, 1, 1, 1, 2).requires_grad_()
    depth = torch.ones(2, 1, 2)
    frame = SimpleNamespace(get_P=lambda *args: [torch.eye(3).numpy(), torch.eye(4).numpy(), torch.eye(4).numpy()])
    return model, lift, x, depth, [frame, frame]


def test_unit_and_common_quality_preserve_original_sum_and_state():
    """全有效深度且同体素质量相同时，逐元素保持原体素求和，不误改成普通平均。"""
    model, lift, x, depth, frames = model_and_inputs()
    baseline = lift(x, depth, frames)
    state = list(model.state_dict())
    params = [id(p) for p in model.parameters()]
    original = lift.forward
    plugin = BEVLocDepthPlugin(model, 'stereo')
    for q in [1., .25]:
        with plugin.use_quality(torch.full_like(depth, q)):
            assert torch.equal(lift(x, depth, frames), baseline)
    assert params == [id(p) for p in model.parameters()]
    assert state == list(model.state_dict())
    plugin.close()
    plugin.close()
    assert lift.forward is original


def test_relative_weights_batch_isolation_and_finite_gradients():
    """同格2和6按1与0.25相对降权后保留n=2尺度；另一帧不受影响且梯度有限。"""
    model, lift, x, depth, frames = model_and_inputs()
    plugin = BEVLocDepthPlugin(model, 'stereo')
    quality = torch.tensor([[[1., .25]], [[1., 1.]]])
    with plugin.use_quality(quality):
        output = lift(x, depth, frames)
        assert output[0, 0, 1, 1].item() == pytest.approx(5.6)
        assert output[0, 1, 1, 1].item() == 24.
        output.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert plugin.quality.get() is None
    plugin.close()


def test_invalid_and_empty_depth_safe():
    """显式屏蔽0、负数、NaN与Inf；空体素集合不触发原cumsum空索引错误。"""
    model, lift, x, depth, frames = model_and_inputs()
    depth[:] = torch.tensor([[[0., -1.]], [[float('nan'), float('inf')]]])
    plugin = BEVLocDepthPlugin(model, 'mask')
    output = lift(x, depth, frames)
    assert torch.isfinite(output).all() and output.count_nonzero() == 0
    plugin.close()


def test_missing_quality_fails_and_context_clears():
    """缺失当前窗质量必须报错；异常后不携带上窗权重。"""
    model, lift, x, depth, frames = model_and_inputs()
    plugin = BEVLocDepthPlugin(model, 'stereo')
    with pytest.raises(ValueError, match='same-window'):
        with plugin.use_quality(None):
            lift(x, depth, frames)
    assert plugin.quality.get() is None
    plugin.close()
