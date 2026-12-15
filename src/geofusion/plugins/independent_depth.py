"""可独立安装、组合及卸载的有效深度屏蔽和双目相对权重插件。"""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from .depth_pooling import DepthPoolingMapper, DepthPoolingPlugin
from .bevloc_depth_pooling import patched_lift_forward

ROOT = Path(__file__).resolve().parents[3]


class _BEVLocState:
    """输入BEVLoc实例，协调两个插件对同一lift的改装，保留原始方法及独立质量上下文。"""

    def __init__(self, model):
        """输入模型，校验原lift身份并保存方法，不改变网络参数或随机状态。"""
        self.model, self.lift = model, model.bev_net.bev_lift
        self.original = self.lift.forward
        self.had_instance_forward = 'forward' in self.lift.__dict__
        self.text = (ROOT / 'external/BEVLoc/aeromatch/models/ground_networks.py').read_text()
        self.quality = ContextVar(f'independent_bevloc_quality_{id(self)}', default=None)
        reference, _, _ = patched_lift_forward(self.text, self.original.__func__.__globals__, self.quality.get, False)
        code = self.original.__func__.__code__
        if code.co_code != reference.__code__.co_code or code.co_names != reference.__code__.co_names:
            raise RuntimeError('BEVLoc lift differs from reviewed baseline')
        self.mask = self.stereo = False
        self.active = 0
        self.installed = self.original
        self.source = None

    def rebuild(self):
        """无输入，按两个独立开关重建原聚合；全部卸载时恢复原方法对象。"""
        if self.active:
            raise RuntimeError('Cannot change plug-ins during a quality context')
        if self.lift.forward != self.installed:
            raise RuntimeError('Lift changed externally')
        if not self.mask and not self.stereo:
            if self.had_instance_forward:
                self.lift.forward = self.original
            else:
                del self.lift.forward
            del self.model._independent_depth_state
            return
        _, forward, source = patched_lift_forward(self.text, self.original.__func__.__globals__, self.quality.get, self.stereo)
        if not self.mask:
            old = 'msk = msk & torch.isfinite(depths.reshape(B * N, H * W)) & (depths.reshape(B * N, H * W) > 0)'
            if source.count(old) != 1:
                raise RuntimeError('Unknown finite-mask source anchor')
            source = source.replace(old, 'msk = msk & (depths.reshape(B * N, H * W) > 0)')
            scope = forward.__globals__.copy()
            exec(compile(source, '<bevloc_stereo_without_extra_mask>', 'exec'), scope)
            forward = scope['forward']
        self.source = source
        self.installed = MethodType(forward, self.lift)
        self.lift.forward = self.installed


def _bevloc_state(model):
    """输入模型，返回现有协调状态或新建未激活的状态。"""
    state = getattr(model, '_independent_depth_state', None)
    if state is None:
        state = _BEVLocState(model)
        model._independent_depth_state = state
    return state


class InvalidDepthMaskPlugin:
    """输入模型及后端，仅启用额外深度屏蔽；不读取左右图或改变双目权重。"""

    def __init__(self, model, backend='bf'):
        """输入bf/bevloc/loc2模型，安装同实例屏蔽组件并保存恢复句柄。"""
        self.model, self.backend, self.closed = model, backend, False
        if backend == 'bf':
            self.handle = DepthPoolingPlugin(model, 'mask')
        elif backend == 'bevloc':
            self.state = _bevloc_state(model)
            if self.state.active:
                raise RuntimeError('Cannot change plug-ins in an active quality context')
            if self.state.mask:
                raise ValueError('Invalid-depth mask already installed')
            self.state.mask = True
            self.state.rebuild()
        elif backend == 'loc2':
            if not hasattr(model, '_depth_components'):
                raise TypeError('Use IndependentLoc2DepthAdapter')
            if 'mask' in model._depth_components:
                raise ValueError('Invalid-depth mask already installed')
            model._depth_components['mask'] = self
        else:
            raise ValueError('Unknown backend')

    def process(self, result, quality=None):
        """输入Loc²对应结果，核验基础几何筛选后的有效点；内置掩码已覆盖时保持结果。"""
        if not np.asarray(result['valid_depth_mask']).all():
            raise RuntimeError('Invalid depth entered selected correspondences')
        return result

    def close(self):
        """无输入，幂等卸载本屏蔽组件，保留仍启用的双目组件。"""
        if self.closed:
            return
        if self.backend == 'bf':
            self.handle.close()
        elif self.backend == 'bevloc':
            if self.state.active:
                raise RuntimeError('Cannot close active plug-ins')
            self.state.mask = False
            self.state.rebuild()
        else:
            self.model._depth_components.pop('mask')
        self.closed = True

    def __enter__(self):
        """无输入，返回可单独卸载的屏蔽组件。"""
        return self

    def __exit__(self, *error):
        """输入上下文异常信息，恢复原组件且不吞异常。"""
        self.close()


class StereoAggregationPlugin:
    """输入模型及后端，仅施加双目相对权重，不额外删除深度点。"""

    def __init__(self, model, backend='bf'):
        """输入bf/bevloc/loc2模型，安装独立质量组件，不增加网络参数。"""
        self.model, self.backend, self.closed = model, backend, False
        self.quality = ContextVar(f'independent_stereo_quality_{id(self)}', default=None)
        self.tokens = ContextVar(f'independent_stereo_tokens_{id(self)}', default=())
        if backend == 'bf':
            if getattr(model, '_independent_stereo', False):
                raise ValueError('Stereo already installed')
            self.mapper = model.bev_mapper
            if not isinstance(self.mapper, DepthPoolingMapper) and self.mapper.__class__.__name__ != 'LiftSplatBEVMapper':
                raise TypeError('Expected original or mask-only BF mapper')
            model._independent_stereo = True
            self.handles = [model.register_forward_pre_hook(self.before_forward, with_kwargs=True),
                self.mapper.feat_attn.register_forward_hook(self.weight_logits),
                model.register_forward_hook(self.after_forward, with_kwargs=True, always_call=True)]
        elif backend == 'bevloc':
            self.state = _bevloc_state(model)
            if self.state.active:
                raise RuntimeError('Cannot change plug-ins in an active quality context')
            if self.state.stereo:
                raise ValueError('Stereo already installed')
            self.state.stereo = True
            self.state.rebuild()
        elif backend == 'loc2':
            if not hasattr(model, '_depth_components'):
                raise TypeError('Use IndependentLoc2DepthAdapter')
            if 'stereo' in model._depth_components:
                raise ValueError('Stereo already installed')
            model._depth_components['stereo'] = self
        else:
            raise ValueError('Unknown backend')

    def before_forward(self, model, args, kwargs):
        """输入BF调用参数，读取当帧质量并记录可恢复上下文，原深度保持不变。"""
        token = self.quality.set(None)
        self.tokens.set(self.tokens.get() + (token,))
        info = kwargs.get('info', args[3] if len(args) > 3 else {})
        depth = kwargs.get('ground_depth', args[1] if len(args) > 1 else None)
        if depth is None or 'depth_quality' not in info:
            raise ValueError('Stereo requires same-frame depth_quality')
        q = torch.as_tensor(info['depth_quality'], device=depth.device, dtype=torch.float32).detach()
        if q.shape != depth.shape or not bool(torch.isfinite(q).all() & (q > 0).all() & (q <= 1).all()):
            raise ValueError('depth_quality must match depth and be finite in (0,1]')
        self.quality.set(q)

    def weight_logits(self, module, args, output):
        """输入原BF注意力logit，输出同温度的log(q)修正，后续沿用原聚合。"""
        q = self.quality.get()
        if q is None:
            raise ValueError('No same-frame quality context')
        if output.shape != (q.shape[0], 1, *q.shape[1:]):
            raise ValueError('Unexpected attention shape')
        return output if bool((q == 1).all()) else output + self.mapper.log_temp.exp() * q.unsqueeze(1).log()

    def after_forward(self, model, args, kwargs, output):
        """输入前向结果，正常或异常均清理当帧权重，输出保持原样。"""
        tokens = self.tokens.get()
        if tokens:
            self.quality.reset(tokens[-1])
            self.tokens.set(tokens[:-1])

    @contextmanager
    def use_quality(self, quality):
        """输入BEVLoc当窗质量，建立异常安全上下文，不允许其中安装或卸载插件。"""
        if self.closed:
            raise RuntimeError('Plugin closed')
        if self.backend != 'bevloc':
            raise TypeError('Window context is only used by BEVLoc')
        token = self.state.quality.set(quality)
        self.state.active += 1
        try:
            yield self
        finally:
            self.state.active -= 1
            self.state.quality.reset(token)

    def process(self, result, quality):
        """输入Loc²原对应和当帧质量，仅重算相对加权刚体位姿，保持对应选择。"""
        from geofusion.models.loc2_paper_adapter import solve_official_correspondences
        from geofusion.geometry.se2 import transform_points
        if quality is None:
            raise ValueError('Stereo requires same-frame depth_quality')
        q = quality.detach().cpu().numpy() if torch.is_tensor(quality) else np.asarray(quality)
        if q.shape != tuple(self.model.ground_hw) or not np.isfinite(q).all() or np.any((q <= 0) | (q > 1)):
            raise ValueError('Invalid quality shape or values')
        uv = np.rint(result['ground_uv']).astype(np.int64)
        if len(uv) and (np.any(uv < 0) or np.any(uv[:, 0] >= q.shape[1]) or np.any(uv[:, 1] >= q.shape[0])):
            raise ValueError('Quality coordinates outside image')
        selected = q[uv[:, 1], uv[:, 0]].astype(np.float64)
        result['depth_quality_selected'] = selected
        if np.all(selected == 1):
            return result
        p, target = result['ground_points_2d'], result['aerial_points_utm']
        weighted = result['match_confidence'] * selected
        solved = solve_official_correspondences(p, target, weighted, self.model.device, self.model.pose_solver == 'similarity')
        pose, scale = solved if solved is not None else (None, 1.)
        residual = np.linalg.norm(transform_points(p, pose, scale) - target, axis=1) if pose is not None else np.empty(0)
        result.update(estimated_pose=pose, estimated_scale=scale, solver_accepted=solved is not None,
            geometry_valid=solved is not None, match_confidence=weighted, residuals=residual)
        return result

    def close(self):
        """无输入，幂等卸载权重组件，保留屏蔽插件及原网络参数。"""
        if self.closed:
            return
        if self.backend == 'bf':
            if self.tokens.get():
                raise RuntimeError('Cannot close active plug-ins')
            for handle in self.handles:
                handle.remove()
            del self.model._independent_stereo
        elif self.backend == 'bevloc':
            if self.state.active:
                raise RuntimeError('Cannot close active plug-ins')
            self.state.stereo = False
            self.state.rebuild()
        else:
            self.model._depth_components.pop('stereo')
        self.closed = True

    def __enter__(self):
        """无输入，返回独立的双目组件。"""
        return self

    def __exit__(self, *error):
        """输入上下文异常信息，卸载双目组件，不吞异常。"""
        self.close()


class IndependentDepthPlugins:
    """输入两个独立开关，组合已有组件并提供与原评测循环兼容的质量上下文。"""

    def __init__(self, model, backend='bf', mask_invalid=False, stereo=False):
        """输入模型、后端及开关，原子安装组件；安装失败时恢复已安装部分。"""
        self.stack, self.stereo_handle = ExitStack(), None
        self.model, self.backend = model, backend
        try:
            if mask_invalid:
                self.stack.enter_context(InvalidDepthMaskPlugin(model, backend))
            if stereo:
                self.stereo_handle = self.stack.enter_context(StereoAggregationPlugin(model, backend))
        except BaseException:
            self.stack.close()
            raise

    @property
    def source(self):
        """无输入，输出BEVLoc当前实际生成的lift源码，其他后端返回空。"""
        state = getattr(self.model, '_independent_depth_state', None)
        return state.source if state else None

    @contextmanager
    def use_quality(self, quality):
        """输入当前BEVLoc窗口质量，双目关闭时保持原调用，开启时委托独立组件。"""
        if self.stereo_handle is None:
            yield self
        else:
            with self.stereo_handle.use_quality(quality):
                yield self

    def close(self):
        """无输入，逆序卸载自己安装的组件，重复调用不影响原模型。"""
        self.stack.close()
