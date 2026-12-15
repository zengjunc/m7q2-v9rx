"""迁移m7q2-v9rx的有效深度投影和双目软聚合，保留原注意力与网格归一化。"""
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F


class DepthPoolingMapper(nn.Module):
    """输入已有BF mapper及帧质量读取器，复用原参数，输出屏蔽或相对加权后的BEV及mask。"""

    def __init__(self, original, quality_reader):
        """输入已加载权重的mapper和无参质量读取器，保持原state_dict键及参数对象不变。"""
        super().__init__()
        self.bev_shape = original.bev_shape
        self.feat_attn = original.feat_attn
        self.log_temp = original.log_temp
        self.compute_geometry = original.compute_geometry
        self.quality_reader = quality_reader
        self.train(original.training)

    def forward(self, x, depth, K, cam2enu, resolution, depth_quality=None):
        """输入BCHW特征、米制BHW深度与投影参数，输出原形状BEV；可选质量须有限且在(0,1]。"""
        batch, height, width = depth.shape
        channels = x.shape[1]
        nx, ny = self.bev_shape
        quality = depth_quality if depth_quality is not None else self.quality_reader()
        if quality is not None:
            quality = torch.as_tensor(quality, device=depth.device, dtype=torch.float32).detach()
            if quality.shape != depth.shape or not bool(torch.isfinite(quality).all() & (quality > 0).all() & (quality <= 1).all()):
                raise ValueError('depth_quality must match BHW depth, be finite, and lie in (0,1]')
        valid, indices = self.compute_geometry(depth, K, cam2enu, resolution)
        good = (torch.isfinite(depth) & (depth > 0)).reshape(-1)
        indices = indices[good[valid]]
        valid = valid & good
        if not bool(valid.any()):
            # 空输入没有几何贡献；保留对特征的有限零梯度以支持外部训练代码。
            return (x.new_zeros((batch, channels, nx, ny)) + x.sum() * 0,
                    x.new_zeros((batch, 1, nx, ny)))
        up = F.interpolate(x, size=(height, width), mode='bilinear', align_corners=False)
        clean = torch.nan_to_num(depth, nan=0., posinf=100., neginf=0.)
        normalized = (clean.unsqueeze(1).clamp(0, 100.) / 100.).to(x.dtype)
        logits = self.feat_attn(torch.cat([up, normalized], dim=1))
        if quality is not None:
            # 与迁移源一致：最终权重乘q，然后仍在每个网格内归一化。
            logits = logits + self.log_temp.exp() * quality.unsqueeze(1).log()
        log_weights = logits / self.log_temp.exp()
        features = up.permute(0, 2, 3, 1).reshape(-1, channels)[valid].float()
        log_weights = log_weights.permute(0, 2, 3, 1).reshape(-1, 1)[valid].float()
        weights = torch.exp(log_weights - log_weights.max())
        totals = torch.zeros(batch * nx * ny, 1, device=x.device, dtype=torch.float32)
        totals.scatter_add_(0, indices.unsqueeze(-1), weights)
        weighted = features * weights / totals[indices].clamp_min(1e-4)
        bev = torch.zeros(batch * nx * ny, channels, device=x.device, dtype=torch.float32)
        bev.scatter_add_(0, indices.unsqueeze(-1).expand(-1, channels), weighted)
        bev = bev.view(batch, nx, ny, channels).permute(0, 3, 1, 2).to(x.dtype)
        mask = (totals > 1e-6).view(batch, nx, ny, 1).permute(0, 3, 1, 2).to(x.dtype)
        return bev.flip(2, 3).contiguous(), mask.flip(2, 3).contiguous()


class DepthPoolingPlugin:
    """输入已加载BF模型和none/mask/stereo模式，显式安装或卸载同实例插件；不修改全局类。"""

    def __init__(self, model, mode='none'):
        """输入模型及模式；默认不替换任何模块，stereo要求每次info提供对应帧depth_quality。"""
        if mode not in ('none', 'mask', 'stereo'):
            raise ValueError('Expected none, mask or stereo')
        self.model, self.mode, self.closed = model, mode, False
        self.handles = []
        self.quality = ContextVar(f'depth_quality_{id(self)}', default=None)
        self.tokens = ContextVar(f'depth_tokens_{id(self)}', default=())
        if mode == 'none':
            return
        original = getattr(model, 'bev_mapper', None)
        if original is None or not all(hasattr(original, key) for key in ['feat_attn', 'log_temp', 'compute_geometry', 'bev_shape']):
            raise TypeError('This adapter requires BEV-Patch-Net lift-splat attention pooling; BEVLoc needs a separate voxel adapter')
        if isinstance(original, DepthPoolingMapper):
            raise ValueError('Depth pooling already installed; close the existing plugin first')
        self.original = original
        self.mapper = DepthPoolingMapper(original, self.quality.get)
        model.bev_mapper = self.mapper
        self.handles = [model.register_forward_pre_hook(self.before_forward, with_kwargs=True),
                        model.register_forward_hook(self.after_forward, with_kwargs=True, always_call=True)]

    def before_forward(self, model, args, kwargs):
        """输入原模型调用参数，从明确的info字典取得当帧质量，输出不变参数并建立可恢复上下文。"""
        token = self.quality.set(None)
        self.tokens.set(self.tokens.get() + (token,))
        info = kwargs.get('info', args[3] if len(args) > 3 else {})
        quality = info.get('depth_quality') if self.mode == 'stereo' else None
        if self.mode == 'stereo' and quality is None:
            raise ValueError('Stereo mode requires explicit same-frame info[depth_quality]')
        self.quality.set(quality)

    def after_forward(self, model, args, kwargs, output):
        """输入原前向结果，成功或异常均清理当前帧质量，防止跨帧复用；输出保持原样。"""
        tokens = self.tokens.get()
        if tokens:
            self.quality.reset(tokens[-1])
            self.tokens.set(tokens[:-1])

    def close(self):
        """无输入，幂等卸载钩子并恢复原mapper；前向过程中不允许卸载。"""
        if self.closed:
            return
        if self.tokens.get():
            raise RuntimeError('Cannot remove a plugin during model forward')
        if self.mode != 'none':
            if self.model.bev_mapper is not self.mapper:
                raise RuntimeError('Mapper changed externally; refuse overwriting another plugin')
            for handle in self.handles:
                handle.remove()
            self.model.bev_mapper = self.original
        self.closed = True

    def __enter__(self):
        """无输入，返回已安装的插件句柄，供with范围内推理使用。"""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """输入with异常信息，恢复原模型；不吞掉异常。"""
        self.close()
