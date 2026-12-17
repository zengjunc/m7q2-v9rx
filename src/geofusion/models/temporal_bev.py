"""在 Lift-Splat 鸟瞰网格中按车辆运动对齐历史特征，再进行时间注意力融合。"""
from collections import deque

import torch
from torch import nn
from torch.nn import functional as F


def warp_bev(feature, mask, source_pose, target_pose, resolution, bev_shape):
    """把当前网格坐标映射到历史帧，采样历史特征和有效掩码。

    位姿表示从车体坐标系到世界坐标系的变换。车辆前方为 x 正向，对应行号减小。
    车辆左侧为 y 正向，对应列号减小。纵向范围为 [0, nx*r]，横向为 [-ny*r/2, ny*r/2]。
    """
    b, _, h, w = feature.shape
    nx, ny = bev_shape
    dtype, device = torch.float32, feature.device
    r = resolution.to(device=device, dtype=dtype).reshape(b, 1, 1)
    row = torch.arange(h, device=device, dtype=dtype).view(1, h, 1)
    col = torch.arange(w, device=device, dtype=dtype).view(1, 1, w)
    x = (nx - (row + 0.5) * nx / h) * r
    y = (ny / 2 - (col + 0.5) * ny / w) * r
    # 先求相对位移再转为 FP32，减小大坐标值相减时的精度损失。
    delta = (target_pose - source_pose).to(dtype=dtype, device=device)
    source_yaw = source_pose[:, 2].to(dtype=dtype, device=device)
    c, s = source_yaw.cos(), source_yaw.sin()
    tx = (c * delta[:, 0] + s * delta[:, 1])[:, None, None]
    ty = (-s * delta[:, 0] + c * delta[:, 1])[:, None, None]
    angle = delta[:, 2, None, None]
    xs = angle.cos() * x - angle.sin() * y + tx
    ys = angle.sin() * x + angle.cos() * y + ty
    grid = torch.stack((-2 * ys / (ny * r), 1 - 2 * xs / (nx * r)), dim=-1)
    inside = (grid.abs() <= 1).all(dim=-1).unsqueeze(1)
    aligned = F.grid_sample(feature.float(), grid, align_corners=False)
    support = F.grid_sample(mask.float(), grid, mode="nearest", align_corners=False)
    support = (support > 0.5) & inside
    return aligned.to(feature.dtype), support


class TemporalBEV(nn.Module):
    """在各个 BEV 网格内独立融合时间信息，残差门控初值为零。

    空间编码器提供空间上下文。默认配置下，每个网格最多使用当前帧和两帧历史观测。
    """
    def __init__(self, channels=128, heads=4, offsets=(5, 10), dropout=0.0):
        super().__init__()
        self.offsets = tuple(int(v) for v in offsets)
        if not self.offsets or any(v < 1 for v in self.offsets):
            raise ValueError("历史帧间隔必须为正整数")
        self.norm = nn.LayerNorm(channels)
        self.time_embed = nn.Sequential(nn.Linear(4, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.attention = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * 2),
                                 nn.GELU(), nn.Linear(channels * 2, channels))
        self.gate = nn.Parameter(torch.zeros(()))
        self.memory = deque(maxlen=max(self.offsets) + 1)

    def reset(self):
        self.memory.clear()

    def forward(self, current, current_mask, history, pose, timestamp, resolution, bev_shape):
        if not history:
            return current
        b, c, h, w = current.shape
        features, masks = [current], [torch.ones_like(current_mask, dtype=torch.bool)]
        metadata = [current.new_zeros(b, 4)]
        for feature, mask, old_pose, old_time in history:
            aligned, support = warp_bev(feature, mask, old_pose, pose, resolution, bev_shape)
            # 只使用有效的历史观测。始终保留当前特征，避免注意力的所有输入都被屏蔽。
            features.append(aligned)
            masks.append(support)
            dt = (timestamp - old_time).to(current.dtype).reshape(b, 1)
            delta = (pose - old_pose).to(current.dtype)
            heading = old_pose[:, 2].to(current.dtype)
            dx = heading.cos() * delta[:, 0] + heading.sin() * delta[:, 1]
            dy = -heading.sin() * delta[:, 0] + heading.cos() * delta[:, 1]
            dyaw = torch.atan2(delta[:, 2].sin(), delta[:, 2].cos())
            metadata.append(torch.cat((dt, torch.stack((dx / 10, dy / 10, dyaw), dim=-1)), dim=1))
        tokens = torch.stack(features, dim=3).permute(0, 2, 4, 3, 1)  # 批次、高、宽、时间、通道
        tokens = tokens.reshape(b * h * w, len(features), c)
        position = self.time_embed(torch.stack(metadata, dim=1))
        position = position[:, None, None].expand(b, h, w, -1, -1).reshape_as(tokens)
        source = self.norm(tokens) + position
        padding = ~torch.stack(masks, dim=-1).squeeze(1).reshape(b * h * w, -1)
        attended = self.attention(source[:, :1], source, source, key_padding_mask=padding,
                                  need_weights=False)[0][:, 0]
        residual = attended + self.ffn(attended)
        residual = residual.view(b, h, w, c).permute(0, 3, 1, 2)
        available = torch.stack(masks[1:]).any(dim=0)
        return current + self.gate.tanh() * residual * available

    def stream(self, current, mask, pose, timestamp, resolution, bev_shape):
        if current.shape[0] != 1:
            raise ValueError("逐帧推理时批大小必须为 1")
        if self.memory and (timestamp <= self.memory[-1][3]).any():
            self.reset()
        history = [self.memory[-offset] for offset in self.offsets if len(self.memory) >= offset]
        fused = self(current, mask, history, pose, timestamp, resolution, bev_shape)
        self.memory.append((current.detach(), mask.detach(), pose.detach().clone(), timestamp.detach().clone()))
        return fused
