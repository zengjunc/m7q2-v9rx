"""将时间增强模块接入已加载权重的 BF 模型。"""
import hashlib
import re
from pathlib import Path
import torch
from torch.nn import functional as F
from manifpy import SE2
from geofusion.models.temporal_bev import TemporalBEV, __file__ as module_file

ADAPTER_SHA = 'ab9a73d1cdd231f56e65d4f4f017dd579150c4b801f7bf68e41e262286125c98'

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

class CausalLoader:
    """逐帧累积粒子滤波使用的视觉里程计增量，提供相对位姿和时间戳。"""
    def __init__(self, loader, temporal):
        self.loader, self.temporal = loader, temporal

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.temporal.reset()
        pose = SE2(0., 0., 0.)
        for frame in self.loader:
            pose = pose * SE2(*frame['action'][0].numpy())
            frame['info']['temporal_pose'] = torch.tensor(
                [[*pose.translation(), pose.angle()]], dtype=torch.float64)
            frame['info']['temporal_time'] = frame['timestamp'].double()
            yield frame


def attach_temporal(model, checkpoint, base_checkpoint, expected_sha256=ADAPTER_SHA,
                    fusion_mode='all'):
    """校验权重，通过前向钩子在 UPerNet 解码前融合历史 BEV 特征。"""
    if fusion_mode not in ('all', 'descriptor_only'):
        raise ValueError('无法识别时间融合模式')
    if not re.fullmatch(r'[a-f0-9]{64}',expected_sha256) or sha(checkpoint) != expected_sha256:
        raise ValueError('时间模块权重的 SHA256 与指定值不一致')
    blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if blob['base_sha256'] != sha(base_checkpoint):
        raise ValueError('时间模块与基础模型权重不匹配')
    # 隔离初始化时使用的随机数，保留粒子滤波的随机状态。
    with torch.random.fork_rng(devices=[]):
        temporal = TemporalBEV(model.gnd_hidden_dim, offsets=blob['offsets'])
    temporal.load_state_dict(blob['temporal'], strict=True)
    temporal.to(next(model.parameters()).device).eval()
    model.add_module('temporal', temporal)
    context = {}

    def input_hook(_module, args, kwargs):
        info = args[3] if len(args) > 3 else kwargs['info']
        if 'temporal_pose' not in info or 'temporal_time' not in info:
            raise ValueError('时间增强需要当前帧的累计 VO 位姿和时间戳')
        context.clear()
        context['info'] = info

    def mapper_hook(_module, _args, result):
        context['mask'] = result[1]

    def fusion_hook(_module, args):
        features = args[0]
        if fusion_mode == 'descriptor_only':
            # 直接调用解码器的 forward，避免递归触发钩子并重复更新历史缓存。
            # 仅融合描述子时，先用当前帧特征解码出置信度。
            single_raw = model.bev_encoder.head(_module.forward(features))
            context['single_confidence'] = single_raw[:, -2:].detach().clone()
        current = features[-1]
        info = context['info']
        mask = F.adaptive_max_pool2d(context['mask'], current.shape[-2:])
        fused = temporal.stream(current, mask, info['temporal_pose'],
                                info['temporal_time'], info['resolution'], model.bev_mapper.bev_shape)
        return ([*features[:2], fused],)

    def descriptor_only_hook(_module, _args, fused_raw):
        confidence = context.pop('single_confidence')
        if fused_raw.shape[1] != model.out_dim + 2 or confidence.shape != fused_raw[:, -2:].shape:
            raise ValueError('描述子与置信度输出的形状不匹配')
        return torch.cat((fused_raw[:, :-2], confidence), dim=1)

    model.register_forward_pre_hook(input_hook, with_kwargs=True)
    model.bev_mapper.register_forward_hook(mapper_hook)
    model.bev_encoder.upernet.register_forward_pre_hook(fusion_hook)
    if fusion_mode == 'descriptor_only':
        model.bev_encoder.register_forward_hook(descriptor_only_hook)
    model.eval()
    metadata = dict(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha(checkpoint),
        base_checkpoint_sha256=blob['base_sha256'], training_step=blob['step'],
        training_validation=blob['validation'], offsets_frames=blob['offsets'],
        parameters=sum(p.numel() for p in temporal.parameters()),
        source_code_sha256=sha(Path(module_file)),
        integration='在空间编码器与 BEV 解码器之间通过前向钩子接入',
        inference_motion='累积粒子滤波使用的 VO 增量',
        memory='缓存已脱离计算图的融合前特征，每条序列开始时清空',
        rng='通过 torch.random.fork_rng 隔离时间模块初始化使用的随机数',
        fusion_mode=fusion_mode,
        descriptor_source='由原 BEV 解码器处理时间融合后的空间特征',
        confidence_source=('由原 BEV 解码器处理当前帧的融合前特征'
            if fusion_mode == 'descriptor_only' else '对时间融合后的特征进行 BEV 解码得到的输出'),
        additional_training=False,
        retrained=bool(blob.get('newmap_retrained',False)))
    if blob.get('newmap_retrained'):
        metadata.update(training_profile=blob['training_profile'],
            training_manifest=blob['training_manifest'],training_map_sha256=blob['training_map_sha256'],
            training_plan_sha256=blob['training_plan_sha256'])
    return temporal, metadata
