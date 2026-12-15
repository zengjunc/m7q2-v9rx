"""输入官方基础权重，构建按论文分支与明确兼容修正的BEVLoc重训模型；不复用未知划分任务权重。"""
import ast
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[2]


def build_model(settings, resnet_path, dino_path):
    """输入设置、ImageNet ResNet101与DINOv2基础权重路径，输出可训练官方模型及明确修正列表。"""
    import torchvision.models as vision
    original_resnet = vision.resnet101
    from runtime import prepare_runtime
    cls = prepare_runtime([.3, .3, .05])
    from run_bevloc_author_baseline import sha
    if sha(resnet_path) != '5d3b4d8f582ecf877bcefcc6c2ede3d231295a113152264c88a21911f1a53b05':
        raise ValueError('Official legacy ResNet checkpoint hash mismatch')
    # 官方旧版权重为tar序列化；校验完整已知哈希后使用兼容加载。
    resnet_state = torch.load(resnet_path, map_location='cpu', weights_only=False)

    def pretrained_resnet(*args, **kwargs):
        """输入官方ResNet构造请求，输出从已校验本地ImageNet权重完整加载的网络。"""
        network = original_resnet(weights=None)
        network.load_state_dict(resnet_state, strict=True)
        return network

    # encoding.py在prepare_runtime期间已导入，须同时替换其已绑定构造器。
    import aeromatch.features.encoding as encoding
    encoding.resnet101 = pretrained_resnet
    from transformers import Dinov2Backbone, Dinov2Config
    from transformers.models.dinov2.convert_dinov2_to_hf import create_rename_keys, rename_key, read_in_q_k_v
    config = Dinov2Config(image_size=518, patch_size=14, out_indices=[12])
    state = dict(torch.load(dino_path, map_location='cpu', weights_only=True))
    for old, new in create_rename_keys(config):
        rename_key(state, old, new)
    read_in_q_k_v(state, config)
    dino = Dinov2Backbone(config)
    dino.load_state_dict(state, strict=True)
    dino.requires_grad_(False).eval()
    del state

    class PaperAerial(nn.Module):
        """输入细/粗分支类型，使用DINO最终特征或ResNet101，并保持共同的256维归一化嵌入。"""

        def __init__(self, feat_size, embedding_size, grid_size, backbone, device='cuda'):
            """输入官方构造参数，按真实特征空间维度创建全连接头；不硬编码224倍上采样。"""
            super().__init__()
            self.coarse = backbone == encoding.Backbone.eDINO_B
            if self.coarse:
                self.encoder = dino.to(device)
                feature_dim = 768 * (grid_size[0]//14) * (grid_size[1]//14)
            else:
                if backbone != encoding.Backbone.eRESNET101:
                    raise ValueError('Audited paper model only supports ResNet101 fine branch')
                self.encoder = encoding.EncoderRes101(feat_size).to(device)
                # ResNet保留到layer3并上采样回layer2，输出步长8。
                feature_dim = feat_size * (grid_size[0]//8) * (grid_size[1]//8)
            self.fc_a = nn.Linear(feature_dim, embedding_size).to(device)

        def train(self, mode=True):
            """输入训练标志，切换可训练层；冻结DINO始终保持eval，返回自身。"""
            super().train(mode)
            if self.coarse:
                self.encoder.eval()
            return self

        def forward(self, images):
            """输入BGR uint8或[0,1]图块，统一归一化，输出单位长度匹配嵌入。"""
            image = images.to(self.fc_a.weight.device)
            integer = not image.is_floating_point()
            image = image.float()
            if integer:
                image = image / 255.
            mean = image.new_tensor([.485, .456, .406])[None, :, None, None]
            std = image.new_tensor([.229, .224, .225])[None, :, None, None]
            image = (image - mean) / std
            if self.coarse:
                with torch.no_grad():
                    feature = self.encoder(image).feature_maps[-1]
            else:
                feature = self.encoder(image)
            return F.normalize(self.fc_a(feature.flatten(1)), p=2, dim=1)

    import aeromatch.utils.aerial_processing as aerial
    aerial.AeroBEVNet = PaperAerial
    # 恢复原候选网格，GT只在训练监督和验证评分中读取。
    from run_bevloc_native_diagnostic import restore_method
    restore_method(aerial.AeroBEVNetWrapper, PROJECT/'external/BEVLoc/aeromatch/utils/aerial_processing.py', 'divide_fine_map_grid')

    def differentiable_features(self, images, target_size=None):
        """输入图像和目标尺寸，输出可反向传播特征；移除官方上采样后的整体detach。"""
        b, n, c, h, w = images.shape
        result = self.encoder(images.reshape(b*n, c, h, w).float())
        if target_size is not None:
            result = F.interpolate(result, size=target_size, mode='bilinear', align_corners=True)
        return result

    encoding.FeatureExtractor.get_feature_maps = differentiable_features
    import aeromatch.models.ground_networks as ground
    path = PROJECT/'external/BEVLoc/aeromatch/models/ground_networks.py'
    tree = ast.parse(path.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'BEVLiftNet')
    function = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    source = ast.unparse(function)
    before = 'grid_locs_filt = grid_locs[msk]'
    if source.count(before) != 1:
        raise RuntimeError('Unrecognized lift source; no unreviewed patch')
    source = source.replace(before, 'msk = msk & (depths.reshape(B * N, H * W) > 0)\n    '+before)
    before_sum = 'out, geom_feats = QuickCumsum.apply(out, geom_feats, ranks)'
    if source.count(before_sum) != 1:
        raise RuntimeError('Unrecognized voxel aggregation')
    source = source.replace(before_sum, 'out, geom_feats = QuickCumsum.apply(out.float(), geom_feats, ranks)')
    namespace = vars(ground).copy()
    exec(compile(source, str(path), 'exec'), namespace)
    ground.BEVLiftNet.forward = namespace['forward']
    model = cls(settings).cuda()
    from native_crop import native_chip
    import numpy as np
    import types
    original_crop = model.aero_bev.extract_chip_img_loc
    h, w = model.aero_bev.img.shape[:2]
    checks = 0
    for angle in [0., .3945383267948965, -2.1234, np.pi/2]:
        for size in [[32, 32], [384, 384]]:
            expected = original_crop(w/2+.27, h/2+.16, angle, '3DoF_Multi', size)
            actual = native_chip(model.aero_bev.img, w/2+.27, h/2+.16, angle, size)
            if not np.array_equal(expected, actual):
                raise RuntimeError('Fast crop is not pixel-identical on the actual map; refuse training')
            checks += 1
    model.crop_equivalence_checks = checks

    def fast_crop(self, x, y, yaw, mode, override_size):
        """输入官方裁图参数，仅采样目标区域；已通过真实地图逐像素等价验收。"""
        return native_chip(self.img, x, y, yaw, self.crop_size if override_size is None else override_size, mode)

    model.aero_bev.extract_chip_img_loc = types.MethodType(fast_crop, model.aero_bev)

    class StableCosine(nn.Module):
        """保持官方余弦距离和边际，使用FP32及正距离下界防止BF16舍入导致sqrt负数或无限梯度。"""

        def __init__(self, margin, sigma=None):
            """输入官方边际及可选高斯尺度，保存等价损失参数。"""
            super().__init__()
            self.margin, self.sigma = margin, sigma

        def forward(self, ground, aerial, pos, neg, physical_dists=None):
            """输入嵌入、正负索引及距离标签，输出FP32官方形式的稳定对比损失。"""
            with torch.autocast('cuda', enabled=False):
                sim = (ground.float() @ aerial.float().T).flatten()
                distance = (2*(1-sim)).clamp_min(1e-7).sqrt()
                positive = torch.as_tensor(pos, device=distance.device).long().flatten()
                negative = torch.as_tensor(neg, device=distance.device).long().flatten()
                pos_loss = distance[positive]
                if self.sigma is not None:
                    physical = torch.as_tensor(physical_dists, device=distance.device, dtype=torch.float32).flatten()
                    pos_loss = pos_loss * torch.exp(-.5*(physical[positive]/self.sigma)**2)
                neg_loss = (self.margin-distance[negative]).clamp_min(0)
                return (pos_loss.mean() if pos_loss.numel() else distance.sum()*0) + (neg_loss.mean() if neg_loss.numel() else distance.sum()*0)

    model.loss_fn_coarse = StableCosine(1.5, 64)
    model.loss_fn_fine_rot = StableCosine(.8)
    # calc_loss按类类型识别Gaussian；用包装器保留该分派，再替换其forward。
    stable_fine = StableCosine(1, 4)
    model.loss_fn_fine_t.forward = stable_fine.forward
    # 原within-window ContrastiveCosineLoss同样需要数值稳定处理。
    import aeromatch.models.bev_loc as official
    class StableWithin(StableCosine):
        """输入原类构造参数，提供保持同一边际的稳定窗内损失。"""

        def __init__(self, m=.5):
            """输入官方边际，输出稳定余弦损失对象。"""
            super().__init__(m)

    official.ContrastiveCosineLoss = StableWithin
    original_mining = official.mine_labels_corr

    def precise_mining(ground_embedding, aerial_embedding, *args, **kwargs):
        """输入嵌入及官方挖掘参数，使用FP32计算相似度以兼容NumPy导出，返回原标签。"""
        with torch.autocast('cuda', enabled=False):
            return original_mining(ground_embedding.float(), aerial_embedding.float(), *args, **kwargs)

    official.mine_labels_corr = precise_mining
    changes = ['Pixel-identical native OpenCV crop, checked on actual map before use', 'DINO final transformer stage 12 instead of stem', 'DINO pretrained backbone frozen; learned projection head',
               'Fine aerial branch actually ResNet101; head sized from stride8 features',
               'Consistent uint8/float aerial normalization', 'Differentiable ground features instead of detach',
               'Zero-depth pixels excluded from voxel accumulation', 'Height max pooling reflected in BEV encoder channel count',
               'Calibrated chronological VO projection is supplied by trainer',
               'One positive aerial chip per frame for within-window loss; rotations separately mined',
               'FP32 cosine distance with 1e-7 lower bound for sqrt stability; original loss margins and sigmas']
    return model, changes
