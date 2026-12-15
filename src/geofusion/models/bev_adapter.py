"""复用固定版本官方 BEVPatchNet；一次共享航拍编码。"""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import timm
import yaml
from geofusion.geometry.coordinates import world_to_pixel,resize_intrinsics

PROJECT = Path(__file__).resolve().parents[3]


class BEVObservationAdapter:
    """输入完整官方权重和设备，输出原模型逐粒子评分、BEV 与不确定性。"""
    def __init__(self,checkpoint,device='cuda',external_root=None,backbone_only=False):
        """输入权重、设备及可选仅骨干开关；输出完整模型或保留随机任务头的训练模型。"""
        root = Path(external_root) if external_root else PROJECT/'external/bev-patch-pf'
        sys.path.insert(0,str(root/'src'))
        from model.bev_patch_net import BEVPatchNet
        cfg = yaml.safe_load((root/'config/model/bev_patch_net.yaml').read_text())
        cfg.pop('_target_',None)
        blob = torch.load(checkpoint,map_location='cpu',weights_only=False)
        state = blob.get('model',blob.get('state_dict',blob))
        state = {k.removeprefix('module.'):v for k,v in state.items()}
        if not any(k.startswith('gnd_backbone.') for k in state):
            raise ValueError('Full backbone checkpoint required for offline construction')
        # 完整 checkpoint 已含两个 backbone，避免模型构造触发额外联网下载。
        original = timm.create_model
        def create_without_download(*args,**kwargs):
            """输入 timm 构造参数，输出无预训练下载的模型；随后严格加载完整权重。"""
            kwargs['pretrained']=False
            return original(*args,**kwargs)
        timm.create_model=create_without_download
        try:
            self.model = BEVPatchNet(**cfg)
        finally:
            timm.create_model=original
        if backbone_only:
            prefixes=('gnd_backbone.','aer_backbone.')
            backbone={k:v for k,v in state.items() if k.startswith(prefixes)}
            result=self.model.load_state_dict(backbone,strict=False)
            if result.unexpected_keys or any(k.startswith(prefixes) for k in result.missing_keys):
                raise ValueError('Backbone checkpoint is incomplete or incompatible')
        else:
            self.model.load_state_dict(state,strict=True)
        self.device=torch.device(device)
        self.model.to(device).eval()
        self.var_ema=1.

    @torch.inference_mode()
    def __call__(self,frame,roi,particles):
        """输入无标签帧、预测 ROI、N×3 粒子，输出官方分数和诊断；共享一次航拍前向。"""
        def tensor(image,mean,std):
            """输入 RGB 数组与归一化参数，输出 1×3×H×W Tensor。"""
            value=torch.from_numpy(image.copy()).to(self.device,dtype=torch.float32).permute(2,0,1)/255
            return ((value-torch.tensor(mean,device=self.device)[:,None,None])/torch.tensor(std,device=self.device)[:,None,None])[None]
        ground = cv2.resize(frame.rgb,(512,512),interpolation=cv2.INTER_AREA)
        depth = cv2.resize(frame.depth,(512,512),interpolation=cv2.INTER_NEAREST)
        g = tensor(ground,[.485,.456,.406],[.229,.224,.225])
        a = tensor(roi.image,[.430,.411,.296],[.213,.156,.143])
        # 官方模型在 resize 时按比例缩放 K；为原始基线保留这一约定。
        k = resize_intrinsics(frame.camera_intrinsics,frame.rgb.shape[:2],(512,512),half_pixel=False)
        resolution = float(np.hypot(roi.affine.a,roi.affine.d))
        # 官方采样器要求 north-up、正方像元；通用仿射交给 Loc² 几何模块。
        if abs(roi.affine.b)>1e-8 or abs(roi.affine.d)>1e-8 or roi.affine.a<=0 or roi.affine.e>=0:
            raise ValueError('Official BEV patch sampler requires north-up GeoTIFF')
        uv = world_to_pixel(particles[:,:2],roi.affine,pixel_center=False)
        uvr = torch.tensor(np.c_[uv,particles[:,2]],device=self.device,dtype=torch.float32)[None]
        info = {'K':torch.tensor(k,device=self.device,dtype=torch.float32)[None], 'cam2enu':torch.tensor(frame.camera_extrinsics,device=self.device,dtype=torch.float32)[None], 'resolution':torch.tensor([resolution],device=self.device,dtype=torch.float32)}
        out = self.model(g,torch.tensor(depth,device=self.device)[None],a,info,uvr)
        variance=float(out['uncertainty'].exp().item())
        self.var_ema+=.2*(variance-self.var_ema)
        alpha=1/(1+(self.var_ema/.3)**2)
        return {'log_scores':alpha*out['score'][0].double().cpu().numpy(),'scores':out['score'][0].cpu().numpy(),'variance':variance,'quality':alpha,'features':out}
