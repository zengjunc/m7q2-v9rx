"""官方 Loc² 匹配头与 DINOv2；适配 TartanDrive 的相机与地图几何。"""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from geofusion.geometry.coordinates import pixel_to_world,resize_intrinsics
from geofusion.geometry.depth_lifting import lift_pixels
from geofusion.geometry.procrustes import ransac_procrustes,weighted_procrustes
from geofusion.geometry.se2 import transform_points
from geofusion.models.matching import select_correspondences

PROJECT=Path(__file__).resolve().parents[3]


def prepare_loc2_image(image,hw,device,normalization='official_to_tensor'):
    """输入 RGB、高宽、设备及显式预处理模式，输出 B×3×H×W；官方模式不做均值方差归一化。"""
    if normalization=='official_to_tensor':
        resized=np.array(Image.fromarray(image).resize(hw[::-1],resample=Image.Resampling.BILINEAR),copy=True)
    elif normalization=='imagenet_legacy':
        resized=cv2.resize(image,hw[::-1],interpolation=cv2.INTER_AREA)
    else:
        raise ValueError(f'Unknown Loc2 input normalization: {normalization}')
    value=torch.tensor(resized,device=device,dtype=torch.float32).permute(2,0,1)/255
    if normalization=='imagenet_legacy':
        value=(value-torch.tensor([.485,.456,.406],device=device)[:,None,None])/torch.tensor([.229,.224,.225],device=device)[:,None,None]
    return value[None]


def prepare_loc2_geometry(frame,roi,ground_hw,sat_bev_res,max_depth_m=65.5):
    """输入传感器帧、ROI和特征网格尺寸，输出与官方特征中心一致的掩码、点坐标及像素网格。"""
    gh,gw=ground_hw;fh,fw=gh//14,gw//14
    u,v=np.meshgrid((np.arange(fw)+.5)*14-.5,(np.arange(fh)+.5)*14-.5)
    uv=np.stack([u,v],-1).reshape(-1,2)
    depth=cv2.resize(frame.depth,(gw,gh),interpolation=cv2.INTER_NEAREST)
    z=depth[np.rint(uv[:,1]).astype(int),np.rint(uv[:,0]).astype(int)]
    k=resize_intrinsics(frame.camera_intrinsics,frame.rgb.shape[:2],(gh,gw))
    xyz,valid=lift_pixels(uv,z,k,frame.camera_extrinsics,depth_type=frame.depth_type)
    valid &= (z<max_depth_m)&(np.linalg.norm(xyz[:,:2],axis=1)<80)
    n=sat_bev_res
    su,sv=np.meshgrid((np.arange(n)+.5)*roi.image.shape[1]/n-.5,(np.arange(n)+.5)*roi.image.shape[0]/n-.5)
    sat_uv=np.stack([su,sv],-1).reshape(-1,2)
    return valid,xyz[:,:2],pixel_to_world(sat_uv,roi.affine),uv,sat_uv


class Loc2GeometryAdapter:
    """输入官方匹配器/DINO权重，输出同一地图 CRS 中的对应与可拒绝几何结果。"""
    def __init__(self,checkpoint,dino_checkpoint,device='cuda',seed=42,use_ransac=True,degeneracy_check=True,allow_untrained=False,input_normalization=None,ground_image_hw=None,aerial_image_hw=None,match_selection="probabilistic",roi_size_px=None,ransac_sampling="uniform",max_depth_m=None):
        """输入两个实际存在的权重路径、设备、种子和消融开关，严格加载官方网络。"""
        for path in ([dino_checkpoint] if allow_untrained and checkpoint is None else [checkpoint,dino_checkpoint]):
            if not path or not Path(path).is_file():
                raise FileNotFoundError(f'Official Loc2/DINO weight missing: {path}')
        sys.path.insert(0,str(PROJECT/'.deps'))
        sys.path.insert(0,str(PROJECT/'external/Loc2'))
        from models.kitti_matcher import KittiCrossViewMatcher
        from models.modules import DinoExtractor
        self.device,self.seed,self.use_ransac,self.degeneracy_check=torch.device(device),seed,use_ransac,degeneracy_check
        self.matcher=KittiCrossViewMatcher(device=self.device).to(self.device)
        self.input_normalization=input_normalization or 'official_to_tensor'
        geometry={}
        if checkpoint is not None:
            header=torch.load(checkpoint,map_location='cpu',weights_only=False)
            geometry=header.get('input_geometry',{})
        self.max_depth_m=float(max_depth_m if max_depth_m is not None else geometry.get('max_depth_m',65.5))
        if not 0 < self.max_depth_m <= 65.5:raise ValueError('Expected positive metric depth limit <=65.5m')
        self.roi_size_px=int(roi_size_px or geometry.get('roi_size_px',256))
        self.ground_hw=tuple(ground_image_hw or geometry.get('ground_hw',[280,518]))
        self.aerial_hw=tuple(aerial_image_hw or geometry.get('aerial_hw',[518,518]))
        if any(int(value)!=value or value<14 or value%14 for value in self.ground_hw+self.aerial_hw):
            raise ValueError('Loc2 image dimensions must be positive multiples of 14')
        if checkpoint is not None:
            blob=torch.load(checkpoint,map_location='cpu',weights_only=False)
            if input_normalization is None:
                self.input_normalization=blob.get('input_normalization','imagenet_legacy' if blob.get('architecture')=='official KittiCrossViewMatcher; TartanDrive robot coordinates' else 'official_to_tensor')
            state=blob.get('state_dict',blob.get('model',blob))
            self.matcher.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
        elif not allow_untrained:
            raise ValueError('Untrained matcher is only allowed by explicit training mode')
        weights=torch.load(dino_checkpoint,map_location='cpu',weights_only=True)
        self.extractor=DinoExtractor(dinov2_weights=weights).to(self.device).eval()
        self.matcher.eval()
        self.match_selection=match_selection
        self.ransac_sampling=ransac_sampling

    def features(self,frame,roi):
        """输入 RGB-D 帧和 ROI，输出官方特征、匹配掩码、机器人点及卫星坐标栅格。"""
        # 14 的整数倍，保留地面长宽比；与 KITTI 训练域的尺寸差异明确记录。
        gh,gw=self.ground_hw
        ground=prepare_loc2_image(frame.rgb,(gh,gw),self.device,self.input_normalization)
        aerial=prepare_loc2_image(roi.image,self.aerial_hw,self.device,self.input_normalization)
        with torch.no_grad():
            gf,sf=self.extractor(ground),self.extractor(aerial)
        valid,p,q,uv,sat_uv=prepare_loc2_geometry(frame,roi,self.ground_hw,self.matcher.sat_bev_res,self.max_depth_m)
        return gf,sf,torch.tensor(valid,device=self.device)[None],p,q,uv,sat_uv

    @torch.inference_mode()
    def __call__(self,frame,roi,max_matches=1024):
        """输入无标签帧与预测 ROI，输出对应、RANSAC、共同尺度和几何质量；无效时禁用更新。"""
        gf,sf,mask,p_all,q_all,uv,sat_uv=self.features(frame,roi)
        matching,raw_logits=self.matcher(gf,sf,mask)
        probs=matching[0].flatten()
        finite=torch.isfinite(probs)&(probs>0)
        result={'roi_id':roi.roi_id,'ground_image_hw':self.ground_hw,'match_selection':self.match_selection,'aerial_image_hw':self.aerial_hw,'geometry_valid':False,'geometry_quality':0.,'ground_points_2d':np.empty((0,2)), 'aerial_points_utm':np.empty((0,2)), 'match_confidence':np.empty(0),'valid_depth_mask':np.empty(0,dtype=bool),'ransac_inliers':np.empty(0,dtype=bool),'estimated_pose':None,'estimated_scale':1.,'residuals':np.empty(0)}
        if finite.sum()<6:
            return result
        si_tensor,gi_tensor,confidence=select_correspondences(matching[0],raw_logits[0],mask[0],max_matches,self.match_selection,self.seed,self.matcher.dustbin_score if self.match_selection=='mutual' else None)
        gi,si=gi_tensor.cpu().numpy(),si_tensor.cpu().numpy()
        p,q,w=p_all[gi],q_all[si],confidence.double().cpu().numpy()
        valid=mask[0].cpu().numpy()[gi]
        result.update(ground_points_2d=p,aerial_points_utm=q,match_confidence=w,valid_depth_mask=valid,ground_uv=uv[gi],aerial_uv=sat_uv[si])
        if self.use_ransac:
            solved=ransac_procrustes(p,q,w,estimate_scale=frame.depth_type=='relative_z',seed=self.seed,sampling=self.ransac_sampling)
        else:
            try:
                pose,scale=weighted_procrustes(p,q,w,estimate_scale=frame.depth_type=='relative_z')
                residual=np.linalg.norm(transform_points(p,pose,scale)-q,axis=1)
                solved=pose,scale,valid,residual
            except ValueError:
                solved=None
        if solved is None:
            return result
        pose,scale,inliers,residual=solved
        ratio=float(inliers.mean())
        median=float(np.median(residual[inliers]))
        covariance=np.cov(p[inliers].T)
        eig=np.linalg.eigvalsh(covariance)
        spread=float(eig[0]/max(eig[-1],1e-12))
        good=bool(inliers.sum()>=6 and ratio>=.1 and median<=3. and (not self.degeneracy_check or (eig[0]>=.25 and spread>=.01)))
        quality=float(np.clip(ratio*np.exp(-median/3)*min(1.,spread/.05),0,1)) if good else 0.
        result.update(estimated_pose=pose,estimated_scale=scale,ransac_inliers=inliers,residuals=residual,geometry_valid=good,geometry_quality=quality,inlier_ratio=ratio,median_residual=median,spread_ratio=spread)
        return result
