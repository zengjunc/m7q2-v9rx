"""Loc²给定遥感图块的直接定位适配；保留作者加权SVD，不混入自定义RANSAC拒绝门限。"""
from pathlib import Path
import sys

import numpy as np
import torch
import cv2
from affine import Affine

from geofusion.models.loc2_adapter import Loc2GeometryAdapter
from geofusion.models.matching import select_correspondences
from geofusion.geometry.se2 import transform_points

PROJECT = Path(__file__).resolve().parents[3]


def rotate_roi_to_heading(roi, yaw):
    """输入遥感ROI及外部朝向先验，旋转图块使车头朝右，输出带精确逆映射的新ROI；不接受GT字段。"""
    from geofusion.filtering.roi_manager import MapROI
    h,w=roi.image.shape[:2]
    matrix=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),-float(np.rad2deg(yaw)),1.)
    image=cv2.warpAffine(roi.image,matrix,(w,h),flags=cv2.INTER_LINEAR)
    inverse=np.linalg.inv(np.vstack([matrix,[0.,0.,1.]]))
    transform=Affine(*inverse[:2].reshape(-1))
    affine=roi.affine*Affine.translation(.5,.5)*transform*Affine.translation(-.5,-.5)
    return MapROI(roi.roi_id+'_heading_aligned',image,affine,roi.crs,roi.particle_ids)


@torch.inference_mode()
def solve_official_correspondences(p, q, weights, device='cpu', estimate_scale=True):
    """输入机器人/地图对应与权重，调用作者SVD，输出地图位姿和尺度；仅移除UTM大平移防精度损失。"""
    sys.path.insert(0,str(PROJECT/'external/Loc2'))
    from models.utils import weighted_procrustes_2d, weighted_procrustes_2d_with_scale
    p,q,w = np.asarray(p,dtype=np.float64),np.asarray(q,dtype=np.float64),np.asarray(weights,dtype=np.float64)
    if p.ndim!=2 or p.shape!=q.shape or p.shape[1]!=2 or w.shape!=(len(p),):
        raise ValueError('Expected equal Mx2 point sets and M weights')
    if len(p)<3 or not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        return None
    origin = q.mean(0)
    pt = torch.as_tensor(p,device=device,dtype=torch.float32)[None]
    qt = torch.as_tensor(q-origin,device=device,dtype=torch.float32)[None]
    wt = torch.as_tensor(w,device=device,dtype=torch.float32)[None]
    if estimate_scale:
        r,t,s,rank = weighted_procrustes_2d_with_scale(pt,qt,w=wt,use_weights=True,use_mask=True)
    else:
        r,t,rank = weighted_procrustes_2d(pt,qt,w=wt,use_weights=True,use_mask=True)
        s = torch.ones(1,1,1,device=device)
    if r is None or not bool(rank.all()) or not bool(torch.isfinite(r).all() & torch.isfinite(t).all() & torch.isfinite(s).all()) or not bool((s>0).all()):
        return None
    rot = r[0].double().cpu().numpy()
    location = t[0,0].double().cpu().numpy()+origin
    pose = np.array([*location,np.arctan2(rot[1,0],rot[0,0])])
    return pose,float(s.item())


class Loc2PaperAdapter(Loc2GeometryAdapter):
    """输入真实Loc²权重与传感器/遥感ROI，输出作者直接求解位姿；有效仅代表可求解，不代表可信融合。"""

    def __init__(self, checkpoint, dino_checkpoint, device='cuda', seed=42, pose_solver='similarity', **kwargs):
        """输入权重、设备和显式求解器，保留官方特征与匹配头，禁用自定义RANSAC。"""
        if pose_solver not in ['rigid','similarity']:
            raise ValueError('Unknown pose solver')
        kwargs['use_ransac'] = False
        super().__init__(checkpoint,dino_checkpoint,device,seed,**kwargs)
        self.pose_solver = pose_solver

    @torch.inference_mode()
    def __call__(self, frame, roi, max_matches=1024):
        """输入无标签传感器帧及明确来源ROI，输出全部可求解预测及对应，不用当前GT拒绝或修正结果。"""
        gf,sf,mask,p,q,uv,sat_uv = self.features(frame,roi)
        matching,raw = self.matcher(gf,sf,mask)
        if not bool(torch.isfinite(matching).all()):
            raise RuntimeError('Nonfinite Loc2 matching matrix')
        si,gi,confidence = select_correspondences(matching[0],raw[0],mask[0],max_matches=max_matches,
                                                 mode=self.match_selection,seed=self.seed)
        gi,si = gi.cpu().numpy(),si.cpu().numpy()
        psel,qsel,w = p[gi],q[si],confidence.double().cpu().numpy()
        solved = solve_official_correspondences(psel,qsel,w,self.device,self.pose_solver=='similarity')
        pose,scale = solved if solved is not None else (None,1.)
        residual = np.linalg.norm(transform_points(psel,pose,scale)-qsel,axis=1) if pose is not None else np.empty(0)
        return dict(roi_id=roi.roi_id,estimated_pose=pose,estimated_scale=scale,solver_accepted=solved is not None,
            geometry_valid=solved is not None,geometry_quality=0.,reliable_for_fusion=False,
            solver=f'official_weighted_{self.pose_solver}',ransac_used=False,
            ground_points_2d=psel,aerial_points_utm=qsel,match_confidence=w,
            ground_uv=uv[gi],aerial_uv=sat_uv[si],valid_depth_mask=mask[0].cpu().numpy()[gi],
            ransac_inliers=np.zeros(len(psel),dtype=bool),residuals=residual)
