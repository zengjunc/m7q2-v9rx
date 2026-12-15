"""Loc²深度模块适配：沿用无效深度掩码，只对已选对应的SVD权重施加双目质量。"""
import numpy as np
import torch
from geofusion.models.loc2_paper_adapter import Loc2PaperAdapter,solve_official_correspondences
from geofusion.geometry.se2 import transform_points


def sample_quality(quality,uv,ground_hw):
    """输入模型分辨率质量图与匹配点像素，输出与原深度采样完全同址的质量向量。"""
    if torch.is_tensor(quality):quality=quality.detach().cpu().numpy()
    quality=np.asarray(quality)
    uv=np.asarray(uv)
    if quality.shape!=tuple(ground_hw) or not np.isfinite(quality).all() or np.any((quality<=0)|(quality>1)):
        raise ValueError('Quality must be finite in (0,1] and match resized ground depth')
    if uv.ndim!=2 or uv.shape[1]!=2 or not np.isfinite(uv).all():raise ValueError('Invalid pixel coordinates')
    index=np.rint(uv).astype(np.int64)
    if len(index) and (np.any(index<0) or np.any(index[:,0]>=ground_hw[1]) or np.any(index[:,1]>=ground_hw[0])):
        raise ValueError('Quality coordinates outside image')
    return quality[index[:,1],index[:,0]].astype(np.float64)


class Loc2DepthAdapter(Loc2PaperAdapter):
    """输入冻结Loc²权重及模式，输出保持对应选择不变的深度质量加权定位。"""

    def __init__(self,*args,depth_mode='none',**kwargs):
        """输入原模型参数和none/mask/stereo模式，不引入新网络参数。"""
        if depth_mode not in ('none','mask','stereo'):raise ValueError('Unknown depth mode')
        super().__init__(*args,**kwargs)
        self.depth_mode=depth_mode

    @torch.inference_mode()
    def __call__(self,frame,roi,max_matches=1024,depth_quality=None):
        """输入无GT帧、ROI和同帧质量，输出原对应及新位姿；质量只进入加权刚体求解。"""
        result=super().__call__(frame,roi,max_matches=max_matches)
        if not np.asarray(result['valid_depth_mask']).all():raise RuntimeError('Invalid depth entered selected correspondences')
        weights=result['match_confidence'].copy()
        result['unweighted_match_confidence']=weights
        result['baseline_estimated_pose']=None if result['estimated_pose'] is None else result['estimated_pose'].copy()
        q=np.ones(len(weights),dtype=np.float64)
        if self.depth_mode=='stereo':
            if depth_quality is None:raise ValueError('Stereo mode requires same-frame depth quality')
            q=sample_quality(depth_quality,result['ground_uv'],self.ground_hw)
        elif depth_quality is not None:
            raise ValueError('Quality supplied while stereo is disabled')
        result['depth_quality_selected']=q
        if np.all(q==1.):return result
        p=result['ground_points_2d'];target=result['aerial_points_utm'];weighted=weights*q
        solved=solve_official_correspondences(p,target,weighted,self.device,self.pose_solver=='similarity')
        pose,scale=solved if solved is not None else (None,1.)
        residual=np.linalg.norm(transform_points(p,pose,scale)-target,axis=1) if pose is not None else np.empty(0)
        result.update(estimated_pose=pose,estimated_scale=scale,solver_accepted=solved is not None,
            geometry_valid=solved is not None,match_confidence=weighted,residuals=residual)
        return result
