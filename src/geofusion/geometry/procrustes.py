"""加权相似变换、确定性 RANSAC 与退化检测。"""
import numpy as np
from .se2 import transform_points


def weighted_procrustes(p, q, weights=None, estimate_scale=False):
    """输入对应 M×2 点及非负权重，输出位姿、共同尺度；退化时抛出 ValueError。"""
    p, q = np.asarray(p,dtype=np.float64), np.asarray(q,dtype=np.float64)
    w = np.ones(len(p)) if weights is None else np.asarray(weights,dtype=np.float64)
    valid = np.isfinite(p).all(1)&np.isfinite(q).all(1)&np.isfinite(w)&(w>0)
    p,q,w = p[valid],q[valid],w[valid]
    if len(p)<3 or w.sum()<=0:
        raise ValueError('Insufficient valid correspondences')
    w = w/w.sum()
    pc,qc = (p*w[:,None]).sum(0),(q*w[:,None]).sum(0)
    a,b = p-pc,q-qc
    spread = np.linalg.eigvalsh((a*w[:,None]).T@a)
    if spread[0] < 1e-6 or spread[0]/max(spread[-1],1e-12)<1e-4:
        raise ValueError('Collinear or concentrated correspondences')
    target_spread=np.linalg.eigvalsh((b*w[:,None]).T@b)
    if target_spread[0]<1e-6 or target_spread[0]/max(target_spread[-1],1e-12)<1e-4:
        raise ValueError('Collapsed or collinear aerial correspondences')
    u,s,vt = np.linalg.svd((a*w[:,None]).T@b)
    if s[-1]<max(s[0],1e-12)*1e-6:
        raise ValueError('Ill-conditioned correspondence cross covariance')
    correction = np.diag([1.,np.sign(np.linalg.det(vt.T@u.T))])
    r = vt.T@correction@u.T
    scale = float(np.sum(s*np.diag(correction))/np.sum(w*np.sum(a*a,1))) if estimate_scale else 1.0
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('Invalid common scale')
    t = qc-scale*r@pc
    return np.array([*t,np.arctan2(r[1,0],r[0,0])]),scale


def ransac_procrustes(p,q,weights=None,estimate_scale=False,threshold=3.,iterations=128,seed=42,sampling="uniform"):
    """输入局部/世界对应及阈值，输出最优位姿、尺度、内点、残差；失败返回 None。"""
    p,q = np.asarray(p,dtype=np.float64),np.asarray(q,dtype=np.float64)
    w = np.ones(len(p)) if weights is None else np.asarray(weights,dtype=np.float64)
    valid = np.isfinite(p).all(1)&np.isfinite(q).all(1)&np.isfinite(w)&(w>0)
    ids = np.flatnonzero(valid)
    if len(ids)<6:
        return None
    if sampling not in ['uniform','confidence']:raise ValueError('Unknown RANSAC sampling strategy')
    probability=w[ids]/w[ids].sum() if sampling=='confidence' else None
    rng = np.random.default_rng(seed)
    best, best_score = None,-np.inf
    for _ in range(iterations):
        sub = rng.choice(ids,3,replace=False,p=probability)
        try:
            pose,scale = weighted_procrustes(p[sub],q[sub],w[sub],estimate_scale)
        except (ValueError,np.linalg.LinAlgError):
            continue
        residual = np.linalg.norm(transform_points(p,pose,scale)-q,axis=1)
        mask = valid & (residual<threshold)
        score = w[mask].sum()
        if mask.sum()>=6 and score>best_score:
            best,best_score = mask,score
    if best is None:
        return None
    try:
        pose,scale = weighted_procrustes(p[best],q[best],w[best],estimate_scale)
    except (ValueError,np.linalg.LinAlgError):
        return None
    residual = np.linalg.norm(transform_points(p,pose,scale)-q,axis=1)
    mask = valid & (residual<threshold)
    if mask.sum()<6:
        return None
    return pose,scale,mask,residual
