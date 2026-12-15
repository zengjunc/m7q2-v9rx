"""地图原坐标系下无后对齐评估，标签只进入本模块与训练模块。"""
from pathlib import Path
import numpy as np
from geofusion.geometry.se2 import compose,inverse,wrap_angle


def load_labels(root,sequence_id):
    """输入只读数据根和轨迹 ID，输出独立时间戳与真实位姿标签。"""
    rows=np.atleast_2d(np.genfromtxt(Path(root)/sequence_id/'odom.csv',delimiter=',',skip_header=1))
    return rows[:,0],rows[:,1:4]


def compute_metrics(predicted,truth,loss_threshold=20.,loss_frames=10,rpe_interval=10):
    """输入同时间预测/标签 Nx3 及统一阈值，输出无对齐 ATE、RPE、失锁与误差统计。"""
    predicted,truth=np.asarray(predicted),np.asarray(truth)
    if predicted.shape!=truth.shape or predicted.ndim!=2 or predicted.shape[1]!=3 or len(predicted)==0:
        raise ValueError('Expected equal nonempty Nx3 trajectories')
    valid=np.isfinite(predicted).all(1)&np.isfinite(truth).all(1)
    error=np.full(len(predicted),np.nan)
    error[valid]=np.linalg.norm(predicted[valid,:2]-truth[valid,:2],axis=1)
    yaw=np.abs(wrap_angle(predicted[valid,2]-truth[valid,2]))
    e=error[valid]
    lost=(error>loss_threshold)|~valid
    lockmask=np.zeros(len(lost),dtype=bool)
    events=0
    start=0
    while start<len(lost):
        if not lost[start]:start+=1;continue
        end=start
        while end<len(lost) and lost[end]:end+=1
        if end-start>=loss_frames:
            events+=1;lockmask[start:end]=True
        start=end
    metrics={'frames':len(predicted),'valid_frames':int(valid.sum()),'coverage':float(valid.mean()),'ate_rmse_m':float(np.sqrt(np.mean(e**2))) if len(e) else None,'translation_mean_m':float(e.mean()) if len(e) else None,'translation_median_m':float(np.median(e)) if len(e) else None,'translation_p90_m':float(np.percentile(e,90)) if len(e) else None,'translation_p95_m':float(np.percentile(e,95)) if len(e) else None,'yaw_mae_deg':float(np.rad2deg(yaw).mean()) if len(yaw) else None,'endpoint_error_m':float(error[-1]) if np.isfinite(error[-1]) else None,'lost_events':events,'lost_frame_fraction':float(lockmask.mean()),'rpe_interval_frames':rpe_interval,'post_alignment':False}
    k=rpe_interval
    if len(predicted)>k:
        pd=compose(inverse(predicted[:-k]),predicted[k:])
        td=compose(inverse(truth[:-k]),truth[k:])
        residual=compose(inverse(td),pd)
        ok=valid[:-k]&valid[k:]
        metrics['rpe_translation_rmse_m']=float(np.sqrt(np.mean(np.sum(residual[ok,:2]**2,axis=1)))) if ok.any() else None
        metrics['rpe_yaw_mae_deg']=float(np.rad2deg(np.abs(wrap_angle(residual[ok,2]))).mean()) if ok.any() else None
    return metrics,error
