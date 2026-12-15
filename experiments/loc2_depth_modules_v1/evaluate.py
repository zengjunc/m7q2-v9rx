"""固定参考裁图先验的Loc²全帧测评；严格确定性，失败预测保留，耗时单独记录。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from common import ROOT, save, sha
from geofusion.data.dataset import TartanDrive2Dataset
from geofusion.evaluation.metrics import load_labels
from adapter import Loc2DepthAdapter
from geofusion.plugins.stereo_quality import StereoQualityProvider
from geofusion.filtering.roi_manager import ROIManager
from geofusion.geometry.se2 import wrap_angle
from geofusion.utils.gpu_budget import configure_gpu_budget


def summarize(rows):
    """输入所有预测，输出成功率和有效预测误差，显式保留不可解预测数量。"""
    valid=[r for r in rows if r['valid']]
    xy=np.asarray([r['error_m'] for r in valid])
    yaw=np.asarray([r['yaw_error_deg'] for r in valid])
    return dict(frames=len(rows),valid_frames=len(valid),invalid_frames=len(rows)-len(valid),
        coverage=len(valid)/len(rows),correct_5m15deg=sum(r['correct_5m15deg'] for r in rows),
        recall_5m15deg=sum(r['correct_5m15deg'] for r in rows)/len(rows),
        position_rmse_m=float(np.sqrt(np.mean(xy**2))) if len(xy) else None,
        position_mean_m=float(xy.mean()) if len(xy) else None,
        position_median_m=float(np.median(xy)) if len(xy) else None,
        position_p95_m=float(np.quantile(xy,.95)) if len(xy) else None,
        yaw_median_deg=float(np.median(yaw)) if len(yaw) else None,
        yaw_rmse_deg=float(np.sqrt(np.mean(yaw**2))) if len(yaw) else None,
        translation_recall_5m=sum(r['valid'] and r['error_m']<=5 for r in rows)/len(rows),
        translation_recall_10m=sum(r['valid'] and r['error_m']<=10 for r in rows)/len(rows),
        position_rmse_denominator='valid predictions only; all invalid queries count as failed recall',
        task='reference_assisted_single_frame_not_free_running_PF')


def main():
    """读取冻结注册表、输出路径和短段选项，生成全帧轨迹与独立的耗时记录。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gate',action='store_true')
    parser.add_argument('--shard',type=int,required=True)
    parser.add_argument('--mode',choices=['none','mask','unity','stereo'],default='stereo')
    args=parser.parse_args()
    record=json.loads(args.registry.read_text())
    shard=record['shards'][str(args.shard)]
    if str(shard['gpu']) != os.environ.get('CUDA_VISIBLE_DEVICES'):raise ValueError('Wrong shard GPU')
    for scene in shard['scenes']:
        item=record['baseline_trajectories'][scene]
        if sha(item['path'])!=item['sha256']:raise ValueError('Frozen comparison changed')
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError('Run through strict deterministic wrapper')
    if any(os.environ.get(k)!=v for k,v in {'PYTHONHASHSEED':'42','CUBLAS_WORKSPACE_CONFIG':':4096:8'}.items()):
        raise RuntimeError('Incorrect deterministic environment')
    for path,digest in record['source_sha256'].items():
        if sha(ROOT/path)!=digest:
            raise RuntimeError(f'Frozen source changed: {path}')
    for key in ('checkpoint','dino','map','manifest','data_config'):
        if sha(record[key]['path'])!=record[key]['sha256']:
            raise RuntimeError(f'Frozen input changed: {key}')
    configure_gpu_budget(shard['gpu'],record['gpu_budget_gib'])
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    output=args.output.resolve()
    if not output.is_relative_to(ROOT):raise ValueError('Outputs must remain under test')
    output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path(record['data_config']['path']).read_text())
    manifest=json.loads(Path(record['manifest']['path']).read_text())
    manifest_rows={r['sequence_id']:r for r in manifest['sequences']}
    scenes=shard['scenes'][:1] if args.gate else shard['scenes']
    state=dict(status='initializing',frames_completed=0,scenes_completed=0,scene_order=scenes,
               gate=args.gate,reference_assisted=True,protocol_sha256=sha(args.registry),shard=args.shard,mode=args.mode)
    save(output/'state.json',state)
    all_rows=[]
    try:
        adapter=Loc2DepthAdapter(record['checkpoint']['path'],record['dino']['path'],'cuda',seed=42,
                                pose_solver='rigid',match_selection='probabilistic',depth_mode='stereo' if args.mode in ('stereo','unity') else args.mode)
        adapter.extractor.eval();adapter.matcher.eval()
        quality_provider=StereoQualityProvider(conflict_weight=1. if args.mode=='unity' else record['depth_modules']['conflict_weight'],
            **record['depth_modules']['quality_parameters']) if args.mode in ('stereo','unity') else None
        if quality_provider is not None and quality_provider.rule!=record['depth_modules']['quality_rule']:
            raise ValueError('Stereo quality implementation/runtime changed')
        geometry=dict(ground_hw=list(adapter.ground_hw),aerial_hw=list(adapter.aerial_hw),roi_size_px=adapter.roi_size_px,max_depth_m=adapter.max_depth_m)
        if geometry!=record['input_geometry'] or adapter.input_normalization!=record['input_normalization']:
            raise ValueError('Adapter does not match trained geometry/normalization')
        from DINO_modules.layers.attention import XFORMERS_AVAILABLE
        actual=dict(profile='strict_loc2_dino_fp16_matcher_fp32_v1',
                    backbone_dtype=str(next(adapter.extractor.parameters()).dtype),
                    matcher_dtype=str(next(adapter.matcher.parameters()).dtype),
                    xformers_available=XFORMERS_AVAILABLE,
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    tf32=False,pose_solver='official_weighted_rigid_cuda_fp32',
                    matching='probabilistic1024_per_frame_generator_seed42',
                    batch_size=1,geometry=geometry,depth_mode=args.mode,depth_weight_location='selected_correspondences_rigid_SVD_only',
                    quality_rule=quality_provider.rule if quality_provider is not None else None)
        if actual['backbone_dtype']!='torch.float16' or actual['matcher_dtype']!='torch.float32':
            raise ValueError('Unexpected actual arithmetic dtype')
        save(output/'actual_runtime.json',actual)
        manager=ROIManager(record['map']['path'])
        metrics=[]
        for scene in scenes:
            directory=output/scene;directory.mkdir()
            ds=TartanDrive2Dataset(cfg,scene,record['manifest']['path'],require_motion=False)
            timestamps,truth=load_labels(cfg['dataset']['root'],scene)
            if len(truth)!=len(ds) or len(ds)!=record['frame_counts'][scene] or not np.allclose(timestamps,ds.timestamps,atol=1e-5,rtol=0):
                raise ValueError('Frame/GT identity mismatch')
            prior_record=record['priors'][scene]
            if sha(prior_record['path'])!=prior_record['sha256']:raise ValueError('Frozen prior changed')
            prior=np.load(prior_record['path'],allow_pickle=False)
            if prior.shape!=(len(ds),2):raise ValueError('Invalid prior shape')
            for name,key in [('odom.csv','gt_sha256'),('timestamps.txt','timestamps_sha256')]:
                if sha(Path(cfg['dataset']['root'])/scene/name)!=manifest_rows[scene][key]:
                    raise ValueError('GT/timestamps changed')
            count=min(64,len(ds)) if args.gate else len(ds)
            with Path(record['baseline_trajectories'][scene]['path']).open() as baseline_stream:
                baseline_rows=list(csv.DictReader(baseline_stream))
            if len(baseline_rows)!=len(ds):raise ValueError('Baseline frame count mismatch')
            rows=[];rgb_digest=hashlib.sha256();depth_digest=hashlib.sha256();stereo_digest=hashlib.sha256()
            with (directory/'trajectory.csv').open('x') as stream, (directory/'timing.csv').open('x') as timer, (directory/'depth_audit.csv').open('x') as audit_stream:
                writer=None;audit_writer=None;timing=csv.writer(timer);timing.writerow(['frame','core_seconds'])
                for index in range(count):
                    # 原始RGB/深度摘要与帧一起处理；两遍结果必须使用完全相同的数据内容。
                    for path,digest in [(ds.rgb_paths[index],rgb_digest),(ds.depth_paths[index],depth_digest)]:
                        digest.update(path.name.encode()+bytes.fromhex(sha(path)))
                    frame=ds[index]
                    roi=manager.crop(prior[index],size=adapter.roi_size_px,out_size=adapter.aerial_hw[0],roi_id='frozen_simulated_coarse_position_prior')
                    torch.cuda.synchronize();start=time.perf_counter()
                    quality=None
                    if quality_provider is not None:
                        depth_path=ds.depth_paths[index];scene_root=depth_path.parent.parent
                        left=scene_root/'left'/depth_path.name;right=scene_root/'right'/depth_path.name
                        for source in (left,right):stereo_digest.update(source.parent.name.encode()+source.name.encode()+bytes.fromhex(sha(source)))
                        quality=quality_provider.quality(depth_path,adapter.ground_hw,left_path=left,right_path=right)
                    result=adapter(frame,roi,max_matches=1024,depth_quality=quality)
                    torch.cuda.synchronize();elapsed=time.perf_counter()-start
                    pose=result['estimated_pose'];valid=pose is not None
                    if valid and not np.isfinite(pose).all():raise ValueError('Nonfinite pose')
                    error=float(np.linalg.norm(pose[:2]-truth[index,:2])) if valid else None
                    yaw=float(abs(np.rad2deg(wrap_angle(pose[2]-truth[index,2])))) if valid else None
                    correspondence=hashlib.sha256()
                    for key in ['ground_points_2d','aerial_points_utm','match_confidence']:
                        correspondence.update(np.ascontiguousarray(result[key]).tobytes())
                    row=dict(frame=index,frame_id=frame.frame_id,timestamp=frame.timestamp,
                        prior_x=float(prior[index,0]),prior_y=float(prior[index,1]),
                        x=float(pose[0]) if valid else None,y=float(pose[1]) if valid else None,
                        yaw_rad=float(pose[2]) if valid else None,valid=valid,
                        error_m=error,yaw_error_deg=yaw,correct_5m15deg=bool(valid and error<=5 and yaw<=15),
                        prior_error_m=float(np.linalg.norm(prior[index]-truth[index,:2])),
                        estimated_scale=result['estimated_scale'],matches=len(result['match_confidence']),
                        correspondence_sha256=correspondence.hexdigest())
                    if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);timing.writerow([index,elapsed]);rows.append(row)
                    original=hashlib.sha256()
                    for key in ['ground_points_2d','aerial_points_utm','unweighted_match_confidence']:
                        original.update(np.ascontiguousarray(result[key]).tobytes())
                    bp=result['baseline_estimated_pose'];q=result['depth_quality_selected']
                    audit=dict(frame=index,unweighted_correspondence_sha256=original.hexdigest(),
                        baseline_x=float(bp[0]) if bp is not None else None,baseline_y=float(bp[1]) if bp is not None else None,
                        baseline_yaw_rad=float(bp[2]) if bp is not None else None,
                        valid_depth_matches=int(np.count_nonzero(result['valid_depth_mask'])),matches=len(q),
                        conflict_matches=int(np.count_nonzero(q<1)),quality_mean=float(q.mean()) if len(q) else None,
                        quality_sha256=hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest())
                    expected=baseline_rows[index]
                    if audit['unweighted_correspondence_sha256']!=expected['correspondence_sha256']:
                        raise ValueError(f'Original matches differ from frozen baseline: {scene}/{index}')
                    for field,old in [('baseline_x','x'),('baseline_y','y'),('baseline_yaw_rad','yaw_rad')]:
                        if ('' if audit[field] is None else str(audit[field]))!=expected[old]:
                            raise ValueError(f'Original pose differs from frozen baseline: {scene}/{index}/{old}')
                    if audit_writer is None:audit_writer=csv.DictWriter(audit_stream,fieldnames=list(audit));audit_writer.writeheader()
                    audit_writer.writerow(audit)
                    if (index+1)%32==0 or index+1==count:
                        stream.flush();timer.flush();audit_stream.flush()
                        state.update(status='running',sequence=scene,frame=index+1,scene_frames=count,frames_completed=len(all_rows)+len(rows))
                        save(output/'state.json',state)
            if not args.gate and depth_digest.hexdigest()!=manifest_rows[scene]['ordered_depth_sha256']:
                raise ValueError(f'Depth manifest mismatch: {scene}')
            result=summarize(rows)
            result.update(sequence=scene,rgb_sha256=rgb_digest.hexdigest(),depth_sha256=depth_digest.hexdigest(),prior_sha256=prior_record['sha256'])
            if quality_provider is not None:result.update(stereo_input_sha256=stereo_digest.hexdigest(),depth_module_mode=args.mode)
            save(directory/'metrics.json',result);metrics.append(result);all_rows.extend(rows)
            state.update(scenes_completed=len(metrics));save(output/'state.json',state)
        summary=summarize(all_rows)
        summary.update(scenes=len(metrics),scene_mean_position_rmse_m=float(np.mean([m['position_rmse_m'] for m in metrics])) if all(m['position_rmse_m'] is not None for m in metrics) else None,
                       checkpoint_sha256=record['checkpoint']['sha256'],metrics=metrics)
        save(output/'summary.json',summary)
        state.update(status='completed',frames_completed=len(all_rows));save(output/'state.json',state)
    except BaseException as error:
        state.update(status='failed',error=repr(error));save(output/'state.json',state)
        raise


if __name__=='__main__':main()
