#!/usr/bin/env python3
"""仅 TartanDrive2 训练/验证的 Loc² 适配；可从官方 DINO 权重和随机匹配头开始。"""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import shutil
import sys
import time
from tqdm import tqdm
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
import numpy as np
import torch
import yaml
from geofusion.data.dataset import TartanDrive2Dataset,load_config
from geofusion.models.loc2_adapter import Loc2GeometryAdapter
from geofusion.filtering.roi_manager import ROIManager
from geofusion.evaluation.metrics import load_labels
from geofusion.geometry.se2 import rotation
from geofusion.training.correspondence_loss import geometric_infonce
from geofusion.utils.provenance import sha256,repository_shas
from geofusion.training.checkpoint import atomic_save,capture_rng,restore_rng,validate_resume
from geofusion.training.throughput import PreparedLoc2Dataset,parallel_loader,collate_loc2,feature_samples


def create_examples(config,splits,split,stride,max_samples):
    """输入固定轨迹划分、步长和数量上限，输出训练或验证帧索引；拒绝测试集。"""
    if split not in ['train','validation']:raise ValueError('Test split forbidden in training')
    examples=[];datasets={};labels={}
    for seq in splits[split]:
        cfg=json.loads(json.dumps(config));cfg['dataset']['motion_file']='pycuvslam.csv'
        datasets[seq]=TartanDrive2Dataset(cfg,seq,PROJECT/'outputs/data_audit/dataset_manifest.json',require_motion=False)
        labels[seq]=load_labels(cfg['dataset']['root'],seq)[1]
        for index in range(0,len(datasets[seq]),stride):examples.append((seq,index))
    # 均匀固定样本，避免仅取第一条轨迹；正式运行不设置 max_samples。
    if max_samples and len(examples)>max_samples:
        examples=[examples[i] for i in np.linspace(0,len(examples)-1,max_samples,dtype=int)]
    return datasets,labels,examples


def sample_loss(adapter,frame,roi,truth,generator,loss_mode="official_weak",geometry_weight=1.,pose_solver="metric_rigid",prepared=None):
    """输入训练帧/真实位姿与 ROI，输出官方 InfoNCE+BEV位姿损失和诊断；标签仅用于监督。"""
    from models.utils import weighted_procrustes_2d_with_scale,weighted_procrustes_2d
    from models.loss import compute_infonce_loss_match_all_with_scale_select_negatives,loss_bev_space
    if prepared is None:
        gf,sf,mask,p,q,_,_=adapter.features(frame,roi)
        width_m=roi.image.shape[0]*abs(roi.affine.a)
    else:gf,sf,mask,p,q,width_m=prepared
    if mask.sum()<10:return None
    # 在已知 ROI 的局部平移原点表示世界点，避免 UTM float32 精度损失。
    origin=np.asarray(truth[:2],dtype=np.float64)
    q_tensor=torch.tensor(q-origin,device=adapter.device,dtype=torch.float32)[None]
    p_tensor=torch.tensor(p,device=adapter.device,dtype=torch.float32)[None]
    matching,raw=adapter.matcher(gf,sf,mask)
    if loss_mode=='geometric_only':
        rgt=torch.tensor(rotation(truth[2]),device=adapter.device,dtype=torch.float32)
        spacing=width_m/adapter.matcher.sat_bev_res
        supervised=geometric_infonce(raw[0],p_tensor[0],q_tensor[0],mask[0],rgt,torch.zeros(2,device=adapter.device),radius_m=max(1.5,spacing*.8))
        if supervised is None:return None
        loss,statistics=supervised
        return loss,{'infonce':None,'pose_virtual_error_m':None,'estimated_scale':1.,'geometry_infonce':float(loss.detach()),**statistics}
    flat=matching.flatten(1)
    if not torch.isfinite(flat).all() or float(flat.detach().sum())<=0:return None
    indices=torch.multinomial(flat,512,replacement=False,generator=generator)
    si,gi=indices//len(p),indices%len(p)
    batch=torch.zeros_like(indices)
    ps,qs=p_tensor[batch,gi],q_tensor[batch,si]
    w=flat.gather(1,indices)
    if pose_solver=='metric_rigid':
        r,t,rank=weighted_procrustes_2d(ps,qs,w=w,use_mask=True)
        s=torch.ones(1,1,1,device=adapter.device)
    elif pose_solver=='official_similarity':
        r,t,s,rank=weighted_procrustes_2d_with_scale(ps,qs,w=w,use_mask=True)
    else:raise ValueError('Unknown training pose solver')
    if r is None or not bool(rank.all()) or not torch.isfinite(s).all():return None
    rgt=torch.tensor(rotation(truth[2]),device=adapter.device,dtype=torch.float32)[None]
    tgt=torch.zeros(1,1,2,device=adapter.device)
    # 深度已是米制，训练监督保持共同尺度为 1；不从测试误差估计尺度。
    scale=torch.ones(1,1,1,device=adapter.device)
    info=compute_infonce_loss_match_all_with_scale_select_negatives(rgt,tgt,qs,ps,scale,si,gi,raw,q_tensor,p_tensor,mask,width_m).mean()
    virtual=torch.tensor([[0.,0.],[5.,0.],[0.,5.],[-5.,0.],[0.,-5.]],device=adapter.device)[None]
    mapped=s*(virtual@r.transpose(1,2))+t
    expected=virtual@rgt.transpose(1,2)
    pose_loss=torch.linalg.vector_norm(mapped-expected,dim=-1).mean()
    # 原训练使用鲁棒 pose+InfoNCE；适配机器人平面坐标，保留两个监督项。
    distance_loss=loss_bev_space(virtual,rgt,tgt,r,t).mean()
    loss=distance_loss+.1*info
    extra={}
    if loss_mode=='geometric_infonce':
        spacing=width_m/adapter.matcher.sat_bev_res
        supervised=geometric_infonce(raw[0],p_tensor[0],q_tensor[0],mask[0],rgt[0],tgt[0],radius_m=max(1.5,spacing*.8))
        if supervised is None:return None
        matching_loss,statistics=supervised
        loss=loss+geometry_weight*matching_loss
        extra=dict(geometry_infonce=float(matching_loss.detach()),**statistics)
    return loss,{'infonce':float(info.detach()),'pose_virtual_error_m':float(pose_loss.detach()),'estimated_scale':float(s.detach().item()),**extra}


def main():
    """输入 CLI 训练参数，输出固定划分曲线、最优权重、优化器状态及来源；smoke 权重明确标记。"""
    parser=argparse.ArgumentParser()
    parser.add_argument('--dino-checkpoint',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--stride',type=int,default=100)
    parser.add_argument('--max-samples',type=int)
    parser.add_argument('--learning-rate',type=float,default=1e-4)
    parser.add_argument('--accumulate',type=int,default=4)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--loss-mode',choices=['official_weak','geometric_infonce','geometric_only'],default='official_weak')
    parser.add_argument('--geometry-weight',type=float,default=1.)
    parser.add_argument('--pose-solver',choices=['metric_rigid','official_similarity'],default='metric_rigid')
    parser.add_argument('--validation-stride',type=int)
    parser.add_argument('--roi-size',type=int,default=256)
    parser.add_argument('--geometry-validation-interval',type=int,default=1)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--preflight',action='store_true',help='只检查模型和全量数据，不更新参数或创建输出目录')
    parser.add_argument('--log-every',type=int,default=1)
    parser.add_argument('--num-workers',type=int,default=0)
    parser.add_argument('--feature-batch-size',type=int,default=1,help='仅冻结DINO批次；匹配头仍逐帧并保留accumulate语义')
    args=parser.parse_args()
    if min(args.epochs,args.stride,args.accumulate,args.geometry_validation_interval,args.log_every,args.roi_size)<1:
        parser.error('Epochs, stride, accumulation, intervals and ROI size must be positive')
    if args.validation_stride is not None and args.validation_stride<1:parser.error('validation-stride must be positive')
    if args.num_workers<0 or args.feature_batch_size<1:parser.error('Invalid workers/feature-batch-size')
    if args.learning_rate<=0 or (args.max_samples is not None and args.max_samples<1):parser.error('Invalid learning-rate/max-samples')
    if args.resume and not args.resume.is_file():parser.error('Resume checkpoint not found')
    if not args.preflight and args.output.exists() and not args.resume:
        parser.error('Output exists; choose another output directory or use --resume')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    config=load_config(PROJECT/'configs/dataset.yaml');splits=load_config(PROJECT/'configs/splits/tartandrive2.yaml')
    adapter=Loc2GeometryAdapter(args.checkpoint,args.dino_checkpoint,args.device,args.seed,allow_untrained=args.checkpoint is None,roi_size_px=args.roi_size)
    manager=ROIManager(config['dataset']['aerial_map'])
    data={split:create_examples(config,splits,split,(args.validation_stride or args.stride) if split=='validation' else args.stride,args.max_samples) for split in ['train','validation']}
    plan=dict(train_frames=len(data['train'][2]),validation_frames=len(data['validation'][2]),trainable_parameters=sum(p.numel() for p in adapter.matcher.parameters() if p.requires_grad),backbone_frozen=True,fresh_heads=args.checkpoint is None,test_used=False,num_workers=args.num_workers,feature_batch_size=args.feature_batch_size,pipeline='parallel_frozen_features_v2')
    def make_loader(split,order,offsets,epoch):
        """输入划分、本轮顺序与预先确定的扰动，输出并行CPU预处理与冻结特征批次加载器。"""
        datasets,labels,examples=data[split]
        prepared=PreparedLoc2Dataset(datasets,labels,examples,order,offsets,config['dataset']['aerial_map'],args.roi_size,adapter.ground_hw,adapter.aerial_hw,adapter.matcher.sat_bev_res,adapter.input_normalization)
        return parallel_loader(prepared,args.feature_batch_size,args.num_workers,args.seed+epoch+(100000 if split=='validation' else 0),collate_loc2)
    print(json.dumps(dict(training_plan=plan),indent=2),flush=True)
    if args.preflight:
        # 使用实际训练顺序验证第一份有效样本，只反向计算梯度，不更新参数。
        adapter.matcher.train();rng=np.random.default_rng(args.seed)
        datasets,labels,examples=data['train'];order=rng.permutation(len(examples));offsets=rng.normal(0,20,(len(order),2))
        generator=torch.Generator(device=args.device).manual_seed(args.seed)
        start=time.perf_counter();values=[]
        loader=make_loader('train',order[:max(args.feature_batch_size,20)],offsets[:max(args.feature_batch_size,20)],0)
        for record,prepared in feature_samples(adapter,loader):
            adapter.matcher.zero_grad(set_to_none=True)
            output=sample_loss(adapter,None,None,record['truth'],generator,args.loss_mode,args.geometry_weight,args.pose_solver,prepared=prepared)
            if output is None:continue
            loss,_=output
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite preflight loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in adapter.matcher.parameters()):raise RuntimeError('Nonfinite preflight gradient')
            values.append(float(loss.detach()));del output,loss,prepared
            if len(values)>=3:
                print(json.dumps(dict(preflight_backward_losses=values,optimizer_steps=0,time_s=time.perf_counter()-start,gpu_peak_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0)),flush=True)
                return
        raise RuntimeError('No valid preflight sample within the first 20 attempted frames')
    args.output.mkdir(parents=True,exist_ok=bool(args.resume))
    snapshot=args.output/(f'source_snapshot_runtime_{time.time_ns()}' if args.resume else 'source_snapshot')
    snapshot.mkdir()
    shutil.copytree(PROJECT/'src',snapshot/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(Path(__file__),snapshot/'train_loc2_tartan.py')
    optimizer=torch.optim.AdamW(adapter.matcher.parameters(),lr=args.learning_rate)
    generator=torch.Generator(device=args.device).manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    metadata={'status':'running','source_snapshot':str(snapshot),'scope':'smoke' if args.max_samples else 'training','pretrained_matcher':str(args.checkpoint),'backbone_source':'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth','input_normalization':adapter.input_normalization,'backbone_sha256':sha256(args.dino_checkpoint),'repositories':repository_shas(PROJECT),'training_split':splits['train'],'validation_split':splits['validation'],'test_used':False,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}}
    metadata.update(plan)
    best=float('inf');history=[];start_epoch=0
    def checkpoint_state(epoch,validation_loss):
        """输入已完成轮号和验证损失，输出兼容推理、整轮恢复及完整审计的训练状态。"""
        return {'model':adapter.matcher.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'seed':args.seed,'validation_loss':validation_loss,'best_validation_loss':best,'history':history,'rng_state':capture_rng(generator,rng),'data_config':config,'splits':splits,'backbone_sha256':metadata['backbone_sha256'],'scope':metadata['scope'],'architecture':'official KittiCrossViewMatcher; TartanDrive robot coordinates','input_normalization':adapter.input_normalization,'input_geometry':{'ground_hw':adapter.ground_hw,'aerial_hw':adapter.aerial_hw,'roi_size_px':args.roi_size},'training_arguments':metadata['arguments']}
    if args.resume:
        state=torch.load(args.resume,map_location='cpu',weights_only=False)
        validate_resume(state['training_arguments'],metadata['arguments'],['epochs','stride','validation_stride','max_samples','seed','accumulate','learning_rate','checkpoint','dino_checkpoint','loss_mode','geometry_weight','pose_solver','roi_size','geometry_validation_interval'])
        if state['data_config']!=config or state['splits']!=splits:raise ValueError('Dataset configuration changed')
        if state['backbone_sha256']!=metadata['backbone_sha256']:raise ValueError('Backbone checkpoint changed')
        adapter.matcher.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        best=state['best_validation_loss'];history=state['history'];start_epoch=state['epoch']+1
        restore_rng(state['rng_state'],generator,rng);metadata['resumed_from']=str(args.resume)
        metadata['runtime_transition']=dict(previous_arguments=state['training_arguments'],current_arguments=metadata['arguments'])
        (snapshot/'runtime_transition.json').write_text(json.dumps(metadata['runtime_transition'],indent=2))
    else:atomic_save(checkpoint_state(-1,None),args.output/'last.pt')
    (args.output/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    (args.output/'run_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    try:
        for epoch in range(start_epoch,args.epochs):
            for split in ['train','validation']:
                training=split=='train';adapter.matcher.train(training)
                datasets,labels,examples=data[split]
                order=rng.permutation(len(examples)) if training else np.arange(len(examples))
                offsets=rng.normal(0,20,(len(order),2)) if training else np.tile([10.,-10.],(len(order),1))
                loader=make_loader(split,order,offsets,epoch)
                optimizer.zero_grad();losses=[];steps=0;pending=0;start=time.perf_counter()
                progress=tqdm(total=len(examples),desc=f'{split} [{epoch+1}/{args.epochs}]',mininterval=2.)
                for record,prepared in feature_samples(adapter,loader):
                    visited=record['position'];item=record['item'];seq=record['seq'];index=record['index'];truth=record['truth']
                    progress.update(visited-progress.n)
                    with torch.set_grad_enabled(training):
                        sample_generator=generator if training else torch.Generator(device=args.device).manual_seed(args.seed+100000+int(item))
                        output=sample_loss(adapter,None,None,truth,sample_generator,args.loss_mode,args.geometry_weight,args.pose_solver,prepared=prepared)
                        if output is None:continue
                        loss,diag=output
                        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                        if training:
                            (loss/args.accumulate).backward();pending+=1
                            if pending==args.accumulate:
                                norm=torch.nn.utils.clip_grad_norm_(adapter.matcher.parameters(),5.)
                                if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
                                optimizer.step();optimizer.zero_grad();pending=0;steps+=1
                        losses.append(float(loss.detach()))
                        if len(losses)%args.log_every==0:
                            report=dict(epoch=epoch,split=split,sequence=seq,index=index,visited=visited,valid_samples=len(losses),total_samples=len(examples),loss=losses[-1],frames_per_second=visited/(time.perf_counter()-start),**diag)
                            print(json.dumps(report),flush=True)
                            (args.output/f'{split}_progress.json').write_text(json.dumps(report,indent=2))
                            progress.set_postfix(loss=f'{losses[-1]:.3f}',fps=f'{report["frames_per_second"]:.2f}')
                        del output,loss,prepared
                progress.update(len(examples)-progress.n);progress.close()
                if training and pending:
                    # 补偿最后不足 accumulate 个样本的梯度归一化。
                    for param in adapter.matcher.parameters():
                        if param.grad is not None:param.grad.mul_(args.accumulate/pending)
                    norm=torch.nn.utils.clip_grad_norm_(adapter.matcher.parameters(),5.)
                    if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
                    optimizer.step();optimizer.zero_grad();steps+=1
                if not losses:raise RuntimeError(f'No valid {split} samples')
                row=dict(epoch=epoch,split=split,mean_loss=float(np.mean(losses)),samples=len(losses),attempted_samples=len(examples),skipped_samples=len(examples)-len(losses),optimizer_steps=steps,time_s=time.perf_counter()-start,gpu_peak_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0)
                history.append(row)
                print(json.dumps(dict(epoch_completed=epoch+1,total_epochs=args.epochs,summary=row)),flush=True)
                if not training and (epoch+1)%args.geometry_validation_interval==0:
                    accepted=[];inliers=[];geometry_errors=[]
                    for seq in splits['validation']:
                        ds=datasets[seq];index=len(ds)//2;truth=labels[seq][index]
                        roi=manager.crop(truth[:2],size=args.roi_size,out_size=518,roi_id='validation_oracle_diagnostic')
                        result=adapter(ds[index],roi)
                        accepted.append(bool(result['geometry_valid']));inliers.append(result.get('inlier_ratio',0.))
                        if result['geometry_valid']:geometry_errors.append(float(np.linalg.norm(result['estimated_pose'][:2]-truth[:2])))
                    geometry_row={'epoch':epoch,'samples':len(accepted),'accepted':sum(accepted),'median_inlier_ratio':float(np.median(inliers)),'median_error_accepted_m':float(np.median(geometry_errors)) if geometry_errors else None}
                    with (args.output/'geometry_validation.jsonl').open('a') as stream:stream.write(json.dumps(geometry_row)+'\n')
                    print(json.dumps(dict(geometry_validation=geometry_row)),flush=True)
            improved=row['mean_loss']<best;best=min(best,row['mean_loss'])
            state=checkpoint_state(epoch,row['mean_loss'])
            atomic_save(state,args.output/'last.pt')
            if improved:atomic_save(state,args.output/'best.pt')
            metadata.update(last_completed_epoch=epoch,best_validation_loss=best)
            (args.output/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
            with (args.output/'loss_curve.csv').open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    except BaseException as error:
        metadata.update(status='failed',error=repr(error))
        (args.output/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
        raise
    metadata.update(status='completed',best_validation_loss=best)
    (args.output/'run_metadata.json').write_text(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
