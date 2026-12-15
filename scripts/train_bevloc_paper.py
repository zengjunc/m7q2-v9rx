#!/usr/bin/env python3
"""输入已通过验收的论文分支适配与固定27/9划分，完整重训BEVLoc；不访问测试集。"""
import argparse
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT/'scripts'), str(PROJECT/'scripts/bevloc')]
from run_bevloc_author_baseline import save, sha, utc, MAP
from preflight_bevloc_paper_training import sequence_tables, load_example, loss_forward


def atomic_checkpoint(torch, path, value):
    """输入Torch模块、目标路径与训练状态，原子保存完整断点，不覆盖已冻结PF基线。"""
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def snapshot_sources(output, paths):
    """输入输出目录与源路径，复制实际训练源码并返回哈希。"""
    hashes = {}
    for path in paths:
        relative = path.relative_to(PROJECT)
        destination = output/'source_snapshot'/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        hashes[str(relative)] = sha(path)
    return hashes


def main():
    """输入训练输出、已通过preflight及轮次，完整训练验证，输出曲线和按验证损失选择的权重。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 30:
        raise ValueError('Require explicit 1..30 epoch budget')
    evidence = json.loads((args.preflight/'state.json').read_text())
    if evidence['status'] != 'completed' or len(evidence['steps']) < 8 or len(evidence['validation']) != 9:
        raise ValueError('Completed real training preflight and nine heldout diagnostics required')
    for name, digest in evidence['source_sha256'].items():
        if sha(PROJECT/name) != digest:
            raise ValueError(f'Preflight implementation changed: {name}')
    if not all(np.isfinite(v) and v > 0 for v in evidence['parameter_update_norm'].values()):
        raise ValueError('Required parameter update evidence missing')
    # 拒绝占用其他任务的GPU0；Loc²继续使用1/2/3。
    used = float(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True).strip())
    if used > 512:
        raise RuntimeError(f'GPU0 still busy ({used}MiB); no competing launch')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='starting', pid=os.getpid(), started_utc=utc(), gpu=0, epochs=args.epochs,
                  completed_epochs=0, preflight=str(args.preflight.resolve()), test_access=False,
                  task_checkpoint_initialization=None, warning='Paper-architecture retraining adaptation, not unchanged official code or completed paper reproduction')
    save(args.output/'state.json', report)
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        import torch
        torch.cuda.set_per_process_memory_fraction(.92)
        torch.set_num_threads(4)
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        from paper_training import build_model
        weights = json.loads((PROJECT/'assets/bevloc/base_weight_sources_v1.json').read_text())
        for item in weights:
            path = PROJECT/'assets/bevloc'/Path(item['path']).name
            if sha(path) != item['sha256']:
                raise ValueError(f'Base weight changed: {path}')
        settings = evidence['settings'].copy()
        settings.update(out_path=str(args.output))
        model, changes = build_model(settings, PROJECT/'assets/bevloc/resnet101-5d3b4d8f.pth', PROJECT/'assets/bevloc/dinov2_vitb14_pretrain.pth')
        optimizers = model.configure_optimizers()
        root = Path('/data/panzhaorui/TartanDrive2')
        split_path = PROJECT/'configs/splits/tartandrive2.yaml'
        if sha(split_path) != evidence['split_sha256']:
            raise ValueError('Fixed split changed')
        splits = yaml.safe_load(split_path.read_text())
        forbidden = set(splits['test_seen']+splits['test_unseen'])
        assert len(splits['train']) == 27 and len(splits['validation']) == 9
        assert not set(splits['train']) & set(splits['validation'])
        assert not (set(splits['train']) | set(splits['validation'])) & forbidden
        manifest_path = PROJECT/'outputs/dataset_author_refresh_v1/dataset_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        inputs = {item['sequence_id']: item for item in manifest['sequences']}
        jobs = {}
        data_sources = {}
        for split in ['train', 'validation']:
            jobs[split] = []
            frame_count = 0
            for sequence in splits[split]:
                motion, labels, times, hashes = sequence_tables(root, sequence)
                row = inputs[sequence]
                for filename, field in [('pycuvslam.csv','vo_sha256'),('odom.csv','gt_sha256'),('timestamps.txt','timestamps_sha256')]:
                    if hashes[filename] != row[field]:
                        raise ValueError(f'Author input identity mismatch: {sequence}/{filename}')
                if len(times) != row['frames']:
                    raise ValueError('Author frame count mismatch')
                expected = [f'{i:06d}.png' for i in range(len(times))]
                for folder in ['color','depth']:
                    if sorted(path.name for path in (root/sequence/folder).glob('*.png')) != expected:
                        raise ValueError(f'Incomplete frame coverage: {sequence}/{folder}')
                frame_count += len(times)
                jobs[split].extend((sequence, start) for start in range(0,len(times),8))
                data_sources[sequence] = hashes
            report[f'{split}_frames'] = frame_count
            report[f'{split}_windows'] = len(jobs[split])
        if (report['train_frames'], report['validation_frames']) != (92435,10760):
            raise ValueError('Unexpected full dataset coverage')
        sources = [Path(__file__), PROJECT/'scripts/preflight_bevloc_paper_training.py', PROJECT/'scripts/bevloc/paper_training.py',
                   PROJECT/'scripts/bevloc/sensor_math.py', PROJECT/'scripts/bevloc/native_crop.py', PROJECT/'scripts/bevloc/runtime.py',
                   PROJECT/'scripts/run_bevloc_native_diagnostic.py', PROJECT/'scripts/run_bevloc_author_baseline.py']
        source_hashes = snapshot_sources(args.output,sources)
        source_shas = {name: subprocess.check_output(['git','-C',str(PROJECT/'external'/name),'rev-parse','HEAD'],text=True).strip() for name in ['BEVLoc','robot-eye']}
        save(args.output/'protocol.json', dict(settings=settings, changes=changes, base_weights=weights, source_sha256=source_hashes,
             external_git_shas=source_shas, dataset_manifest_sha256=sha(manifest_path), map_sha256=sha(MAP),
             split_sha256=sha(split_path), inputs=data_sources, crop_equivalence_checks=model.crop_equivalence_checks,
             checkpoint_selection='minimum full validation mean loss, never test ATE', task_checkpoint_initialization=None,
             temporal_window=8, include_short_tails=True, shuffle='seed42+epoch, windows only; within-window chronological',
             optimizer='official configure_optimizers: Adam ground2.5e-4 coarse5e-4 fine1e-4, wd5e-5', precision='BF16 forward, FP32 voxel sums/cosine losses',
             note='10 epochs follows official trainer default; assess validation before any further extension; not a guaranteed paper result'))
        curves=[]
        best=float('inf')
        started=time.monotonic()
        for epoch in range(args.epochs):
            order=np.random.default_rng(42+epoch).permutation(len(jobs['train']))
            total_loss=0.
            model.train()
            for index, selected in enumerate(order):
                sequence, start=jobs['train'][int(selected)]
                sample=load_example(model,root,sequence,start)
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss, parts=loss_forward(model,sample)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f'Nonfinite training loss at {sequence}/{start}')
                loss.backward()
                gradient_norms = torch.stack(torch._foreach_norm([parameter.grad for parameter in model.parameters() if parameter.grad is not None]))
                if not bool(torch.isfinite(gradient_norms).all()):
                    raise RuntimeError(f'Nonfinite training gradient at {sequence}/{start}')
                for optimizer in optimizers:
                    optimizer.step()
                total_loss+=float(loss.detach())
                if index%20==0 or index+1==len(order):
                    report.update(status='training', epoch=epoch+1, completed_windows=index+1, total_windows=len(order),
                        train_mean_loss=total_loss/(index+1), cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                        elapsed_seconds=time.monotonic()-started, updated_utc=utc())
                    save(args.output/'state.json',report)
                    print(json.dumps(report),flush=True)
            model.eval()
            val_total=0.
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                for index,(sequence,start) in enumerate(jobs['validation']):
                    sample=load_example(model,root,sequence,start)
                    loss,parts=loss_forward(model,sample)
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError(f'Nonfinite validation loss at {sequence}/{start}')
                    val_total+=float(loss)
                    if index%20==0 or index+1==len(jobs['validation']):
                        report.update(status='validation',validation_completed_windows=index+1,updated_utc=utc())
                        save(args.output/'state.json',report)
            val_mean=val_total/len(jobs['validation'])
            curves.append(dict(epoch=epoch+1,train_mean_loss=total_loss/len(order),validation_mean_loss=val_mean))
            checkpoint=dict(state_dict=model.state_dict(),optimizer_states=[opt.state_dict() for opt in optimizers],
              epoch=epoch+1, settings=settings, changes=changes, curves=curves, seed=42,
              rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),numpy=np.random.get_state(),python=random.getstate()),
              source_sha256=source_hashes, preflight_only=False, trained_split_sha256=sha(split_path), protocol=str(args.output/'protocol.json'))
            atomic_checkpoint(torch,args.output/'last.pt',checkpoint)
            if val_mean<best:
                best=val_mean
                atomic_checkpoint(torch,args.output/'best.pt',checkpoint)
            save(args.output/'curves.json',curves)
            report.update(completed_epochs=epoch+1,best_validation_mean_loss=best,updated_utc=utc())
            save(args.output/'state.json',report)
        report.update(status='completed',finished_utc=utc())
        save(args.output/'state.json',report)
    except KeyboardInterrupt:
        report.update(status='stopped',updated_utc=utc())
        save(args.output/'state.json',report)
        raise
    except Exception as error:
        report.update(status='failed',error=repr(error),updated_utc=utc())
        save(args.output/'state.json',report)
        raise


if __name__=='__main__':
    main()
