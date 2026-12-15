#!/usr/bin/env python3
"""三卡Loc²真批训练：冻结DINO、同步匹配头、复用原逐样本监督及米制刚体求解。"""
import argparse
import csv
from datetime import datetime, timezone, timedelta
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from train_loc2_tartan import create_examples, sample_loss
from geofusion.data.dataset import load_config
from geofusion.models.loc2_adapter import Loc2GeometryAdapter
from geofusion.filtering.roi_manager import ROIManager
from geofusion.training.throughput import PreparedLoc2Dataset, parallel_loader, collate_loc2
from geofusion.training.checkpoint import atomic_save
from geofusion.utils.provenance import sha256


def save_json(path, value):
    """输入文件路径及对象，原子保存JSON状态，无返回值。"""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


class PredictionAdapter:
    """向原sample_loss提供真批前向的单样本切片，保留官方损失及其随机对应采样。"""

    def __init__(self, adapter, prediction):
        """输入原适配器及可微预测，保存损失接口；不创建或复制网络参数。"""
        self.device = adapter.device
        self.sat_bev_res = adapter.matcher.sat_bev_res
        self.prediction = prediction

    @property
    def matcher(self):
        """无输入，返回损失需要的调用接口；不保存self引用，避免循环持有GPU计算图。"""
        return self

    def __call__(self, ground, aerial, mask):
        """输入原接口占位参数，返回已由DDP网络计算的同样本可微预测。"""
        return self.prediction


def local_rng(generator, numpy_rng, device):
    """输入当前rank采样器及设备，输出仅包含本卡CUDA状态的可恢复随机状态。"""
    return dict(python=random.getstate(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device).cpu(),
                generator=generator.get_state().cpu(), rng=numpy_rng.bit_generator.state)


def summed(values, device):
    """输入本rank数值列表，全局求和并返回CPU列表，所有rank必须同时调用。"""
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor)
    return tensor.cpu().tolist()


def validate_batch_equivalence(adapter, validation, config, device, rank, world, seed):
    """输入验证集和当前模型，比较真实双样本FP32批前向与逐帧前向，并验证原监督损失有限。"""
    # 关闭仅用于卷积加速的TF32，避免不同批次的cuDNN近似误差干扰此严格FP32一致性检查。
    old_cudnn_tf32, old_matmul_tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    datasets, labels, examples = validation
    selected = np.linspace(0, len(examples) - 1, 2 * world, dtype=int)[2 * rank:2 * rank + 2]
    prepared = PreparedLoc2Dataset(datasets, labels, examples, selected, np.tile([10., -10.], (2, 1)),
        config['dataset']['aerial_map'], 336, adapter.ground_hw, adapter.aerial_hw,
        adapter.matcher.sat_bev_res, adapter.input_normalization)
    batch = collate_loc2([prepared[0], prepared[1]])
    if len(batch['records']) != 2:
        raise RuntimeError('Validation equivalence requires two real valid samples')
    adapter.matcher.eval()
    with torch.no_grad():
        ground = adapter.extractor(batch['ground'].to(device))
        aerial = adapter.extractor(batch['aerial'].to(device))
        mask = torch.as_tensor(np.stack([record['mask'] for record in batch['records']]), device=device)
        matching, raw = adapter.matcher(ground, aerial, mask)
        errors, losses = [], []
        for j, record in enumerate(batch['records']):
            single_matching, single_raw = adapter.matcher(ground[j:j + 1], aerial[j:j + 1], mask[j:j + 1])
            torch.testing.assert_close(matching[j:j + 1], single_matching, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(raw[j:j + 1], single_raw, rtol=1e-4, atol=1e-4)
            errors.append(float((matching[j:j + 1] - single_matching).abs().max()))
            features = (ground[j:j + 1], aerial[j:j + 1], mask[j:j + 1], record['p'], record['q'], record['width_m'])
            value = sample_loss(adapter, None, None, record['truth'],
                torch.Generator(device=device).manual_seed(seed + int(record['item'])),
                'official_weak', 1., 'metric_rigid', prepared=features)
            if value is None or not torch.isfinite(value[0]):
                raise RuntimeError('Invalid held-out validation loss')
            losses.append(float(value[0]))
    torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
    torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
    return dict(rank=rank, samples=2, fp32_batch_matches_single=True,
                max_matching_difference=max(errors), finite_validation_losses=losses)


def main():
    """输入torchrun参数和整轮断点，执行固定划分的多卡训练或独立真实样本预检。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--feature-batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--preflight-steps', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=20)
    parser.add_argument('--no-amp', action='store_true')
    args = parser.parse_args()
    if args.feature_batch_size % args.batch_size or min(args.batch_size, args.epochs, args.log_every) < 1:
        parser.error('Feature batch must be a positive multiple of matcher batch')
    rank, world, local = int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.cuda.set_per_process_memory_fraction(.92, device)
    torch.set_num_threads(4)
    dist.init_process_group('nccl', timeout=timedelta(minutes=5), device_id=device)
    if world != 3:
        raise ValueError('This audited training requires exactly three ranks')
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    started = time.perf_counter()
    metadata = dict(status='initializing', started_utc=datetime.now(timezone.utc).isoformat(),
                    arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                    world_size=world, physical_gpus=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    effective_batch=args.batch_size * world, backbone_frozen=True, test_used=False,
                    scope='smoke' if args.preflight_steps else 'training',
                    transition='Resume completed epoch; true batched heads, SyncBatchNorm, BF16 heads/FP32 loss; global batch changed, not bitwise single-GPU continuation')
    try:
        config = load_config(PROJECT / 'configs/dataset.yaml')
        splits = load_config(PROJECT / 'configs/splits/tartandrive2.yaml')
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        original = checkpoint['training_arguments']
        if checkpoint['data_config'] != config or checkpoint['splits'] != splits:
            raise ValueError('Checkpoint dataset configuration or split changed')
        if original['loss_mode'] != 'official_weak' or original['pose_solver'] != 'metric_rigid' or original['roi_size'] != 336:
            raise ValueError('Unreviewed loss/geometry transition')
        if original['stride'] != 1 or original['validation_stride'] != 1 or original['max_samples'] is not None:
            raise ValueError('Training must use full train and validation data')
        if rank == 0:
            import train_loc2_after_refresh as audit
            plan = json.loads((audit.QUEUE / 'plan.json').read_text())
            audit.QUEUE = args.output
            metadata['verified_dataset'] = audit.verify_dataset(plan)
            snapshot = args.output / 'source_snapshot'
            shutil.copytree(PROJECT / 'src', snapshot / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            for filename in ['train_loc2_distributed.py', 'train_loc2_tartan.py', 'train_loc2_after_refresh.py']:
                shutil.copy2(PROJECT / 'scripts' / filename, snapshot / filename)
            metadata['source_sha256'] = {str(p.relative_to(snapshot)): sha256(p) for p in snapshot.rglob('*.py')}
            metadata.update(resume_sha256=sha256(args.resume), start_epoch=checkpoint['epoch'] + 1,
                            previous_arguments=original, normalization=checkpoint['input_normalization'])
            if not args.preflight_steps:
                shutil.copy2(args.resume, args.output / 'last.pt')
                previous_best = args.resume.parent / 'best.pt'
                if previous_best.is_file():
                    shutil.copy2(previous_best, args.output / 'best.pt')
            save_json(args.output / 'run_metadata.json', metadata)
        dist.barrier()
        adapter = Loc2GeometryAdapter(None, Path(original['dino_checkpoint']), str(device), args.seed,
                                     allow_untrained=True, roi_size_px=336)
        if sha256(Path(original['dino_checkpoint'])) != checkpoint['backbone_sha256']:
            raise ValueError('DINO weight digest changed')
        adapter.matcher.load_state_dict(checkpoint['model'], strict=True)
        adapter.matcher = torch.nn.SyncBatchNorm.convert_sync_batchnorm(adapter.matcher)
        model = DistributedDataParallel(adapter.matcher, device_ids=[local], broadcast_buffers=False)
        optimizer = torch.optim.AdamW(adapter.matcher.parameters(), lr=original['learning_rate'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        numpy_rng = np.random.default_rng(args.seed)
        if 'distributed_rng_states' in checkpoint:
            saved = checkpoint['distributed_rng_states'][rank]
            numpy_rng.bit_generator.state = saved['rng']
            torch.set_rng_state(saved['torch'].cpu())
            torch.cuda.set_rng_state(saved['cuda'], device)
            random.setstate(saved['python'])
        else:
            numpy_rng.bit_generator.state = checkpoint['rng_state']['rng']
        generator = torch.Generator(device=device).manual_seed(args.seed + 1009 * rank)
        if 'distributed_rng_states' in checkpoint:
            generator.set_state(saved['generator'])
        data = {split: create_examples(config, splits, split, 1, None) for split in ['train', 'validation']}
        if len(data['train'][2]) != 92435 or len(data['validation'][2]) != 10760:
            raise ValueError('Unexpected full-data cardinality')
        history = list(checkpoint['history'])
        best = checkpoint['best_validation_loss']
        start_epoch = checkpoint['epoch'] + 1
        # 初始化断点及优化器加载完成后释放CPU副本，降低三进程启动常驻内存。
        del checkpoint
        metadata.update(status='preflight' if args.preflight_steps else 'running', train_frames=92435,
                        validation_frames=10760, learning_rate=original['learning_rate'])
        current_arguments = {**original, 'output': str(args.output), 'resume': str(args.resume),
            'accumulate': 1, 'feature_batch_size': args.feature_batch_size, 'num_workers': args.num_workers,
            'batch_size_per_rank': args.batch_size, 'world_size': world, 'effective_batch': world * args.batch_size,
            'mixed_precision': 'fp32' if args.no_amp else 'bf16_matcher_fp32_loss', 'pipeline': 'ddp3_true_batched_heads'}
        metadata['training_arguments'] = current_arguments
        if rank == 0:
            save_json(args.output / 'run_metadata.json', metadata)
        dist.barrier()
        torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(start_epoch, args.epochs):
            for split in ['train', 'validation']:
                training = split == 'train'
                model.train(training)
                datasets, labels, examples = data[split]
                order = numpy_rng.permutation(len(examples)) if training else np.arange(len(examples))
                offsets = numpy_rng.normal(0, 20, (len(order), 2)) if training else np.tile([10., -10.], (len(order), 1))
                # 不使用DistributedSampler的重复补齐：每个真实样本仅分配给一个rank。
                shard, perturb = order[rank::world], offsets[rank::world]
                if args.preflight_steps:
                    # 仅预取本次真实预检所需数据，让最后一批正常耗尽，避免强制终止预取worker。
                    shard = shard[:args.preflight_steps * args.batch_size]
                    perturb = perturb[:len(shard)]
                steps_by_rank = [math.ceil(len(order[r::world]) / args.batch_size) for r in range(world)]
                if len(set(steps_by_rank)) != 1:
                    raise ValueError('Uneven collective step counts; explicit tail redistribution required')
                prepared = PreparedLoc2Dataset(datasets, labels, examples, shard, perturb,
                    config['dataset']['aerial_map'], 336, adapter.ground_hw, adapter.aerial_hw,
                    adapter.matcher.sat_bev_res, adapter.input_normalization)
                loader = parallel_loader(prepared, args.feature_batch_size, args.num_workers,
                    args.seed + epoch * 13 + rank, collate_loc2)
                loss_sum = 0.
                valid_count = attempted_count = step_count = 0
                split_started = time.perf_counter()
                warm_started = None
                warm_samples = 0
                progress = tqdm(total=len(order), desc=f'{split} [{epoch + 1}/{args.epochs}] 3GPU', disable=rank != 0, mininterval=2.)
                iterator = iter(loader)
                for batch in iterator:
                    records = batch['records']
                    nonempty = torch.tensor(int(bool(records)), device=device)
                    dist.all_reduce(nonempty, op=dist.ReduceOp.MIN)
                    if not nonempty.item():
                        raise RuntimeError('A rank has no valid RGB-D/ROI samples; refusing dummy samples')
                    with torch.no_grad():
                        gf = adapter.extractor(batch['ground'].to(device, non_blocking=True))
                        sf = adapter.extractor(batch['aerial'].to(device, non_blocking=True))
                    first_position = batch['last_position'] - batch['attempted'] + 1
                    chunks = math.ceil(batch['attempted'] / args.batch_size)
                    for chunk in range(chunks):
                        lower = first_position + chunk * args.batch_size
                        upper = min(lower + args.batch_size, batch['last_position'] + 1)
                        indices = [i for i, record in enumerate(records) if lower <= record['position'] < upper]
                        count = torch.tensor(len(indices), device=device)
                        dist.all_reduce(count, op=dist.ReduceOp.MIN)
                        if not count.item():
                            raise RuntimeError('Empty rank microbatch; refusing altered BatchNorm statistics')
                        items = [records[i] for i in indices]
                        mask = torch.as_tensor(np.stack([record['mask'] for record in items]), device=device)
                        with torch.set_grad_enabled(training):
                            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=not args.no_amp):
                                matching, raw = model(gf[indices], sf[indices], mask)
                            matching, raw = matching.float(), raw.float()
                            losses = []
                            for j, record in enumerate(items):
                                proxy = PredictionAdapter(adapter, (matching[j:j + 1], raw[j:j + 1]))
                                features = (gf[indices[j]:indices[j] + 1], sf[indices[j]:indices[j] + 1],
                                            mask[j:j + 1], record['p'], record['q'], record['width_m'])
                                sample_generator = generator if training else torch.Generator(device=device).manual_seed(args.seed + 100000 + int(record['item']))
                                value = sample_loss(proxy, None, None, record['truth'], sample_generator,
                                    'official_weak', 1., 'metric_rigid', prepared=features)
                                if value is not None:
                                    losses.append(value[0])
                            local_sum = torch.stack(losses).sum() if losses else matching.sum() * 0
                            global_count = torch.tensor(len(losses), device=device, dtype=torch.float32)
                            dist.all_reduce(global_count)
                            loss = local_sum * world / global_count.clamp_min(1)
                            finite = torch.tensor(int(torch.isfinite(loss).item()), device=device)
                            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                            if not finite.item():
                                raise RuntimeError('Nonfinite distributed loss')
                            if training:
                                optimizer.zero_grad(set_to_none=True)
                                loss.backward()
                                norm = torch.nn.utils.clip_grad_norm_(adapter.matcher.parameters(), 5.)
                                if not torch.isfinite(norm):
                                    raise RuntimeError('Nonfinite distributed gradient')
                                if global_count.item():
                                    optimizer.step()
                        loss_sum += float(local_sum.detach())
                        valid_count += len(losses)
                        attempted_count += upper - lower
                        step_count += 1
                        if step_count % args.log_every == 0 or (args.preflight_steps and step_count == args.preflight_steps):
                            totals = summed([loss_sum, valid_count, attempted_count], device)
                            elapsed = time.perf_counter() - split_started
                            if rank == 0:
                                report = dict(epoch=epoch, split=split, visited=int(totals[2]), valid_samples=int(totals[1]),
                                    total_samples=len(order), mean_loss=totals[0] / max(totals[1], 1),
                                    frames_per_second=totals[2] / elapsed, optimizer_steps=step_count if training else 0,
                                    effective_batch=world * args.batch_size, world_size=world)
                                report.update(gpu_allocated_bytes=torch.cuda.memory_allocated(device),
                                              gpu_reserved_bytes=torch.cuda.memory_reserved(device))
                                if warm_started is not None:
                                    report['steady_frames_per_second'] = (totals[2] - warm_samples) / max(time.perf_counter() - warm_started, 1e-9)
                                save_json(args.output / f'{split}_progress.json', report)
                                print(json.dumps(report), flush=True)
                                progress.update(int(totals[2]) - progress.n)
                                progress.set_postfix(loss=f'{report["mean_loss"]:.3f}', fps=f'{report["frames_per_second"]:.2f}')
                        del matching, raw, local_sum, loss, losses, items, mask, value, features, proxy
                        if args.preflight_steps and step_count >= args.preflight_steps:
                            peaks = [None] * world
                            report = dict(rank=rank, peak_allocated=torch.cuda.max_memory_allocated(device),
                                peak_reserved=torch.cuda.max_memory_reserved(device), optimizer_steps=step_count,
                                effective_batch=world * args.batch_size)
                            dist.all_gather_object(peaks, report)
                            # 验证梯度同步后的可训练参数在三卡完全一致。
                            checksum = torch.stack([p.detach().double().sum() for p in adapter.matcher.parameters()]).sum()
                            checks = [torch.zeros_like(checksum) for _ in range(world)]
                            dist.all_gather(checks, checksum)
                            if max(float(x) for x in checks) - min(float(x) for x in checks) > 1e-7:
                                raise RuntimeError('DDP model replicas diverged')
                            validation = validate_batch_equivalence(adapter, data['validation'], config, device, rank, world, args.seed)
                            validation_reports = [None] * world
                            dist.all_gather_object(validation_reports, validation)
                            # 预检数据集恰好包含所需步数，正常推进到StopIteration以清理worker和固定页线程。
                            if next(iterator, None) is not None:
                                raise RuntimeError('Preflight unexpectedly has unconsumed batches')
                            if rank == 0:
                                metadata.update(status='completed', preflight_peaks=peaks, replicas_equal=True,
                                    elapsed_s=time.perf_counter() - started, benchmark=report,
                                    validation_equivalence=validation_reports)
                                save_json(args.output / 'run_metadata.json', metadata)
                            progress.close()
                            dist.destroy_process_group()
                            return
                    del gf, sf, batch
                    if warm_started is None:
                        warm_samples = summed([attempted_count], device)[0]
                        warm_started = time.perf_counter()
                progress.close()
                totals = summed([loss_sum, valid_count, attempted_count, step_count if training else 0], device)
                if totals[1] == 0 or int(totals[2]) != len(order):
                    raise RuntimeError('Empty loss or missing/duplicated distributed sample coverage')
                row = dict(epoch=epoch, split=split, mean_loss=totals[0] / totals[1], samples=int(totals[1]),
                    attempted_samples=int(totals[2]), skipped_samples=int(totals[2] - totals[1]),
                    optimizer_steps=step_count if training else 0, time_s=time.perf_counter() - split_started,
                    gpu_peak_bytes=torch.cuda.max_memory_allocated(device))
                history.append(row)
                if rank == 0:
                    print(json.dumps(dict(epoch_summary=row)), flush=True)
                    if not training:
                        # 沿用原训练的验证集中心裁图诊断；此项不参与选模或测试集评估。
                        manager = ROIManager(config['dataset']['aerial_map'])
                        accepted, inliers, errors = [], [], []
                        for sequence in splits['validation']:
                            ds = datasets[sequence]
                            index = len(ds) // 2
                            truth = labels[sequence][index]
                            roi = manager.crop(truth[:2], size=336, out_size=518, roi_id='validation_oracle_diagnostic')
                            result = adapter(ds[index], roi)
                            accepted.append(bool(result['geometry_valid']))
                            inliers.append(result.get('inlier_ratio', 0.))
                            if result['geometry_valid']:
                                errors.append(float(np.linalg.norm(result['estimated_pose'][:2] - truth[:2])))
                        geometry = dict(epoch=epoch, samples=len(accepted), accepted=sum(accepted),
                            median_inlier_ratio=float(np.median(inliers)),
                            median_error_accepted_m=float(np.median(errors)) if errors else None)
                        with (args.output / 'geometry_validation.jsonl').open('a') as stream:
                            stream.write(json.dumps(geometry) + '\n')
                        print(json.dumps(dict(geometry_validation=geometry)), flush=True)
            improved = row['mean_loss'] < best
            best = min(best, row['mean_loss'])
            states = [None] * world
            dist.all_gather_object(states, local_rng(generator, numpy_rng, device))
            if rank == 0:
                blob = dict(model=adapter.matcher.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                    best_validation_loss=best, validation_loss=row['mean_loss'], history=history, seed=args.seed,
                    data_config=config, splits=splits, backbone_sha256=sha256(Path(original['dino_checkpoint'])),
                    scope='training', architecture='official KittiCrossViewMatcher; TartanDrive robot coordinates',
                    input_normalization=adapter.input_normalization,
                    input_geometry=dict(ground_hw=adapter.ground_hw, aerial_hw=adapter.aerial_hw, roi_size_px=336),
                    training_arguments=current_arguments, distributed_arguments=metadata['arguments'],
                    distributed_rng_states=states, world_size=world)
                atomic_save(blob, args.output / 'last.pt')
                if improved:
                    atomic_save(blob, args.output / 'best.pt')
                with (args.output / 'loss_curve.csv').open('w') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(history[0]))
                    writer.writeheader()
                    writer.writerows(history)
                metadata.update(last_completed_epoch=epoch, best_validation_loss=best)
                save_json(args.output / 'run_metadata.json', metadata)
            dist.barrier()
        if rank == 0:
            metadata.update(status='completed', completed_utc=datetime.now(timezone.utc).isoformat())
            save_json(args.output / 'run_metadata.json', metadata)
        dist.destroy_process_group()
    except BaseException as error:
        if rank == 0:
            metadata.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=repr(error))
            save_json(args.output / 'run_metadata.json', metadata)
        raise


if __name__ == '__main__':
    main()
