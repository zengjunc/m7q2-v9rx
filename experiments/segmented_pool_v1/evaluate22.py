#!/usr/bin/env python3
"""以作者完整数据处理和PF链路执行论文文字参数/代码默认参数的独立对照。"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

PROJECT = Path(os.environ.get('GEOFUSION_PROJECT_ROOT', Path(__file__).resolve().parents[2]))
SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE / 'src'))
sys.path.insert(0, str(SOURCE / '.deps'))
sys.path.insert(0, str(SOURCE / 'external/bev-patch-pf/src'))

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import yaml

from dataset.tartandrive import TartanDriveSequence
from particle_filter import ParticleFilter
from utils.misc import seed_everything
from geofusion.models.bev_adapter import BEVObservationAdapter
from geofusion.evaluation.metrics import compute_metrics


def sha256(path):
    """输入文件路径，流式输出SHA256。"""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    """输入路径和对象，以原子替换输出JSON状态。"""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


class OfficialSensors(Dataset):
    """输入作者Sequence，输出使用原预处理方法且不包含GT位姿的推理帧。"""
    def __init__(self, sequence, quality_provider=None):
        """输入已加载Sequence，保留传感器读取器、时间和独立VO增量。"""
        self.source = sequence
        self.quality_provider = quality_provider

    def __len__(self):
        """无输入，输出原始同步帧数。"""
        return len(self.source)

    def __getitem__(self, index):
        """输入帧序号，调用作者原图像/深度方法并返回不含GT的模型输入。"""
        source = self.source
        data = {'ground_image': source.get_ground_image(index),
                'ground_depth': source.get_ground_depth(index),
                'info': {'K': source.intrinsic, 'cam2enu': source.CAM2ENU},
                'timestamp': source.poses[index, 0], 'action': source.actions[index]}
        if self.quality_provider is not None:
            data['info']['depth_quality'] = self.quality_provider.quality(source.depth_paths[index], data['ground_depth'].shape)
        return data


def render_summary(output, state, plan):
    """输入完整运行状态，按已完成场景更新指标CSV、论文对比和完整时的分组统计。"""
    paper_cfg = yaml.safe_load((PROJECT / 'external/bev-patch-pf/paper_scripts/config/experiment/tartandrive.yaml').read_text())
    ordered = paper_cfg['dataset']['scenes']['seen'] + paper_cfg['dataset']['scenes']['unseen']
    paper_values = [2.10, 1.62, 1.11, 1.64, 1.57, 2.38, 1.61, 3., 4.02, 7.64, 2.24,
                    5.89, 2.72, 3.30, 1.93, 2.33, 3.17, 3.85, 4.69, 2.74, 4.23, 4.37]
    rows = []
    for job in state['jobs']:
        if job['status'] != 'completed':
            continue
        metrics = json.loads((output / job['sequence'] / 'metrics.json').read_text())
        index = ordered.index(job['sequence'])
        rows.append(dict(paper_id=f'TD{index+1:02d}', sequence=job['sequence'],
            split='seen' if index < 6 else 'unseen', paper_ate_rmse_m=paper_values[index], **metrics))
    if rows:
        with (output / 'scene_metrics.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(status=state['status'], profile=state['profile'],
        completed=len(rows), expected=len(state['jobs']), full_test_complete=False,
        scope=state['scope'], dataset_root=state['dataset_root'])
    if state['scope'] == 'all22_full' and len(rows) == 22:
        summary['full_test_complete'] = True
        summary['groups'] = {}
        for label, selected in [('all', rows), ('seen', [r for r in rows if r['split'] == 'seen']),
                                ('unseen', [r for r in rows if r['split'] == 'unseen'])]:
            count = sum(row['frames'] for row in selected)
            summary['groups'][label] = {'frames': count,
                'sequence_mean_ate_rmse_m': float(np.mean([row['ate_rmse_m'] for row in selected])),
                'frame_weighted_ate_rmse_m': float(np.sqrt(sum(row['frames']*row['ate_rmse_m']**2 for row in selected)/count))}
    save(output / 'evaluation_summary.json', summary)
    lines = ['# FP32分组归约推理实验', '', f'配置组：{state["profile"]}；状态：{state["status"]}；完成{len(rows)}/{len(state["jobs"])}。', '',
        '原数据变换与逐帧PF，重采样后记录位姿。segmented执行只改变BEV累加顺序；eager是原始算子对照。随机种子在模型构造前仅设置一次，按官方顺序连续执行。', '',
        '|论文编号|场景|论文ATE(m)|本次ATE(m)|失锁帧占比|', '|---|---|---:|---:|---:|']
    for row in rows:
        lines.append(f'|{row["paper_id"]}|{row["sequence"]}|{row["paper_ate_rmse_m"]:.2f}|{row["ate_rmse_m"]:.3f}|{row["lost_frame_fraction"]:.2%}|')
    if summary['full_test_complete']:
        lines += ['', '逐轨迹均值：' + str(summary['groups']['all']['sequence_mean_ate_rmse_m']) + 'm。']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def main():
    """输入冻结配置、参数组、数据版本和场景选择，输出逐帧轨迹与可审计批次。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--execution', choices=['eager','segmented'], default='segmented')
    parser.add_argument('--observation-interval',type=int,choices=[1],default=1)
    parser.add_argument('--profile', required=True, choices=['paper_text', 'author_defaults'])
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--input-manifest', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sequence')
    parser.add_argument('--first-scenes', type=int, help='按原顺序重放前N条，保留跨场景随机状态')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--allow-shared-gpu',action='store_true')
    parser.add_argument('--gpu-memory-gib',type=float)
    variants=parser.add_mutually_exclusive_group()
    variants.add_argument('--mask-invalid-depth',action='store_true')
    variants.add_argument('--stereo-pooling',action='store_true')
    parser.add_argument('--stereo-conflict-weight',type=float,default=.25)
    parser.add_argument('--stereo-cache-root',type=Path,default=PROJECT/'outputs/cache/stereo_pooling')
    args = parser.parse_args()
    if args.first_scenes is not None and (args.first_scenes < 1 or args.first_scenes > 22 or args.sequence):
        parser.error('first-scenes must be 1..22 and cannot combine with sequence')
    if not np.isfinite(args.stereo_conflict_weight) or not 0<args.stereo_conflict_weight<=1:
        parser.error('stereo-conflict-weight must be in (0,1]')
    if not args.stereo_cache_root.resolve().is_relative_to(PROJECT.resolve()):
        parser.error('stereo cache must stay inside the project')
    output = args.output.resolve()
    if not output.is_relative_to(PROJECT) or output.exists():
        raise ValueError('Requires a fresh output directory inside test')
    plan = yaml.safe_load(args.config.read_text())
    original = yaml.safe_load((SOURCE / 'external/bev-patch-pf/config/run_pf.yaml').read_text())
    sequence_cfg = yaml.safe_load((SOURCE / 'external/bev-patch-pf/config/sequence/tartandrive.yaml').read_text())
    parameters = dict(original['run'])
    if args.profile == 'paper_text':
        for key in ['init_noise_sigma', 'action_gain', 'drift_gain']:
            parameters[key] = plan['profiles']['paper_text'][key]
    manifest_path = args.input_manifest or Path(plan['manifest'])
    manifest = json.loads(manifest_path.read_text())
    dataset_root = args.dataset_root or Path(manifest['root'])
    if dataset_root.resolve() != Path(manifest['root']).resolve():
        raise ValueError('Dataset root and manifest mismatch')
    scenes = [args.sequence] if args.sequence else sequence_cfg['scenes']
    if args.first_scenes is not None:
        scenes = scenes[:args.first_scenes]
    if not set(scenes) <= {row['sequence_id'] for row in manifest['sequences']}:
        raise ValueError('Requested scene absent from audited input version')
    for key in ['checkpoint', 'map']:
        if sha256(plan[key]) != plan[key + '_sha256']:
            raise ValueError(f'{key} SHA mismatch')
    output.mkdir(parents=True)
    scope = 'smoke' if args.max_frames or args.check_only else 'single_scene_diagnostic' if args.sequence else 'all22_full'
    if args.first_scenes is not None and not (args.max_frames or args.check_only):
        scope = 'ordered_prefix_diagnostic'
    state = {'status': 'running', 'profile': args.profile, 'scope': scope,
        'dataset_root': str(dataset_root), 'seed': original['seed'], 'run_parameters': parameters,
        'seed_scope': 'once_before_model_all_scenes_sequential', 'pid': os.getpid(),
        'source_sha': plan['official_repository_sha'], 'input_manifest_sha256': sha256(manifest_path),
        'own_runner_sha256': sha256(Path(__file__)),
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'jobs': [{'sequence': scene, 'status': 'queued'} for scene in scenes]}
    plugin_mode='stereo' if args.stereo_pooling else 'mask' if args.mask_invalid_depth else 'none'
    state['depth_plugin']=dict(mode=plugin_mode,conflict_weight=args.stereo_conflict_weight,cache_root=str(args.stereo_cache_root),
        added_learnable_parameters=0,legacy_source='m7q2-v9rx')
    state['observation_interval']=args.observation_interval
    state['skipped_frame_semantics']='VO prediction only; no old likelihood reuse, EMA update or resampling'
    save(output / 'batch_state.json', state)
    yaml.safe_dump({'plan': plan, 'official_run': original, 'effective_run': parameters},
                   (output / 'resolved_config.yaml').open('w'), sort_keys=False)
    if args.allow_shared_gpu and args.gpu_memory_gib is None:
        raise ValueError('Shared GPU requires an explicit memory budget')
    if args.gpu_memory_gib is not None:
        from geofusion.utils.gpu_budget import configure_gpu_budget
        state['gpu_budget']=configure_gpu_budget(os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0],args.gpu_memory_gib)
    seed_everything(original['seed'])
    torch.set_num_threads(4)
    adapter = BEVObservationAdapter(plan['checkpoint'], device='cuda')
    adapter.model.requires_grad_(False)
    if args.execution == 'segmented':
        from pooling import SegmentedModel
        adapter.model = SegmentedModel(adapter.model).eval()
    state['execution'] = args.execution
    state['reduction_precision'] = 'FP32'
    state['reduction_order_changed'] = args.execution == 'segmented'
    plugin_handle=None
    quality_provider=None
    if plugin_mode!='none':
        from geofusion.plugins.depth_pooling import DepthPoolingPlugin
        plugin_handle=DepthPoolingPlugin(adapter.model,plugin_mode)
        state['depth_plugin']['source_sha256']={name:sha256(SOURCE/name) for name in ['src/geofusion/plugins/depth_pooling.py','src/geofusion/plugins/stereo_quality.py']}
    if args.stereo_pooling:
        from geofusion.plugins.stereo_quality import StereoQualityProvider
        quality_provider=StereoQualityProvider(args.stereo_cache_root,args.stereo_conflict_weight)
        state['depth_plugin']['stereo_rule']=quality_provider.rule
    pf = ParticleFilter(adapter.model, **parameters)
    try:
        for job in state['jobs']:
            scene = job['sequence']
            directory = output / scene
            directory.mkdir()
            job.update(status='running', frame=0)
            save(output / 'batch_state.json', state)
            sequence = TartanDriveSequence(str(dataset_root), scene,
                ground_image_resize=sequence_cfg['ground_image_resize'],
                aerial_image_resize=sequence_cfg['aerial_image_resize'],
                geo_tiff_path=plan['map'], augment=False, sample_poses=False)
            pf.observation_model.geo_handler = sequence.geo_handler
            sequence.geo_handler = None
            truth = sequence.poses[:, 1:4].copy()
            sensor_dataset = OfficialSensors(sequence,quality_provider)
            if args.check_only:
                for i in [0, min(10, len(sequence)-1), len(sequence)-1]:
                    sensor, official = sensor_dataset[i], sequence[i]
                    assert 'gt_xyr' not in sensor
                    assert torch.equal(sensor['ground_image'], official['ground_image'])
                    assert torch.equal(sensor['ground_depth'], official['ground_depth'])
                    assert np.array_equal(sensor['action'], official['action'])
                print('SENSOR_PREPROCESSING_EXACT_MATCH_GT_STRIPPED', flush=True)
            loader = DataLoader(sensor_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
            pf.reset()
            limit = min(len(sequence), args.max_frames or (3 if args.check_only else len(sequence)))
            predictions = []
            elapsed = []
            observations=0;last_observation=None
            torch.cuda.reset_peak_memory_stats()
            with (directory / 'pf_traj.csv').open('w', buffering=1) as trajectory, (directory / 'diagnostics.csv').open('w', buffering=1) as diagnostics, (directory/'observation_schedule.csv').open('x',buffering=1) as schedule, (directory/'online_timing.csv').open('x',buffering=1) as timing:
                trajectory_writer = csv.writer(trajectory)
                trajectory_writer.writerow(['timestamp', 'x', 'y', 'angle'])
                diagnostic_writer = csv.writer(diagnostics)
                diagnostic_writer.writerow(['frame', 'error_m', 'ess_before_resample', 'alpha', 'var', 'var_ema', 'resampled', 'vo_dx', 'vo_dy', 'vo_yaw'])
                schedule_writer=csv.writer(schedule);schedule_writer.writerow(['frame','observation_used','visual_evidence_current','observation_age_frames'])
                timer=csv.writer(timing);timer.writerow(['frame','core_seconds','frame_with_io_seconds'])
                frame_read_started=time.perf_counter()
                for i, frame in enumerate(loader):
                    started = time.perf_counter()
                    if not pf.is_initialized:
                        pf.initialize(truth[0], init_noise_sigma=np.array(parameters['init_noise_sigma']))
                    action = frame['action'][0].numpy()
                    pf.predict(action)
                    results = {}
                    observed=i % args.observation_interval == 0
                    if observed:
                        pf.update(frame['ground_image'], frame['ground_depth'], frame['info'], results)
                        observations+=1
                        last_observation={k:results[k] for k in ('alpha','var','var_ema')}
                    else:
                        if last_observation is None:raise RuntimeError('First frame must observe')
                        results=dict(last_observation)
                    ess = 1 / sum(p.weight**2 for p in pf.particles)
                    resampled = pf.resample() if observed else False
                    pose = pf.pose.copy()
                    torch.cuda.synchronize()
                    elapsed.append(time.perf_counter()-started)
                    predictions.append(pose)
                    timestamp = float(frame['timestamp'][0])
                    trajectory_writer.writerow([f'{timestamp:.6f}', *pose])
                    error = float(np.linalg.norm(pose[:2]-truth[i, :2]))
                    diagnostic_writer.writerow([i, error, ess, results['alpha'], results['var'], results['var_ema'], resampled, *action])
                    if i % 100 == 0 or i == limit-1:
                        job.update(frame=i+1, total_frames=limit, latest_error_m=error)
                        save(output / 'batch_state.json', state)
                        print(f'{args.profile} {scene} {i+1}/{limit} error={error:.3f}m alpha={results["alpha"]:.4f}', flush=True)
                    schedule_writer.writerow([i,observed,observed,i % args.observation_interval])
                    timer.writerow([i,elapsed[-1],time.perf_counter()-frame_read_started])
                    frame_read_started=time.perf_counter()
                    if i+1 >= limit:
                        break
            metrics, _ = compute_metrics(np.array(predictions), truth[:limit])
            metrics.update(fps=float(1/np.mean(elapsed)),
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                scope=scope, profile=args.profile,depth_plugin=plugin_mode,observation_count=observations,
                observation_interval=args.observation_interval,visual_call_reduction=1-observations/limit,
                timing_scope='RGBD_loading_plus_PF_and_audit_writes; excludes_offline_depth_and_VO')
            save(directory / 'metrics.json', metrics)
            job.update(status='completed', metrics=metrics)
            save(output / 'batch_state.json', state)
            render_summary(output, state, plan)
        state['status'] = 'completed'
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        for job in state['jobs']:
            if job['status'] == 'running':
                job.update(status='failed', error=repr(error))
        raise
    finally:
        if plugin_handle is not None:
            plugin_handle.close()
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save(output / 'batch_state.json', state)
        render_summary(output, state, plan)


if __name__ == '__main__':
    main()
