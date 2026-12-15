#!/usr/bin/env python3
"""验证集上的因果PF比较：官方VO、固定PF参数、独立后验诊断与VO速度。"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from policy import ObservationPolicy


POSTERIOR_DEFINITION = 'pre_resample_weighted_second_moment_about_emitted_post_resample_pose_v1'
MOTION_INCREMENT_THRESHOLD_M = .01
LOW_MOTION_MIN_FRACTION = .10
LOW_MOTION_MIN_PATH_M = 1.


def posterior_snapshot(particles):
    """输入更新后粒子，输出独立位置/航向及权重副本，不访问PF位姿缓存或随机数。"""
    values = np.asarray([[p.x, p.y, p.theta] for p in particles], dtype=np.float64)
    weights = np.asarray([p.weight for p in particles], dtype=np.float64)
    if not len(weights) or not np.isfinite(values).all() or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Invalid PF posterior')
    return values, weights / weights.sum()


def posterior_dispersion(values, weights, output_pose):
    """输入重采样前快照和实际输出位姿，输出相对该输出中心的二阶矩与RMS离散度。"""
    difference = values - np.asarray(output_pose, dtype=np.float64)
    difference[:, 2] = (difference[:, 2] + math.pi) % (2 * math.pi) - math.pi
    # 输出中心可能因重采样而偏离后验均值，因此这是二阶矩，不能误称均值中心协方差。
    moment = (difference * weights[:, None]).T @ difference
    return {'posterior_sigma_xy_m': float(np.sqrt(max(0., moment[0, 0] + moment[1, 1]))),
            'posterior_sigma_yaw_rad': float(np.sqrt(max(0., moment[2, 2]))),
            'posterior_moment_xx_m2': float(moment[0, 0]),
            'posterior_moment_xy_m2': float(moment[0, 1]),
            'posterior_moment_yy_m2': float(moment[1, 1]),
            'posterior_moment_yawyaw_rad2': float(moment[2, 2])}


def vo_velocity(action, dt):
    """输入前车体坐标系VO增量与其时间间隔，输出局部平均速度；首帧无速度估计。"""
    if dt is None:
        return {'vo_dt_s': '', 'v_forward_mps': '', 'v_left_mps': '',
                'yaw_rate_radps': '', 'velocity_valid': False}
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(action).all():
        raise ValueError('VO velocity requires finite action and strictly positive timestamp delta')
    return {'vo_dt_s': float(dt), 'v_forward_mps': float(action[0] / dt),
            'v_left_mps': float(action[1] / dt), 'yaw_rate_radps': float(action[2] / dt),
            'velocity_valid': True}


def motion_coverage(vo_timestamps, actions, truth):
    """输入已评估段的VO时间、局部增量与独立GT，输出时长/路程及只依赖VO的固定低运动标记。"""
    timestamps = np.asarray(vo_timestamps, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if not len(timestamps) or len(actions) != len(timestamps) or len(truth) != len(timestamps):
        raise ValueError('Motion coverage requires matching nonempty evaluated arrays')
    # 首帧没有前驱位姿，仅统计实际观察到的N-1次运动；不据GT筛选或改变轨迹片段。
    increments = np.linalg.norm(actions[1:, :2], axis=1)
    path_length = float(increments.sum())
    motion_fraction = float(np.mean(increments > MOTION_INCREMENT_THRESHOLD_M)) if len(increments) else 0.
    low_motion = motion_fraction < LOW_MOTION_MIN_FRACTION or path_length < LOW_MOTION_MIN_PATH_M
    return {'duration_s': float(timestamps[-1] - timestamps[0]),
            'duration_source': 'evaluated_VO_last_minus_first_timestamp',
            'path_length_m': path_length, 'path_length_source': 'sum_author_VO_local_xy_increment_norms',
            'gt_path_length_m': float(np.linalg.norm(np.diff(truth[:, :2], axis=0), axis=1).sum()),
            'gt_path_length_usage': 'evaluation_statistic_only_never_segment_selection',
            'vo_motion_frame_fraction': motion_fraction, 'motion_interval_count': len(increments),
            'motion_increment_threshold_m': MOTION_INCREMENT_THRESHOLD_M,
            'low_motion_min_fraction': LOW_MOTION_MIN_FRACTION,
            'low_motion_min_path_m': LOW_MOTION_MIN_PATH_M,
            'diagnostic_low_motion': low_motion,
            'motion_interpretation': '固定前缀运动不足，仅用于接口和静态漂移诊断，不能宣称长运动段定位性能。' if low_motion else '此标记仅说明达到预设最低运动量，不代表完成长段或泛化验证。'}


def parse_args():
    """读取验证命令行并输出参数；只允许独立调参/校准验证角色。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--execution',choices=['eager','segmented'],default='eager')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--variant', required=True, choices=['baseline', 'probabilistic', 'mask'])
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--policy', choices=['every','fixed2','adaptive'], default='every')
    parser.add_argument('--role', required=True, choices=['tune', 'calibration', 'all_validation'])
    parser.add_argument('--max-frames', type=int, default=256, help='0表示完整轨迹')
    parser.add_argument('--max-scenes', type=int, default=0, help='0表示角色内全部轨迹')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--gpu-memory-gib', type=float, default=4.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--depth-scale', type=float, default=1.)
    args = parser.parse_args()
    if args.max_frames < 0 or args.max_scenes < 0:
        parser.error('frame/scene limits must be nonnegative')
    if not np.isfinite(args.depth_scale) or args.depth_scale <= 0:
        parser.error('depth-scale must be finite and positive')
    if args.checkpoint and args.variant != 'probabilistic':
        parser.error('checkpoint is only valid for probabilistic mapper')
    return args


def main():
    """输入实验配置和验证角色，输出独立新目录的逐帧预测、经验离散度与真实标签评分。"""
    args = parse_args()
    if args.variant != 'baseline' or args.checkpoint or args.depth_scale != 1.:
        raise ValueError('This experiment changes only observation frequency')
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from common import (PROJECT, configure_runtime, load_base_model, load_experiment,
                        prepare_output, save_json, sha256, split_roles)
    from dataset.tartandrive import TartanDriveSequence
    from particle_filter import ParticleFilter
    from run_bev_paper_config import OfficialSensors
    from utils.misc import seed_everything
    from geofusion.evaluation.metrics import compute_metrics

    config = load_experiment(args.config)
    runtime = configure_runtime(args.device, args.gpu_memory_gib, args.seed)
    roles = split_roles(config)
    scenes = list(roles['tune'] + roles['calibration']) if args.role == 'all_validation' else list(roles[args.role])
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    if not scenes:
        raise ValueError('Requested validation role has no scenes')
    split_file = yaml.safe_load(Path(config['splits']).read_text())
    all_test = set(split_file.get('test_seen', [])) | set(split_file.get('test_unseen', []))
    if set(scenes) & all_test or not set(scenes) <= set(split_file['validation']):
        raise ValueError('Only original validation trajectories may be evaluated here')
    official = yaml.safe_load((PROJECT / 'external/bev-patch-pf/config/run_pf.yaml').read_text())
    sequence_config = yaml.safe_load((PROJECT / 'external/bev-patch-pf/config/sequence/tartandrive.yaml').read_text())
    parameters = dict(official['run'])
    output = prepare_output(args.output, config)
    protocol = json.loads((output / 'protocol.json').read_text())
    inference_sources = {name: digest for name, digest in protocol['source_sha256'].items()
                         if not name.startswith('experiments/') or
                         Path(name).name in ('common.py', 'evaluate.py', 'mapper.py')}
    state = {'status': 'initializing', 'role': args.role, 'variant': args.variant, 'execution': args.execution,
        'observation_policy': args.policy, 'policy_config': config['observation_policy'],
        'visual_updates_skipped_without_observation_weight_reuse': True,
        'scene_order': scenes, 'test_scenes_used': False,
        'checkpoint_sha256': sha256(args.checkpoint) if args.checkpoint else None,
        'base_checkpoint_sha256': config['base_checkpoint_sha256'],
        'map_sha256': config['map_sha256'], 'manifest_sha256': sha256(config['manifest']),
        'config_sha256': sha256(args.config), 'seed': args.seed,
        'inference_source_sha256': {**inference_sources, 'experiments/segmented_pool_v1/policy.py': sha256(Path(__file__).parent/'policy.py')},
        'depth_scale': args.depth_scale, 'max_frames': args.max_frames,
        'posterior_definition': POSTERIOR_DEFINITION,
        'runtime': runtime, 'run_parameters': parameters,
        'scope': 'validation_prefix_diagnostic' if args.max_frames else 'validation_full_trajectories',
        'seed_scope': 'reset_after_model_and_mapper_construction_before_each_scene_pf_initialization',
        'deviation_from_frozen22_protocol': '只用验证集；每场景独立seed与新PF，重置varEMA、motion action_buffer和位姿缓存。冻结22条原协议只在开始设seed并跨场景保留状态。',
        'ground_truth_access': '仅首帧PF初始化以及推理完成后的评分；不用于当帧地图裁剪、似然、速度或置信度',
        'velocity_source': 'author_pycuvslam_local_SE2_increment_divided_by_VO_timestamp_delta_not_learned',
        'motion_diagnostic_policy': {'moving_increment_gt_m': MOTION_INCREMENT_THRESHOLD_M,
            'low_motion_if_fraction_lt': LOW_MOTION_MIN_FRACTION,
            'or_vo_path_lt_m': LOW_MOTION_MIN_PATH_M,
            'thresholds_fixed_before_evaluation': True, 'segment_selection_uses_gt': False},
        'timing_scope': '同步GPU核心PF耗时及含传感器读取/诊断/写盘的场景wall耗时；不含离线深度估计与VO生成；模型加载另计',
        'formal_latency_benchmark': False,
        'timing_warning': '可能共载GPU且包含首次kernel开销，不能据此宣称正式实时速度或加速比。',
        'jobs': [{'scene': scene, 'status': 'queued'} for scene in scenes]}
    save_json(output / 'evaluation_summary.json', state)
    plugin = None
    try:
        model_started = time.perf_counter()
        model = load_base_model(config, args.device)
        if args.execution == 'segmented':
            from pooling import SegmentedModel
            model = SegmentedModel(model).eval()
        if args.variant == 'probabilistic':
            from mapper import ProbabilisticDepthMapper
            model.bev_mapper = ProbabilisticDepthMapper(model.bev_mapper, **config['mapper']).to(args.device)
            if args.checkpoint:
                checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
                if checkpoint['base_checkpoint_sha256'] != config['base_checkpoint_sha256']:
                    raise ValueError('Mapper checkpoint uses a different base model')
                if checkpoint.get('config_hash') != state['config_sha256']:
                    raise ValueError('Mapper checkpoint uses a different experiment protocol')
                if json.dumps(checkpoint['mapper_config'], sort_keys=True) != json.dumps(config['mapper'], sort_keys=True):
                    raise ValueError('Mapper checkpoint architecture does not match config')
                model.bev_mapper.load_state_dict(checkpoint['mapper_state'], strict=True)
                state['mapper_training_scope'] = checkpoint.get('training_scope')
                state['mapper_training_epoch'] = checkpoint.get('epoch')
            else:
                state['mapper_training_scope'] = 'untrained_probability_prior_diagnostic'
        elif args.variant == 'mask':
            from geofusion.plugins.depth_pooling import DepthPoolingPlugin
            plugin = DepthPoolingPlugin(model, 'mask')
        model.requires_grad_(False).eval()
        if str(args.device).startswith('cuda'):
            torch.cuda.synchronize()
        state['model_setup_seconds'] = time.perf_counter() - model_started
        state['status'] = 'running'
        save_json(output / 'evaluation_summary.json', state)

        for job in state['jobs']:
            scene = job['scene']
            directory = output / scene
            directory.mkdir()
            job.update(status='running', frame=0)
            save_json(output / 'evaluation_summary.json', state)
            scene_started = time.perf_counter()
            sequence = TartanDriveSequence(str(config['dataset_root']), scene,
                ground_image_resize=sequence_config['ground_image_resize'],
                aerial_image_resize=sequence_config['aerial_image_resize'],
                geo_tiff_path=str(config['map']), augment=False, sample_poses=False)
            truth = sequence.poses[:, 1:4].copy()
            vo_rows = np.atleast_2d(np.genfromtxt(Path(config['dataset_root']) / scene / 'pycuvslam.csv', delimiter=',', skip_header=1))
            if len(vo_rows) != len(sequence) or not np.isfinite(vo_rows[:, 0]).all() or (np.diff(vo_rows[:, 0]) <= 0).any():
                raise ValueError('VO timestamps must match frame count and increase strictly')
            pf = ParticleFilter(model, **parameters)
            pf.observation_model.geo_handler = sequence.geo_handler
            sequence.geo_handler = None
            # 新PF同时重置varEMA/action_buffer/_pose；构造模型或mapper消耗的随机数不能影响对照。
            seed_everything(args.seed)
            sensor_loader = DataLoader(OfficialSensors(sequence), batch_size=1, shuffle=False,
                                       num_workers=0, pin_memory=str(args.device).startswith('cuda'))
            limit = min(len(sequence), args.max_frames or len(sequence))
            predictions, elapsed, wall_elapsed, heading_errors = [], [], [], []
            scheduler = ObservationPolicy(args.policy, config['observation_policy'])
            observation_reasons = {}
            previous_evidence = None
            if str(args.device).startswith('cuda'):
                torch.cuda.reset_peak_memory_stats()
            iterator = iter(sensor_loader)
            with (directory / 'trajectory.csv').open('w', buffering=1) as stream:
                writer = None
                for index in range(limit):
                    frame_started = time.perf_counter()
                    frame = next(iterator)
                    if 'gt_xyr' in frame or any(key.startswith('gt_') for key in frame):
                        raise RuntimeError('Ground truth leaked into inference frame')
                    action = frame['action'][0].numpy()
                    depth = frame['ground_depth'] * args.depth_scale if args.depth_scale != 1. else frame['ground_depth']
                    if str(args.device).startswith('cuda'):
                        torch.cuda.synchronize()
                    core_started = time.perf_counter()
                    if not pf.is_initialized:
                        pf.initialize(truth[0], init_noise_sigma=np.array(parameters['init_noise_sigma']))
                    pf.predict(action)
                    results = {}
                    predicted_positions, predicted_weights = posterior_snapshot(pf.particles)
                    decision = scheduler.decide(index, action, predicted_positions, predicted_weights)
                    observation_reasons[decision['observation_trigger']] = observation_reasons.get(decision['observation_trigger'], 0) + 1
                    if decision['observation_used']:
                        pf.update(frame['ground_image'], depth, frame['info'], results)
                        previous_evidence = {key: float(results[key]) for key in ('alpha','var','var_ema')}
                    # 跳过观测时保留预测权重，不重复施加上帧似然，方差EMA仅在新观测时更新。
                    else:
                        results.update(previous_evidence)
                    positions, weights = posterior_snapshot(pf.particles)
                    ess = float(1. / np.sum(weights ** 2))
                    resampled = pf.resample() if decision['observation_used'] else False
                    pose = pf.pose.copy()
                    if str(args.device).startswith('cuda'):
                        torch.cuda.synchronize()
                    core_seconds = time.perf_counter() - core_started
                    dispersion = posterior_dispersion(positions, weights, pose)
                    error = float(np.linalg.norm(pose[:2] - truth[index, :2]))
                    yaw_error = float(abs((pose[2] - truth[index, 2] + math.pi) % (2 * math.pi) - math.pi))
                    dt = float(vo_rows[index, 0] - vo_rows[index - 1, 0]) if index else None
                    row = {'frame': index, 'timestamp': float(frame['timestamp'][0]),
                        'vo_timestamp': float(vo_rows[index, 0]), 'x': float(pose[0]), 'y': float(pose[1]),
                        'yaw_rad': float(pose[2]), **vo_velocity(action, dt), **dispersion,
                        'ess_before_resample': ess, 'alpha': float(results['alpha']),
                        'var': float(results['var']), 'var_ema': float(results['var_ema']),
                        'resampled': bool(resampled), 'error_m': error, 'yaw_error_rad': yaw_error,
                        'core_seconds': core_seconds, **decision,
                        'visual_evidence_current': decision['observation_used']}
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    elapsed.append(core_seconds)
                    wall_elapsed.append(time.perf_counter() - frame_started)
                    predictions.append(pose)
                    heading_errors.append(yaw_error)
                    # 不保留官方results中的特征张量，避免诊断持有GPU内存。
                    del results
                    if index % 100 == 0 or index + 1 == limit:
                        job.update(frame=index + 1, frames=limit, latest_error_m=error)
                        save_json(output / 'evaluation_summary.json', state)
                        print(f'{args.variant} {args.role} {scene} {index + 1}/{limit} error={error:.3f}m', flush=True)
            with (directory / 'timing.csv').open('x') as timing_stream:
                timing_writer = csv.writer(timing_stream)
                timing_writer.writerow(['frame', 'core_seconds', 'frame_wall_seconds'])
                timing_writer.writerows((i, c, w) for i, (c, w) in enumerate(zip(elapsed, wall_elapsed)))
            metrics, _ = compute_metrics(np.asarray(predictions), truth[:limit])
            metrics.update(observation_policy=args.policy, observation_count=scheduler.calls,
                observation_fraction=scheduler.calls/limit, skipped_observations=limit-scheduler.calls,
                trigger_counts=observation_reasons, unchanged_depth_generation_cost=True)
            metrics.update(motion_coverage(vo_rows[:limit, 0], sequence.actions[:limit], truth[:limit]))
            scene_wall = time.perf_counter() - scene_started
            metrics.update(yaw_p95_deg=float(np.rad2deg(np.quantile(heading_errors, .95))),
                core_mean_seconds=float(np.mean(elapsed)), core_p95_seconds=float(np.quantile(elapsed, .95)),
                core_fps=float(len(elapsed) / sum(elapsed)),
                frame_wall_mean_seconds=float(np.mean(wall_elapsed)), frame_wall_p95_seconds=float(np.quantile(wall_elapsed, .95)),
                scene_wall_seconds=scene_wall, scene_wall_fps=limit / scene_wall,
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if str(args.device).startswith('cuda') else 0,
                evaluated_frames=limit, available_frames=len(sequence), full_scene=limit == len(sequence),
                formal_latency_benchmark=False, excludes_offline_depth_and_vo=True)
            save_json(directory / 'metrics.json', metrics)
            job.update(status='completed', metrics=metrics, trajectory_sha256=sha256(directory / 'trajectory.csv'))
            save_json(output / 'evaluation_summary.json', state)
            del pf, sensor_loader, iterator, sequence
        state.update(status='completed', completed_scenes=len(scenes),
            frames=sum(j['metrics']['frames'] for j in state['jobs']),
            scene_mean_ate_rmse_m=float(np.mean([j['metrics']['ate_rmse_m'] for j in state['jobs']])),
            frame_weighted_ate_rmse_m=float(np.sqrt(sum(j['metrics']['frames'] * j['metrics']['ate_rmse_m'] ** 2 for j in state['jobs']) / sum(j['metrics']['frames'] for j in state['jobs']))))
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        for job in state['jobs']:
            if job['status'] == 'running':
                job.update(status='failed', error=repr(error))
        raise
    finally:
        if plugin is not None:
            plugin.close()
        save_json(output / 'evaluation_summary.json', state)
    print(json.dumps({key: state[key] for key in ['status', 'role', 'variant', 'frames', 'scene_mean_ate_rmse_m']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
