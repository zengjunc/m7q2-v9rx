#!/usr/bin/env python3
"""Loc²发布适配层：重建冻结参考先验，复用原匹配/深度模块和指标，无历史输出依赖。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments/loc2_depth_modules_v1'),
               str(ROOT / 'experiments/loc2_deterministic_v1')]
import numpy as np
import torch
from geofusion.models.loc2_independent_depth import IndependentLoc2DepthAdapter as Loc2DepthAdapter
from evaluate import summarize
from geofusion.data.dataset import TartanDrive2Dataset
from geofusion.evaluation.metrics import load_labels
from geofusion.filtering.roi_manager import ROIManager
from geofusion.geometry.se2 import wrap_angle
from geofusion.plugins.stereo_quality import StereoQualityProvider
from geofusion.utils.gpu_budget import configure_gpu_budget
from evaluate_release import sha


def save(path, value):
    """输入JSON文件路径和状态对象，保存状态，保留非有限数值检查。"""
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    """输入发布运行计划，按冻结先验和模型生成逐帧预测、指标、数据摘要及实际数值配置。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    meta = json.loads((ROOT / 'reproduction/release_evaluation.json').read_text())
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError('必须使用 evaluate_release.py 的严格确定性封装')
    for relative, digest in meta['loc2_source_sha256'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f'冻结Loc²源文件改变：{relative}')
    configure_gpu_budget(plan['gpu'], plan['gpu_memory_gib'])
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    output = Path(plan['output'])
    output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / 'reproduction/loc2_data_config.json').read_text())
    cfg['dataset'].update(root=plan['dataset_root'], aerial_map=plan['map'])
    manifest = json.loads((ROOT / 'reproduction/loc2_manifest.json').read_text())
    manifest['root'] = plan['dataset_root']
    manifest_path = output / 'dataset_manifest.json'
    save(manifest_path, manifest)
    manifest_rows = {row['sequence_id']: row for row in manifest['sequences']}
    state = dict(status='initializing', frames_completed=0, scenes_completed=0,
                 scene_order=plan['scene_order'], reference_assisted=True,
                 protocol='frozen_simulated_coarse_position_prior_not_free_running', depth_mode=plan['depth_mode'])
    save(output / 'state.json', state)
    try:
        adapter = Loc2DepthAdapter(plan['checkpoint'], plan['dino_checkpoint'], 'cuda', seed=42,
            pose_solver='rigid', match_selection='probabilistic', depth_mode=plan['depth_mode'])
        adapter.extractor.eval(); adapter.matcher.eval()
        quality = StereoQualityProvider(plan['stereo_cache_root'], plan['stereo_conflict_weight']) if plan['depth_mode'] in ['stereo', 'stereo-only'] else None
        geometry = dict(ground_hw=list(adapter.ground_hw), aerial_hw=list(adapter.aerial_hw),
                        roi_size_px=adapter.roi_size_px, max_depth_m=adapter.max_depth_m)
        if geometry != meta['loc2_geometry'] or adapter.input_normalization != meta['loc2_normalization']:
            raise ValueError('权重训练输入几何或归一化与冻结评测不一致')
        from DINO_modules.layers.attention import XFORMERS_AVAILABLE
        actual = dict(profile='strict_loc2_dino_fp16_matcher_fp32_v1',
            backbone_dtype=str(next(adapter.extractor.parameters()).dtype),
            matcher_dtype=str(next(adapter.matcher.parameters()).dtype), xformers_available=XFORMERS_AVAILABLE,
            deterministic_algorithms=True, tf32=False, pose_solver='official_weighted_rigid_cuda_fp32',
            matching='probabilistic1024_per_frame_generator_seed42', batch_size=1, geometry=geometry,
            depth_mode=plan['depth_mode'], quality_rule=quality.rule if quality else None)
        if actual['backbone_dtype'] != 'torch.float16' or actual['matcher_dtype'] != 'torch.float32':
            raise ValueError('Loc²实际运算精度与冻结协议不一致')
        save(output / 'actual_runtime.json', actual)
        # 使用所有22条的原帧数消耗独立的NumPy生成器，单场景运行也得到相同参考先验。
        generator = np.random.default_rng(42)
        offsets = {scene: generator.uniform(-20., 20., (meta['frame_counts'][scene], 2))
                   for scene in meta['scene_order']}
        manager = ROIManager(plan['map'])
        all_rows = []; metrics = []
        for scene in plan['scene_order']:
            directory = output / scene
            directory.mkdir()
            dataset = TartanDrive2Dataset(cfg, scene, manifest_path, require_motion=False)
            timestamps, truth = load_labels(plan['dataset_root'], scene)
            if len(dataset) != meta['frame_counts'][scene] or len(truth) != len(dataset) or not np.allclose(timestamps, dataset.timestamps, atol=1e-5, rtol=0):
                raise ValueError(f'帧数或时间戳与冻结数据不同：{scene}')
            for filename, field in [('odom.csv', 'gt_sha256'), ('timestamps.txt', 'timestamps_sha256')]:
                if sha(Path(plan['dataset_root']) / scene / filename) != manifest_rows[scene][field]:
                    raise ValueError(f'GT或时间戳摘要不同：{scene}/{filename}')
            prior = truth[:, :2] + offsets[scene]
            prior_path = directory / 'priors.npy'
            np.save(prior_path, prior, allow_pickle=False)
            if sha(prior_path) != meta['prior_sha256'][scene]:
                raise ValueError(f'再生先验与冻结版本不同：{scene}')
            count = min(plan['max_frames'], len(dataset)) if plan['max_frames'] else len(dataset)
            rows = []; rgb_digest = hashlib.sha256(); depth_digest = hashlib.sha256()
            with (directory / 'trajectory.csv').open('x') as stream, (directory / 'timing.csv').open('x') as timer:
                writer = None
                timing = csv.writer(timer); timing.writerow(['frame', 'core_seconds'])
                for index in range(count):
                    for path, digest in [(dataset.rgb_paths[index], rgb_digest), (dataset.depth_paths[index], depth_digest)]:
                        digest.update(path.name.encode() + bytes.fromhex(sha(path)))
                    frame = dataset[index]
                    roi = manager.crop(prior[index], size=adapter.roi_size_px, out_size=adapter.aerial_hw[0],
                                       roi_id='frozen_simulated_coarse_position_prior')
                    torch.cuda.synchronize(); started = time.perf_counter()
                    weights = quality.quality(dataset.depth_paths[index], adapter.ground_hw) if quality else None
                    result = adapter(frame, roi, max_matches=1024, depth_quality=weights)
                    torch.cuda.synchronize(); elapsed = time.perf_counter() - started
                    pose = result['estimated_pose']; valid = pose is not None
                    if valid and not np.isfinite(pose).all():
                        raise ValueError('非有限定位结果')
                    error = float(np.linalg.norm(pose[:2] - truth[index, :2])) if valid else None
                    yaw = float(abs(np.rad2deg(wrap_angle(pose[2] - truth[index, 2])))) if valid else None
                    correspondence = hashlib.sha256()
                    for key in ['ground_points_2d', 'aerial_points_utm', 'match_confidence']:
                        correspondence.update(np.ascontiguousarray(result[key]).tobytes())
                    row = dict(frame=index, frame_id=frame.frame_id, timestamp=frame.timestamp,
                        prior_x=float(prior[index, 0]), prior_y=float(prior[index, 1]),
                        x=float(pose[0]) if valid else None, y=float(pose[1]) if valid else None,
                        yaw_rad=float(pose[2]) if valid else None, valid=valid, error_m=error, yaw_error_deg=yaw,
                        correct_5m15deg=bool(valid and error <= 5 and yaw <= 15),
                        prior_error_m=float(np.linalg.norm(prior[index] - truth[index, :2])),
                        estimated_scale=result['estimated_scale'], matches=len(result['match_confidence']),
                        correspondence_sha256=correspondence.hexdigest())
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row); timing.writerow([index, elapsed]); rows.append(row)
                    if (index + 1) % 8 == 0 or index + 1 == count:
                        stream.flush(); timer.flush()
                        state.update(status='running', sequence=scene, frame=index + 1, scene_frames=count,
                                     frames_completed=len(all_rows) + len(rows))
                        save(output / 'state.json', state)
                if count == len(dataset) and depth_digest.hexdigest() != manifest_rows[scene]['ordered_depth_sha256']:
                    raise ValueError(f'全轨迹深度内容与冻结清单不同：{scene}')
            result = summarize(rows)
            result.update(sequence=scene, rgb_sha256=rgb_digest.hexdigest(), depth_sha256=depth_digest.hexdigest(),
                          prior_sha256=sha(prior_path), depth_module_mode=plan['depth_mode'])
            save(directory / 'metrics.json', result); metrics.append(result); all_rows.extend(rows)
            state.update(scenes_completed=len(metrics)); save(output / 'state.json', state)
        summary = summarize(all_rows)
        summary.update(scenes=len(metrics), checkpoint_sha256=plan['checkpoint_sha256'], metrics=metrics,
            scene_mean_position_rmse_m=float(np.mean([row['position_rmse_m'] for row in metrics]))
                if all(row['position_rmse_m'] is not None for row in metrics) else None)
        save(output / 'summary.json', summary)
        state.update(status='completed', frames_completed=len(all_rows)); save(output / 'state.json', state)
    except BaseException as error:
        state.update(status='failed', error=repr(error)); save(output / 'state.json', state)
        raise


if __name__ == '__main__':
    main()
