#!/usr/bin/env python3
"""对任意模型保存的轨迹或原 PF 候选缓存执行可选短窗口后处理，结果写入新目录。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from geofusion.evaluation.metrics import compute_metrics
from geofusion.plugins.window_refine import WindowRefinePlugin
from geofusion.plugins.window_refine_io import actions_from_vo, load_actions, load_trajectory, match_timestamps


def file_identity(path):
    """输入本地文件路径，输出绝对路径与内容 SHA256，用于可复查的后处理记录。"""
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def score_trajectory(poses, reference):
    """输入预测和同时间参考，输出现有评测指标；无有效帧的未定义数值用 JSON null 表示。"""
    with warnings.catch_warnings():
        # 现有评分器对全失败轨迹计算空航向均值；保留其覆盖率/失锁统计并规范化空指标。
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        with np.errstate(invalid='ignore'):
            metrics = compute_metrics(poses, reference)[0]
    return {key: None if isinstance(value, float) and not np.isfinite(value) else value
            for key, value in metrics.items()}


def main(argv=None):
    """输入命令行参数，加载预测与运动并保存修正；参考轨迹仅在结果生成后进入独立评分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--record', type=Path, help='Original candidates.npz')
    source.add_argument('--trajectory', type=Path, help='timestamp,x,y,angle/yaw/yaw_rad CSV')
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument('--actions', type=Path, help='timestamp,dx,dy[,dyaw] body increments')
    motion.add_argument('--vo', type=Path, help='Independent timestamp,x,y,z,qx,qy,qz,qw CSV')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/dataset.yaml')
    parser.add_argument('--vo-convention', choices=['official', 'dataset'], default='official')
    parser.add_argument('--enable-window-refine', action='store_true', help='Omit for exact identity control')
    parser.add_argument('--lag', type=int, default=5)
    parser.add_argument('--strength', type=float, default=1.)
    parser.add_argument('--trigger', choices=['either', 'jump', 'valley', 'all'], default='either')
    parser.add_argument('--max-correction', type=float, default=.5)
    parser.add_argument('--mode-centers', action='store_true')
    parser.add_argument('--reference', type=Path, help='Optional scoring-only reference CSV')
    parser.add_argument('--model', default='unspecified', help='Provenance label only; no model is loaded')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.is_relative_to(ROOT / 'outputs/final') or output.exists():
        parser.error('Output must be a fresh project directory outside outputs/final')
    if args.record and (args.actions or args.vo):
        parser.error('--record already contains motion; do not combine with --actions/--vo')
    if args.enable_window_refine and args.trajectory and not (args.actions or args.vo):
        parser.error('Enabled trajectory processing requires --actions or --vo')
    plugin = WindowRefinePlugin(args.enable_window_refine, args.lag, args.strength,
                                args.trigger, args.mode_centers, args.max_correction)
    identities = {'input': file_identity(args.record or args.trajectory)}
    if args.record:
        with np.load(args.record, allow_pickle=False) as archive:
            record = dict(archive)
        timestamps, base = record['timestamps'], record['pf_pose']
        result = plugin.process_record(record)
    else:
        timestamps, base = load_trajectory(args.trajectory)
        actions = None
        if args.enable_window_refine and args.actions:
            identities['actions'] = file_identity(args.actions)
            actions = load_actions(args.actions, timestamps)
        elif args.enable_window_refine and args.vo:
            import yaml
            config = yaml.safe_load(args.config.read_text())
            identities.update(vo=file_identity(args.vo), config=file_identity(args.config))
            actions = actions_from_vo(args.vo, timestamps,
                                      motion_frame=config['dataset']['motion_frame'],
                                      cam_to_robot=config['calibration'].get('cam_to_robot'),
                                      convention=args.vo_convention)
        result = plugin.process(timestamps, base, actions=actions)
    valid = result.diagnostics['valid']
    correction = np.full(len(base), np.nan)
    correction[valid] = np.linalg.norm(result.poses[valid, :2] - base[valid, :2], axis=1)
    report = dict(model=args.model, enabled=plugin.enabled, options=plugin.options,
                  inputs=identities, frames=len(base), valid_frames=int(valid.sum()),
                  particle_support_frames=int(result.diagnostics['particle_support_available'].sum()),
                  jump_frames=int(result.diagnostics['jump'].sum()),
                  valley_frames=int(result.diagnostics['valley'].sum()),
                  changed_frames=int(np.sum(correction > 1e-8)),
                  max_correction_m=float(correction[valid].max()) if valid.any() else None,
                  vo_convention=args.vo_convention if args.vo and plugin.enabled else None,
                  latency_future_frames=args.lag if plugin.enabled else 0,
                  scope='position-only; no model feedback; invalid poses retained; no GT in refinement',
                  evaluation_status='not_requested')
    # 修正接口完全不接受真值；只有在结果已确定后才读取可选参考文件。
    if args.reference:
        reference_times, reference = load_trajectory(args.reference)
        indices = match_timestamps(reference_times, timestamps)
        report['inputs']['reference_scoring_only'] = file_identity(args.reference)
        report.update(baseline=score_trajectory(base, reference[indices]),
                      refined=score_trajectory(result.poses, reference[indices]),
                      evaluation_status='paired_saved_trajectory_evaluation')
    report['implementation'] = {name: file_identity(ROOT / name) for name in (
        'src/geofusion/plugins/window_refine.py', 'src/geofusion/plugins/window_refine_io.py',
        'scripts/postprocess_window_refine.py')}
    output.mkdir(parents=True, exist_ok=False)
    for name, poses in [('original_traj.csv', base), ('refined_traj.csv', result.poses)]:
        np.savetxt(output / name, np.column_stack([timestamps, poses]), delimiter=',',
                   header='timestamp,x,y,angle', comments='', fmt='%.17g')
    keys = ['valid', 'particle_support_available', 'spread', 'support_ratio', 'innovation', 'valley', 'jump']
    np.savetxt(output / 'diagnostics.csv', np.column_stack([
        timestamps, *(result.diagnostics[key] for key in keys), result.gate, correction]),
        delimiter=',', header='timestamp,' + ','.join(keys) + ',gate,correction_m', comments='', fmt='%.17g')
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(output), enabled=plugin.enabled,
                          changed_frames=report['changed_frames'], evaluation_status=report['evaluation_status'])))
    return report


if __name__ == '__main__':
    main()
