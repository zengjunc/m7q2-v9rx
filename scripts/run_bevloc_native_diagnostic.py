#!/usr/bin/env python3
"""输入作者传感器数据，直接调用固定版本官方test_step，明确记录GPS/真值辅助及兼容差异。"""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import MethodType

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'scripts'), str(PROJECT / 'scripts/bevloc'), str(PROJECT / 'src')]
from run_bevloc_author_baseline import (FINAL, CHECKPOINT, MAP, sha, save, utc,
                                      inspect_inputs, claim_gpu)


def restore_method(owner, path, name):
    """输入官方类、源码路径和方法名，从未修改的源码恢复方法，返回函数对象。"""
    tree = ast.parse(path.read_text())
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == owner.__name__)
    function = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == name)
    namespace = vars(sys.modules[owner.__module__]).copy()
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    setattr(owner, name, namespace[name])
    return namespace[name]


def no_log(self, *args, **kwargs):
    """输入Lightning日志参数；独立诊断不连接在线日志服务，无返回值。"""
    return None


def collect_pose(self, traj_num, key, stamp, pose):
    """输入官方导出位姿，保存普通数值副本；不创建ROS消息，不改变任何定位计算。"""
    self.traj_saver.trajs[key][str(traj_num)].append([float(stamp), *np.asarray(pose, dtype=float).tolist()])


def make_batch(model, times, truth, poses, images, depths, start, end):
    """输入同窗传感器、VO和明确授权的参考观测，输出官方批次；不向GroundRobot帧注入GT或伪造IMU。"""
    import torch
    import cv2
    from scipy.spatial.transform import Rotation
    from sensor_math import load_window
    colors, distances, _ = load_window(images[start:end + 1], depths[start:end + 1], model.settings, 'cpu')
    reference = truth[start:end + 1]
    heading = np.pi / 2 - reference[:, 2]
    # 官方数据约定为[N,-E,z,qx,qy,qz,qw]；gps_to_east_north内部取绝对值并交换NE。
    odom = np.column_stack([reference[:, 1], -reference[:, 0], np.zeros((len(reference), 3)),
                            np.sin(-heading / 2), np.cos(-heading / 2)])
    basis = np.diag([1., -1., -1., 1.])
    native = basis @ poses[start:end + 1] @ basis
    motion = np.column_stack([native[:, :3, 3], Rotation.from_matrix(native[:, :3, :3]).as_quat()])
    aerial = []
    size = model.settings['grid_size'][:2]
    for row, angle in zip(reference, heading):
        chip = model.aero_bev.extract_chip_from_en(row[0], row[1], angle, mode='3DoF_Multi', override_size=size)
        if chip is None or chip.shape[:2] != tuple(size):
            raise ValueError('Native aerial chip outside available map; no silent dropping')
        aerial.append(torch.from_numpy(chip.copy()).unsqueeze(0))
    image = cv2.imread(str(images[start]))
    scale = np.array([384 / image.shape[0], 512 / image.shape[1]])
    n = len(reference)
    return dict(traj_num=torch.zeros(n, dtype=torch.int64), gps_odom=torch.from_numpy(odom),
                local_odom=torch.from_numpy(motion), color_img=colors[:, 0], aerial_img=torch.stack(aerial),
                img_scale=torch.from_numpy(np.tile(scale, (n, 1))), depth_img=distances,
                imu=None, imu_ts=None)


def main():
    """输入独立输出目录、场景数及可选真实短段长度，运行原生辅助协议并保存完整证据与窗口指标。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--scenes', type=int, default=1)
    parser.add_argument('--continuous-motion', action='store_true', help='诊断修正连续机体VO因子，保留原生视觉流程')
    parser.add_argument('--correct-map-geometry', action='store_true', help='诊断修正质心xy与旋转图块到地图坐标')
    parser.add_argument('--align-training-intrinsics', action='store_true', help='按原训练流程在构造VO投影器前缩放内参')
    args = parser.parse_args()
    if args.continuous_motion and (args.scenes != 1 or args.limit is None or args.limit > 2048):
        raise ValueError('Corrected motion requires a bounded real-data diagnostic before any all22 run')
    if args.correct_map_geometry and not args.continuous_motion:
        raise ValueError('Geometry correction must use the already validated continuous VO interface')
    if args.align_training_intrinsics and not args.continuous_motion:
        raise ValueError('Intrinsic diagnosis must use the validated continuous VO interface')
    if args.output.exists():
        raise FileExistsError('Use a new independent output directory')
    args.output.mkdir(parents=True)
    state = dict(status='starting', pid=os.getpid(), started_utc=utc(), scenes=[],
                 scope='official_test_step_reference_assisted_public_checkpoint_diagnostic_NOT_retrained_paper_baseline')
    if args.continuous_motion:
        state['scope'] = 'official_visual_modules_reference_assisted_with_corrected_continuous_body_VO_DIAGNOSTIC'
    if args.correct_map_geometry:
        state['scope'] = 'official_visual_modules_reference_assisted_with_corrected_VO_and_map_geometry_DIAGNOSTIC'
    if args.align_training_intrinsics:
        state['scope'] += '_training_intrinsics_alignment'
    save(args.output / 'state.json', state)
    try:
        torch, gpu, reservation = claim_gpu(args.output)
        torch.set_num_threads(4)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        from runtime import prepare_runtime
        from sensor_math import body_poses, window_ends
        from geofusion.evaluation.metrics import compute_metrics
        model_class = prepare_runtime([.3, .3, .05])
        context = None
        if args.continuous_motion:
            from continuous_motion import install_continuous_motion
            context = install_continuous_motion()
        import aeromatch.models.bev_loc as official
        from aeromatch.utils.aerial_processing import AeroBEVNetWrapper
        from aeromatch.eval.eval_utils import MetricCalculator
        MetricCalculator.process_pose = collect_pose
        restore_method(AeroBEVNetWrapper, PROJECT / 'external/BEVLoc/aeromatch/utils/aerial_processing.py', 'divide_fine_map_grid')
        # 原测试仅用imu_ts导出时间戳；直接使用真实图像时间，IMU字段保持None。
        source_path = PROJECT / 'external/BEVLoc/aeromatch/models/bev_loc.py'
        tree = ast.parse(source_path.read_text())
        cls = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == 'BEVLoc')
        node = next(item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == 'test_step')
        source = ast.unparse(node)
        source = source.replace('imu_ts[-1, -1].detach().cpu().numpy()', 'self.sensor_timestamp')
        source = source.replace('odom[0, 3:7]', 'odom[0, 3:7].detach().cpu()')
        # 当前CPU GTSAM接口要求标量；GPS转换的数学值不变。
        source = source.replace('np.array([northing, easting])', 'np.array([float(np.asarray(northing).item()), float(np.asarray(easting).item())])')
        if args.align_training_intrinsics:
            before = "self.odom_wrapper = LocalOdomWrapper(self.cam_calib['K'])"
            after = "self.odom_wrapper = LocalOdomWrapper(crop_scale_intrinsics(deepcopy(np.array(self.settings['sensor']['K'])), torch.mean(img_scale, 0).cpu().numpy()))"
            if source.count(before) != 1:
                raise RuntimeError('Unexpected official intrinsic construction; refuse unreviewed patch')
            source = source.replace(before, after)
        if args.correct_map_geometry:
            replacements = {
                'match_loc_map = T[:2, :2] @ pix_est_loc * self.aero_bev.coord_tform.resolution[0]':
                    'match_loc_map = np.diag(self.aero_bev.coord_tform.resolution) @ T[:2, :2] @ np.array([dx, dy])',
                'rot_match_loc = (np.linalg.inv(T) @ best_match_homog)[:2]':
                    'rot_match_loc = T[:2, :2] @ np.array([dx, dy])',
            }
            for before, after in replacements.items():
                if source.count(before) != 1:
                    raise RuntimeError('Unexpected official map formula; refusing unreviewed patch')
                source = source.replace(before, after)
            from aeromatch.matching.matcher import Matcher
            original_fine = Matcher.match_fine

            def fine_xy(self, *values, **options):
                """输入官方细匹配参数，保留网络结果，仅将连通域分支的yx误交换恢复为xy。"""
                positive, component, best, probability = original_fine(self, *values, **options)
                if np.any(component):
                    best = best[::-1].copy()
                return positive, component, best, probability

            Matcher.match_fine = fine_xy
        namespace = vars(official).copy()
        exec(compile(source, str(args.output / 'test_step_compat.py'), 'exec'), namespace)
        model_class.test_step = namespace['test_step']
        (args.output / 'test_step_compat.py').write_text(source + '\n')
        manifest_path = FINAL / 'inputs/dataset_manifest.json'
        if sha(manifest_path) != '3e638c9f64938ace0dfbd57794083f06beeb6a94be622ecd3224f1ecfc1a28dc':
            raise ValueError('Frozen shared input manifest changed')
        if sha(CHECKPOINT) != '5d944dd8a02a6ef4c75d5c3279277bf1fc2c7e131cb6491dede08dfd4b84561f':
            raise ValueError('Public checkpoint changed')
        if sha(MAP) != '12620a9f92aaba1e19b899972a9c283ff28afb4ddf21d333dfe065f9b9ba0381':
            raise ValueError('Author map changed')
        manifest = json.loads(manifest_path.read_text())
        inputs = {row['sequence_id']: row for row in manifest['sequences']}
        order = [job['sequence'] for job in json.loads((FINAL / 'results/batch_state.json').read_text())['jobs']][:args.scenes]
        settings = json.loads((PROJECT / 'assets/bevloc/settings.json').read_text())
        settings.update(map_file=str(MAP), vrt_file=str(MAP), out_path=str(args.output), checkpoint_out_path=str(args.output))
        protocol = dict(official_repository='https://github.com/rpl-cmu/bevloc',
                        source_sha='1aabed143321f9f204f8bdc027440328490ceb02', gpu=gpu,
                        checkpoint_sha256=sha(CHECKPOINT), checkpoint_hyper_parameters=None,
                        checkpoint_retrained_on_pf_split=False, settings=settings,
                        reference_access='GT-derived GPS crop prior every fifth window; GT yaw every window; original reference error gate',
                        gate_units='official process_frame_error returns pixels; threshold=300px (90m at 0.3m/px), NOT 300m',
                        compatibility=['CPU scalar conversion for GTSAM', 'RGB-D/VO file format adapter',
                                       'image timestamp replaces unused IMU export clock; IMU=None',
                                       'numeric pose export replaces unavailable ROS messages',
                                       'headless visualization lifecycle; offline strict checkpoint construction',
                                       'per-scene fresh model/factor graphs'],
                        preserved=['official test_step matching/GT reset/error gate/uncertainty/graph optimization',
                                   'official LocalOdomWrapper, camera basis, projection ordering and intrinsic behavior',
                                   'official full-map warp/crop and candidate grid; no v1 centroid/covariance corrections'],
                        warning='Public-checkpoint code-faithfulness diagnostic; not complete strict numerical paper reproduction')
        save(args.output / 'protocol.json', protocol)
        if context is not None:
            protocol['motion_correction'] = 'Compose all local body SE2 VO increments since previous window, including boundary; FLU->FRD conversion before original Between factor'
            protocol['warning'] = 'Motion-interface correction diagnostic, NOT unchanged official test_step or completed paper reproduction'
            save(args.output / 'protocol.json', protocol)
        if args.align_training_intrinsics:
            protocol['intrinsic_alignment'] = 'Official training constructs LocalOdomWrapper after image-scale intrinsic correction; official test constructs it before correction. This diagnostic aligns test projection with training.'
            protocol['warning'] = 'Controlled training-input alignment diagnostic, not unchanged official code or completed paper reproduction'
            save(args.output / 'protocol.json', protocol)
        if args.correct_map_geometry:
            protocol['map_geometry_correction'] = 'Centroid xy; signed map scale times image rotation; forward pixel rotation for reference error; original covariance/noise and gate thresholds unchanged'
            protocol['warning'] = 'Controlled VO plus map-geometry correction diagnostic; NOT unchanged official code or completed paper reproduction'
            save(args.output / 'protocol.json', protocol)
        (args.output / 'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
        for source in [PROJECT / 'scripts/run_bevloc_author_baseline.py',
                       PROJECT / 'scripts/bevloc/runtime.py', PROJECT / 'scripts/bevloc/sensor_math.py',
                       PROJECT / 'scripts/bevloc/continuous_motion.py']:
            snapshot = args.output / 'source_snapshot' / source.relative_to(PROJECT)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(source.read_bytes())
        model = None
        for scene in order:
            if model is not None:
                del model
                torch.cuda.empty_cache()
            model = model_class.load_from_checkpoint(str(CHECKPOINT), tartan_drive_settings=settings,
                       strict=True, weights_only=False, map_location='cpu').to('cuda').eval()
            model.log = MethodType(no_log, model)
            model.eval_type = 'closed_loop'
            times, truth, motion, images, depths = inspect_inputs(scene, inputs[scene], Path(manifest['root']), args.limit)
            poses = body_poses(motion, True)
            from sensor_math import planar_actions, accumulated_motion
            actions = planar_actions(poses) if context is not None else None
            east, north = model.aero_bev.gps_to_east_north(np.array([truth[0, 1], -truth[0, 0]]))
            np.testing.assert_allclose([np.asarray(east).item(), np.asarray(north).item()], truth[0, :2], rtol=0, atol=1e-6)
            target = args.output / scene
            target.mkdir()
            ends = window_ends(len(times), 8)
            job = dict(sequence=scene, status='running', completed_windows=0, total_windows=len(ends))
            state['scenes'].append(job)
            state.update(status='running', gpu=gpu)
            rows, diagnostics = [], []
            previous_end = 0
            with torch.inference_mode():
                for index, end in enumerate(ends):
                    start = int(end) // 8 * 8
                    batch = make_batch(model, times, truth, poses, images, depths, start, int(end))
                    model.sensor_timestamp = float(times[end])
                    if context is not None:
                        context['action'] = accumulated_motion(actions, previous_end, int(end))
                    model.test_step(batch, index)
                    previous_end = int(end)
                    stored = model.metric_calc.traj_saver.trajs['BEVLoc']['0']
                    graph = model.bevloc_factor_graph
                    optimized = graph.opt_values.atPose2(graph.latest_pose_key) if hasattr(graph, 'opt_values') and graph.opt_values.exists(graph.latest_pose_key) else None
                    if optimized is None:
                        # 官方无概率时不优化/不导出；单独记录完整覆盖的VO回退，不把缺帧排除出评分。
                        optimized = graph.values.atPose2(graph.latest_pose_key)
                    yaw = np.pi / 2 - optimized.theta()
                    rows.append([times[end], optimized.y(), optimized.x(), np.arctan2(np.sin(yaw), np.cos(yaw))])
                    diagnostics.append(dict(frame=int(end), native_pose_exported=len(stored),
                                            reference_crop_reset=index % 5 == 0, reference_yaw=True,
                                            last_match_error_px=model.metric_calc.errors[-1] if model.metric_calc.errors else None))
                    np.savetxt(target / 'trajectory_window.csv', rows, delimiter=',', header='timestamp,x,y,angle', comments='')
                    save(target / 'window_status.json', diagnostics)
                    job['completed_windows'] = index + 1
                    state['updated_utc'] = utc()
                    save(args.output / 'state.json', state)
                    print(json.dumps(dict(scene=scene, window=index + 1, windows=len(ends))), flush=True)
            metrics, _ = compute_metrics(np.asarray(rows)[:, 1:4], truth[ends])
            if args.limit is None:
                digest = hashlib.sha256()
                for path in depths:
                    digest.update(path.name.encode() + bytes.fromhex(sha(path)))
                if digest.hexdigest() != inputs[scene]['depth_ordered_sha256']:
                    raise ValueError('Full ordered depth digest differs from final BEV baseline')
            pf = np.atleast_2d(np.loadtxt(FINAL / 'results' / scene / 'pf_traj.csv', delimiter=',', skiprows=1))[:len(times)]
            np.testing.assert_allclose(pf[:, 0], times, rtol=0, atol=1e-6)
            pf_metrics, _ = compute_metrics(pf[ends, 1:4], truth[ends])
            save(target / 'metrics.json', dict(window=metrics, coverage=1., frames=len(times), windows=len(ends),
                                             reference_assisted=True, official_native_exports=len(stored),
                                             pf_same_window=pf_metrics))
            job.update(status='completed', window_ate_m=metrics['ate_rmse_m'],
                       pf_same_window_ate_m=pf_metrics['ate_rmse_m'], frames=len(times))
            completed = [item for item in state['scenes'] if item['status'] == 'completed']
            fields = ['sequence', 'frames', 'window_ate_m', 'pf_same_window_ate_m']
            with (args.output / 'scene_metrics.csv').open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows({key: item[key] for key in fields} for item in completed)
            save(args.output / 'state.json', state)
        state.update(status='completed', finished_utc=utc())
        save(args.output / 'state.json', state)
        save(args.output / 'evaluation_summary.json', dict(completed=len(state['scenes']),
             full_test_complete=args.limit is None and len(state['scenes']) == 22,
             window_ate_m_scene_mean=float(np.mean([item['window_ate_m'] for item in state['scenes']])),
             reference_assisted=True, retrained_on_pf_split=False, scope=state['scope']))
    except BaseException as error:
        state.update(status='failed', error=repr(error), finished_utc=utc())
        save(args.output / 'state.json', state)
        raise


if __name__ == '__main__':
    main()
