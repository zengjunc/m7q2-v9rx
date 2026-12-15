#!/usr/bin/env python3
"""固定作者输入的BEVLoc连续定位适配测评；模型仅接收传感器、VO及首帧先验。"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'scripts/bevloc'), str(PROJECT / 'src')]
FINAL = PROJECT / 'outputs/final/bev_author_defaults_v1'
CHECKPOINT = PROJECT / 'assets/bevloc/bevloc-b8.ckpt'
MAP = Path('/data/panzhaorui/TartanDrive2/gascola_official_google_EPSG32617_0p3m_082725.tiff')


def sha(path):
    """输入文件路径，输出流式SHA256。"""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    """输入路径和对象，原子输出JSON状态。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def utc():
    """无输入，输出UTC时间。"""
    return datetime.now(timezone.utc).isoformat()


def propagate_before_visual_update(current, actions, previous, end):
    """输入上一窗口末位姿和独立VO，输出当前视觉更新前的因果中间帧；不接收未来校正。"""
    from sensor_math import compose
    rows = []
    carry = np.asarray(current).copy()
    for frame in range(previous + 1, end):
        carry = compose(carry, actions[frame])
        rows.append(carry.copy())
    return np.asarray(rows).reshape(-1, 3)


def inspect_inputs(scene, row, dataset, limit):
    """输入冻结场景记录及可选短段长度，校验源身份并输出完整标签与传感器路径。"""
    directory = dataset / scene
    for filename, field in [('pycuvslam.csv', 'published_vo_sha256'), ('odom.csv', 'gt_sha256'),
                             ('timestamps.txt', 'timestamps_sha256')]:
        if sha(directory / filename) != row[field]:
            raise ValueError(f'Frozen input mismatch: {scene}/{filename}')
    times = np.loadtxt(directory / 'timestamps.txt').reshape(-1)
    truth = np.atleast_2d(np.loadtxt(directory / 'odom.csv', delimiter=',', skiprows=1))
    motion = np.atleast_2d(np.loadtxt(directory / 'pycuvslam.csv', delimiter=',', skiprows=1))
    n = row['frames']
    if len(times) != n or truth.shape != (n, 4) or motion.shape != (n, 8):
        raise ValueError('Frozen frame count mismatch')
    if not np.allclose(times, truth[:, 0], rtol=0, atol=1e-6) or not np.allclose(times, motion[:, 0], rtol=0, atol=1e-6):
        raise ValueError('Unsynchronized sensor/VO/GT timestamps')
    images = sorted((directory / 'color').glob('*.png'))
    depths = sorted((directory / 'depth').glob('*.png'))
    expected = [f'{i:06d}.png' for i in range(n)]
    if [p.name for p in images] != expected or [p.name for p in depths] != expected:
        raise ValueError('Incomplete RGB-D frame coverage')
    count = min(n, limit) if limit else n
    return times[:count], truth[:count, 1:4], motion[:count], images[:count], depths[:count]


def claim_gpu(output):
    """输入输出目录，选择GPU0/1/3空卡或内存充足的本项目深度卡，限制本进程最多12GiB。"""
    while True:
        mapping = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
        busy = {}
        for line in apps.splitlines():
            uuid, pid = [part.strip() for part in line.split(',')]
            busy.setdefault(uuid, []).append(pid)
        for line in mapping.splitlines():
            index, uuid, free = [part.strip() for part in line.split(',')]
            if index not in ['0', '1', '3'] or float(free) < 14336:
                continue
            own_depth = True
            for pid in busy.get(uuid, []):
                try:
                    command = Path('/proc', pid, 'cmdline').read_bytes().decode().replace('\0', ' ')
                except FileNotFoundError:
                    continue
                own_depth &= str(PROJECT / 'scripts/author_depth_launcher.py') in command
            if not own_depth:
                continue
            os.environ['CUDA_VISIBLE_DEVICES'] = index
            import torch
            torch.cuda.set_per_process_memory_fraction(0.5)
            reservation = torch.empty(1, device='cuda')
            return torch, index, reservation
        save(output / 'resource_wait.json', {'status': 'waiting_for_gpu', 'updated_utc': utc()})
        time.sleep(15)


def infer(model, times, motion, images, depths, initial, output, update):
    """输入传感器、独立VO和唯一首帧先验，输出因果逐帧轨迹及8帧窗口末端，不接收GT轨迹。"""
    import cv2
    import torch
    from native import NativeGraph
    from sensor_math import (body_poses, planar_actions, accumulated_motion, compose,
                             window_ends, load_window, camera_projection_matrices, ProjectionFrame)
    from geometry import map_offset, match_uncertainty
    poses = body_poses(motion, True)
    actions = planar_actions(poses)
    graph = NativeGraph(initial)
    aero = model.aero_bev
    current = initial.copy()
    prediction = np.full((len(times), 3), np.nan)
    prediction[0] = current
    previous = 0
    ends = window_ends(len(times), 8)
    states = []
    started = time.monotonic()
    with torch.inference_mode():
        for window, end in enumerate(ends):
            end = int(end)
            start = end // 8 * 8
            prediction[previous + 1:end] = propagate_before_visual_update(current, actions, previous, end)
            prior = graph.predict(accumulated_motion(actions, previous, end))
            heading = float(np.pi / 2 - prior[2])
            aero.set_prior_loc_east_north(prior[:2])
            aero.set_prior_yaw(heading)
            color, depth, intrinsic = load_window(images[start:end + 1], depths[start:end + 1], model.settings, 'cuda')
            inverse_k, extrinsic, relative = camera_projection_matrices(poses[start:end + 1], intrinsic)
            frames = [ProjectionFrame(inverse_k, extrinsic, transform) for transform in relative]
            ground = model.bev_net(color, depth, frames)
            chips, locations, _ = aero.divide_fine_map_grid(None, model.settings['grid_size'], model.settings['training']['map_padding'])
            accepted = False
            reason = 'insufficient_valid_map'
            if chips is not None:
                embedding = aero.aero_net_coarse(chips)
                coarse_valid = aero.last_valid.copy()
                good = []
                for x, y in locations.cpu().numpy().astype(int):
                    patch = coarse_valid[y - 16:y + 16, x - 16:x + 16]
                    good.append(patch.shape == (32, 32) and patch.mean() >= 0.95)
                good = np.asarray(good)
                if good.sum() >= 10:
                    coarse, _ = model.matcher.match_coarse(ground, embedding[torch.tensor(good, device=embedding.device)], locations[torch.tensor(good)])
                    local = aero.extract_chip_from_en(*prior[:2], heading, mode='3DoF_Multi')
                    local_valid = aero.last_valid.copy()
                    _, component, best, probability = model.matcher.match_fine(heading, ground, aero.aero_net_fine, coarse, local, None)
                    if np.any(component):
                        best = best[::-1]
                    support = cv2.erode(local_valid.astype(np.uint8), np.ones((32, 32), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                    bx, by = np.rint(best).astype(int)
                    if np.isfinite(probability).all() and probability.sum() > 0 and 0 <= bx < 384 and 0 <= by < 384 and support[by, bx]:
                        probability = probability * support
                        if probability.sum() > 0:
                            probability /= probability.sum()
                            offset, _ = map_offset(best, local.shape, heading, aero.coord_tform.resolution)
                            _, sigma, legacy = match_uncertainty(best, probability, heading, aero.coord_tform.resolution)
                            accepted = bool(np.isfinite(sigma).all() and (legacy < 1000).all())
                            reason = 'map_factor' if accepted else 'dispersion_gate'
                            if accepted:
                                graph.add_match(prior[:2] + offset, prior[2], sigma)
                    else:
                        reason = 'invalid_or_empty_match'
            current = graph.optimize()
            prediction[end] = current
            states.append({'frame': end, 'map_match_accepted': accepted, 'reason': reason})
            previous = end
            if window % 20 == 0 or end == len(times) - 1:
                update(end + 1, len(times))
                print(json.dumps({'frame': end + 1, 'total': len(times), 'map_match': accepted, 'reason': reason}), flush=True)
    if not np.isfinite(prediction).all():
        raise ValueError('Causal full-frame prediction coverage incomplete')
    np.savetxt(output / 'trajectory_full_causal.csv', np.column_stack([times, prediction]), delimiter=',', header='timestamp,x,y,angle', comments='')
    np.savetxt(output / 'trajectory_window.csv', np.column_stack([times[ends], prediction[ends]]), delimiter=',', header='timestamp,x,y,angle', comments='')
    save(output / 'window_status.json', states)
    return prediction, ends, time.monotonic() - started


def summarize(output, jobs):
    """输入22条任务状态，输出逐场景对照表；完整集合才计算总体均值。"""
    done = [job for job in jobs if job['status'] == 'completed']
    fields = ['sequence', 'frames', 'bevloc_full_causal_ate_m', 'pf_full_ate_m', 'bevloc_window_ate_m', 'pf_window_ate_m']
    with (output / 'scene_metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for job in done:
            writer.writerow({field: job[field] for field in fields})
    complete = len(done) == len(jobs)
    result = {'completed': len(done), 'expected': len(jobs), 'selected_batch_complete': complete,
              'full_test_complete': complete and len(jobs) == 22,
              'scope': 'BEVLoc common-input causal adaptation; not original reference-assisted test_step',
              'full_frame_definition': 'VO propagation before current window visual update; no future interpolation'}
    if complete:
        for field in fields[2:]:
            result[field + '_scene_mean'] = float(np.mean([job[field] for job in done]))
    save(output / 'evaluation_summary.json', result)


def main():
    """输入独立输出目录和可选短段，核对冻结输入后运行官方网络并独立评分。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--first-scene', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new BEVLoc output; final BEV baseline is immutable')
    args.output.mkdir(parents=True)
    final = yaml.safe_load((PROJECT / 'configs/final_bev_baseline.yaml').read_text())
    manifest_path = Path(final['input_manifest'])
    if sha(manifest_path) != final['input_manifest_sha256']:
        raise ValueError('Final input manifest changed')
    manifest = json.loads(manifest_path.read_text())
    if sha(CHECKPOINT) != '5d944dd8a02a6ef4c75d5c3279277bf1fc2c7e131cb6491dede08dfd4b84561f':
        raise ValueError('BEVLoc checkpoint checksum mismatch')
    if sha(MAP) != '12620a9f92aaba1e19b899972a9c283ff28afb4ddf21d333dfe065f9b9ba0381':
        raise ValueError('Final author map changed')
    order = [job['sequence'] for job in json.loads((FINAL / 'results/batch_state.json').read_text())['jobs']]
    if args.first_scene:
        order = order[:1]
    inputs = {row['sequence_id']: row for row in manifest['sequences']}
    jobs = [{'sequence': scene, 'status': 'queued'} for scene in order]
    state = {'status': 'waiting_for_gpu', 'pid': os.getpid(), 'seed': 42, 'jobs': jobs,
             'scope': 'all22' if not args.limit and len(jobs) == 22 else 'real_smoke_or_subset', 'input_manifest_sha256': sha(manifest_path),
             'started_utc': utc(), 'checkpoint_sha256': sha(CHECKPOINT),
             'source_sha256': {str(p.relative_to(PROJECT)): sha(p) for p in
                 [Path(__file__).resolve(), *sorted((PROJECT / 'scripts/bevloc').glob('*.py'))]}}
    save(args.output / 'batch_state.json', state)
    torch, gpu, reservation = claim_gpu(args.output)
    state.update(status='running', gpu=gpu, gpu_memory_fraction=0.5)
    torch.set_num_threads(4)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    from runtime import prepare_runtime
    from native import install_crop
    from osgeo import gdal
    from geofusion.evaluation.metrics import compute_metrics
    model_class = prepare_runtime(final['run_parameters']['init_noise_sigma'])
    settings = json.loads((PROJECT / 'assets/bevloc/settings.json').read_text())
    settings.update(map_file=str(MAP), vrt_file=str(MAP), out_path=str(args.output), checkpoint_out_path=str(args.output), headless=True)
    model = model_class.load_from_checkpoint(str(CHECKPOINT), tartan_drive_settings=settings, strict=True, weights_only=False, map_location='cpu').to('cuda').eval()
    map_dataset = gdal.Open(str(MAP))
    valid = map_dataset.GetRasterBand(1).GetMaskBand().ReadAsArray() > 0
    install_crop(model.aero_bev, valid, 0.3)
    save(args.output / 'model_protocol.json', {'official_repository': 'https://github.com/rpl-cmu/bevloc',
         'official_sha': '1aabed143321f9f204f8bdc027440328490ceb02', 'strict_load': True,
         'state_entries': len(model.state_dict()), 'settings': settings, 'window': 8,
         'initial_sigma': final['run_parameters']['init_noise_sigma'],
         'reference_access': 'initial_pose_only; evaluation held outside infer',
         'adaptations': ['shared author RGB-D/VO/map', 'FRD camera projection and ENU/native NE conversion',
             'masked fixed-size map sampling', 'centroid xy and metric covariance correction',
             'no GT crop resets or heading/error gates', 'causal VO propagation between eight-frame visual updates']})
    try:
        for job in jobs:
            scene = job['sequence']
            row = inputs[scene]
            times, truth, motion, images, depths = inspect_inputs(scene, row, Path(manifest['root']), args.limit)
            destination = args.output / scene
            destination.mkdir()
            job.update(status='running', frame=0, total_frames=len(times))

            def update(frame, total):
                """输入当前处理帧和总帧，输出无GT误差字段的实时推理进度。"""
                job.update(frame=frame, total_frames=total)
                state['updated_utc'] = utc()
                save(args.output / 'batch_state.json', state)

            prediction, ends, elapsed = infer(model, times, motion, images, depths, truth[0].copy(), destination, update)
            if not args.limit:
                ordered = hashlib.sha256()
                for path in depths:
                    ordered.update(path.name.encode() + bytes.fromhex(sha(path)))
                if ordered.hexdigest() != row['depth_ordered_sha256']:
                    raise ValueError('Full ordered depth digest differs from final BEV baseline')
            full, _ = compute_metrics(prediction, truth)
            window, _ = compute_metrics(prediction[ends], truth[ends])
            pf = np.atleast_2d(np.loadtxt(FINAL / 'results' / scene / 'pf_traj.csv', delimiter=',', skiprows=1))[:len(times)]
            if len(pf) != len(times) or not np.allclose(pf[:, 0], times, rtol=0, atol=1e-6):
                raise ValueError('Archived PF comparison timestamps mismatch')
            pf_full, _ = compute_metrics(pf[:, 1:4], truth)
            pf_window, _ = compute_metrics(pf[ends, 1:4], truth[ends])
            save(destination / 'metrics.json', {'bevloc_full_causal': full, 'bevloc_window': window,
                 'pf_full': pf_full, 'pf_same_window': pf_window, 'elapsed_s': elapsed})
            job.update(status='completed', frames=len(times), bevloc_full_causal_ate_m=full['ate_rmse_m'],
                 pf_full_ate_m=pf_full['ate_rmse_m'], bevloc_window_ate_m=window['ate_rmse_m'],
                 pf_window_ate_m=pf_window['ate_rmse_m'])
            save(args.output / 'batch_state.json', state)
            summarize(args.output, jobs)
        state.update(status='completed', finished_utc=utc())
    except BaseException as error:
        state.update(status='failed', error=repr(error), finished_utc=utc())
        save(args.output / 'batch_state.json', state)
        raise
    save(args.output / 'batch_state.json', state)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        if '--output' in sys.argv:
            path = Path(sys.argv[sys.argv.index('--output') + 1]) / 'batch_state.json'
            if path.is_file():
                state = json.loads(path.read_text())
                if state.get('pid') == os.getpid():
                    state.update(status='failed', error=repr(error), finished_utc=utc())
                    save(path, state)
        raise
