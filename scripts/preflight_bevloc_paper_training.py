#!/usr/bin/env python3
"""输入固定训练/验证数据，执行论文分支模型的真实反向传播验收；不启动22场景测评。"""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT/'scripts'), str(PROJECT/'scripts/bevloc')]
from run_bevloc_author_baseline import save, sha, utc, MAP
from sensor_math import body_poses, load_window, camera_projection_matrices, ProjectionFrame


@lru_cache(maxsize=36)
def sequence_tables(root, sequence):
    """输入数据根和场景名，缓存不可变同步表及哈希，输出VO、标签、图像时间和来源。"""
    folder = root/sequence
    motion = np.loadtxt(folder/'pycuvslam.csv', delimiter=',', skiprows=1)
    labels = np.loadtxt(folder/'odom.csv', delimiter=',', skiprows=1)
    times = np.loadtxt(folder/'timestamps.txt').reshape(-1)
    np.testing.assert_allclose(motion[:, 0], times, rtol=0, atol=1e-6)
    np.testing.assert_allclose(labels[:, 0], times, rtol=0, atol=1e-6)
    hashes = {name: sha(folder/name) for name in ['pycuvslam.csv', 'odom.csv', 'timestamps.txt']}
    return motion, labels, times, hashes


def load_example(model, root, sequence, window_start=None):
    """输入训练/验证场景及可选窗口起点，输出传感器、纯VO投影帧和独立监督；包含短尾窗。"""
    from run_bevloc_native_diagnostic import make_batch
    folder = root/sequence
    motion, labels, times, hashes = sequence_tables(root, sequence)
    start = (len(times)//2//8)*8 if window_start is None else int(window_start)
    end = min(start+7, len(times)-1)
    if start < 0 or start >= len(times):
        raise ValueError('Invalid fixed training window')
    # 只加载窗口，make_batch索引从0开始；投影位姿仅由VO计算。
    poses = body_poses(motion[start:end+1], True)
    images = [folder/'color'/f'{i:06d}.png' for i in range(start, end+1)]
    depths = [folder/'depth'/f'{i:06d}.png' for i in range(start, end+1)]
    batch = make_batch(model, times[start:end+1], labels[start:end+1, 1:], poses, images, depths, 0, end-start)
    colors, depth, intrinsic = load_window(images, depths, model.settings, 'cuda')
    kinv, ext, relative = camera_projection_matrices(poses, intrinsic)
    frames = [ProjectionFrame(kinv, ext, transform) for transform in relative]
    return dict(sequence=sequence, first_frame=start, last_frame=end, colors=colors, depth=depth,
                frames=frames, odom=batch['gps_odom'].cuda(), aerial=batch['aerial_img'].cuda(),
                input_sha256=hashes)


def loss_forward(model, example):
    """输入模型和训练样本，使用官方四项损失，返回总损失与分项；GT只作为监督与训练裁图先验。"""
    odom = example['odom']
    model.aero_bev.set_prior_loc_gps(odom[-1, :2].detach().cpu().numpy())
    model.aero_bev.set_prior_yaw(odom[-1].detach().cpu().numpy())
    eg, ea, specific, chips, locations, gt = model.forward(odom[:, :2], example['colors'], example['depth'],
                                                        example['aerial'], example['frames'])
    parts = model.calc_loss(eg, ea, specific, locations, gt, odom)
    return sum(parts), parts


def main():
    """输入独立输出目录和步数，输出基础权重来源、真实梯度/更新/损失及九条验证诊断。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--resnet', type=Path, default=PROJECT/'assets/bevloc/resnet101-5d3b4d8f.pth')
    parser.add_argument('--dino', type=Path, default=PROJECT/'assets/bevloc/dinov2_vitb14_pretrain.pth')
    args = parser.parse_args()
    if not 2 <= args.steps <= 128:
        raise ValueError('Preflight only: 2..128 steps')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='starting', pid=os.getpid(), started_utc=utc(), steps=[], validation=[],
                  warning='Bounded training preflight, not a fully trained checkpoint or paper result')
    save(args.output/'state.json', report)
    try:
        for path in [args.resnet, args.dino]:
            if not path.is_file():
                raise FileNotFoundError(path)
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        import torch
        torch.cuda.set_per_process_memory_fraction(.92)
        torch.set_num_threads(4)
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        from paper_training import build_model
        settings = json.loads((PROJECT/'assets/bevloc/settings.json').read_text())
        settings['training']['marginalize_height'] = 'max'
        settings.update(map_file=str(MAP), vrt_file=str(MAP), out_path=str(args.output))
        model, changes = build_model(settings, args.resnet, args.dino)
        splits = yaml.safe_load((PROJECT/'configs/splits/tartandrive2.yaml').read_text())
        assert len(splits['train']) == 27 and len(splits['validation']) == 9
        assert not (set(splits['train']) | set(splits['validation'])) & set(splits['test_seen']+splits['test_unseen'])
        report.update(status='training_preflight', changes=changes, settings=settings,
                      base_weights={str(path): sha(path) for path in [args.resnet, args.dino]},
                      source_sha256={str(path.relative_to(PROJECT)): sha(path) for path in [Path(__file__), PROJECT/'scripts/bevloc/paper_training.py', PROJECT/'scripts/bevloc/sensor_math.py', PROJECT/'scripts/bevloc/native_crop.py']},
                      split_sha256=sha(PROJECT/'configs/splits/tartandrive2.yaml'),
                      task_checkpoint_initialization=None, test_access=False, crop_equivalence_checks=model.crop_equivalence_checks)
        root = Path('/data/panzhaorui/TartanDrive2')
        train = [load_example(model, root, sequence) for sequence in splits['train'][:2]]
        report['train_examples'] = [{k:v for k,v in sample.items() if k in ['sequence', 'first_frame', 'last_frame', 'input_sha256']} for sample in train]
        optimizers = model.configure_optimizers()
        probes = ['bev_net.fc_g.weight', 'bev_net.bev_lift.encoder.depth_layer.weight',
                  'aero_bev.aero_net_coarse.fc_a.weight', 'aero_bev.aero_net_fine.fc_a.weight']
        parameters = dict(model.named_parameters())
        reference = {key: parameters[key].detach().clone() for key in probes}
        for step in range(args.steps):
            model.train()
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, parts = loss_forward(model, train[step % len(train)])
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite training loss; stop rather than discard window')
            loss.backward()
            gradients = {name: float(parameters[name].grad.float().norm()) if parameters[name].grad is not None else 0. for name in probes}
            if any(not np.isfinite(value) or value <= 0 for value in gradients.values()):
                raise RuntimeError(f'Invalid required gradient: {gradients}')
            for optimizer in optimizers:
                optimizer.step()
            row = dict(step=step+1, sequence=train[step%len(train)]['sequence'], loss=float(loss.detach()),
                       parts=[float(x.detach()) if torch.is_tensor(x) else float(x) for x in parts],
                       required_gradient_norm=gradients, cuda_peak_bytes=torch.cuda.max_memory_allocated())
            report['steps'].append(row)
            save(args.output/'state.json', report)
            print(json.dumps(row), flush=True)
        report['parameter_update_norm'] = {key: float((parameters[key].detach()-reference[key]).float().norm()) for key in probes}
        if any(value <= 0 or not np.isfinite(value) for value in report['parameter_update_norm'].values()):
            raise RuntimeError('Optimizer did not update all required heads/projections')
        model.eval()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for sequence in splits['validation']:
                sample = load_example(model, root, sequence)
                loss, parts = loss_forward(model, sample)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('Nonfinite heldout validation loss')
                report['validation'].append(dict(sequence=sequence, loss=float(loss),
                  first_frame=sample['first_frame'], last_frame=sample['last_frame']))
                save(args.output/'state.json', report)
        report.update(status='completed', finished_utc=utc(),
                      validation_mean_loss=float(np.mean([row['loss'] for row in report['validation']])))
        save(args.output/'state.json', report)
        # 只保存小规模验收的模型状态，明确不能充当正式完成的重训模型。
        torch.save(dict(state_dict=model.state_dict(), settings=settings, preflight_only=True,
                        changes=changes, completed_optimizer_steps=args.steps), args.output/'preflight_only.pt')
    except Exception as error:
        report.update(status='failed', error=repr(error), updated_utc=utc())
        save(args.output/'state.json', report)
        raise
    finally:
        (args.output/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
        (args.output/'paper_training_snapshot.py').write_bytes((PROJECT/'scripts/bevloc/paper_training.py').read_bytes())


if __name__ == '__main__':
    main()
