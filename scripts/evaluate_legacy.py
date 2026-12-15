#!/usr/bin/env python3
"""发布用确定性评测入口：复用冻结算法，显式配置数据/权重路径，所有新结果独立保存。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    """输入文件路径，输出文件内容的 SHA256。"""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    """输入新文件路径和可序列化对象，写入可审计 JSON，不覆盖已有文件。"""
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def arguments():
    """解析用户指定的模型、路径、模块和评测范围，输出经过约束检查的参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['bf', 'bevloc', 'loc2'], required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dino-checkpoint', type=Path)
    parser.add_argument('--map', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu-memory-gib', type=float, default=18.)
    parser.add_argument('--allow-shared-gpu', action='store_true')
    parser.add_argument('--depth-mode', choices=['none', 'mask', 'stereo-only', 'stereo'], default='none',
                        help='stereo 同时启用无效深度屏蔽和左右一致性权重')
    parser.add_argument('--stereo-conflict-weight', type=float, default=.25)
    parser.add_argument('--stereo-cache-root', type=Path)
    parser.add_argument('--accelerated', action='store_true', help='BF 固定顺序 segmented_pool_v1 推理')
    parser.add_argument('--full22', action='store_true', help='完整22条；省略时默认首场景24帧')
    parser.add_argument('--sequence', help='指定一条冻结测试场景；省略 max-frames 时完整运行该条')
    parser.add_argument('--max-frames', type=int, help='每场景前N帧，不能与full22组合')
    parser.add_argument('--allow-new-checkpoint', action='store_true',
                        help='允许自行训练的非冻结权重，结果明确标记为新权重实验')
    parser.add_argument('--dry-run', action='store_true', help='仅打印计划，不加载模型或创建输出')
    args = parser.parse_args()
    if args.full22 and (args.sequence or args.max_frames):
        parser.error('--full22 不能与 --sequence / --max-frames 组合')
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames 必须大于0')
    if args.accelerated and (args.model != 'bf' or args.depth_mode != 'none'):
        parser.error('冻结加速版仅支持 BF 且 depth-mode=none；组合深度模块尚未实现/验证')
    if not 0 < args.stereo_conflict_weight <= 1 or not 0 < args.gpu_memory_gib <= 24:
        parser.error('权重须在(0,1]，显存预算须在(0,24] GiB')
    if args.max_frames is None and not args.full22 and not args.sequence:
        args.max_frames = 24
    if args.model == 'bevloc' and args.max_frames is not None and args.max_frames % 8:
        parser.error('BEVLoc 的 --max-frames 必须是8的倍数')
    args.dataset_root = args.dataset_root.resolve()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT) or args.output.exists():
        parser.error('--output 必须是本项目内不存在的新目录')
    args.prepared = args.output.with_name(args.output.name + '.launch')
    if args.prepared.exists() or args.output.with_name(args.output.name + '.runtime.json').exists():
        parser.error('输出对应的运行记录已存在，请使用新名称')
    return args


def main():
    """根据发布元数据生成独立计划，再调用严格确定性封装和原有算法入口。"""
    args = arguments()
    metadata = json.loads((ROOT / 'reproduction/release_evaluation.json').read_text())
    if args.sequence and args.sequence not in metadata['scene_order']:
        raise ValueError('指定场景不属于冻结22条测试场景')
    selected = metadata['scene_order'] if args.full22 else [args.sequence or metadata['scene_order'][0]]
    args.map = (args.map or args.dataset_root / metadata['map']['filename']).resolve()
    args.checkpoint = (args.checkpoint or ROOT / metadata['weights'][args.model]['path']).resolve()
    args.dino_checkpoint = (args.dino_checkpoint or ROOT / metadata['weights']['dino']['path']).resolve()
    args.stereo_cache_root = (args.stereo_cache_root or ROOT / 'outputs/cache/stereo_pooling').resolve()
    if not args.stereo_cache_root.is_relative_to(ROOT):
        raise ValueError('双目缓存必须位于项目内，不能写原始数据目录')
    common = ['--output', str(args.output)]
    depth = [] if args.depth_mode == 'none' else ['--mask-invalid-depth' if args.depth_mode == 'mask' else '--stereo-pooling']
    depth += ['--stereo-conflict-weight', str(args.stereo_conflict_weight), '--stereo-cache-root', str(args.stereo_cache_root)]
    if args.model == 'bevloc' and args.depth_mode == 'stereo':
        depth += ['--mask-invalid-depth']
    budget = ['--gpu-memory-gib', str(args.gpu_memory_gib)]
    if args.allow_shared_gpu:
        budget += ['--allow-shared-gpu']
    if args.model == 'bf':
        script = ROOT / ('experiments/segmented_pool_v1/evaluate22.py' if args.accelerated else 'scripts/run_bev_paper_config.py')
        inner = [str(script), *common, '--config', str(args.prepared / 'plan.yaml'), '--profile', 'author_defaults',
                 '--dataset-root', str(args.dataset_root), '--input-manifest', str(args.prepared / 'manifest.json'), *depth, *budget]
        if not args.full22:
            inner += ['--sequence', selected[0]]
        if args.max_frames:
            inner += ['--max-frames', str(args.max_frames)]
        if args.accelerated:
            inner += ['--execution', 'segmented']
    elif args.model == 'bevloc':
        inner = [str(ROOT / 'scripts/run_bevloc_plugins.py'), *common,
                 '--checkpoint', str(args.checkpoint), '--dataset-root', str(args.dataset_root),
                 '--baseline-archive', str(args.prepared / 'reference'), '--map', str(args.map),
                 '--gpu', str(args.gpu), '--split', 'test', '--scenes', str(len(selected)), *depth, *budget]
        if args.max_frames:
            inner += ['--limit', str(args.max_frames)]
    else:
        inner = [str(ROOT / 'scripts/release_loc2_eval.py'), '--plan', str(args.prepared / 'launch.json')]
    command = [sys.executable, str(ROOT / 'scripts/deterministic_runtime.py'), '--record',
               str(args.output.with_name(args.output.name + '.runtime.json')), '--', *inner]
    description = dict(model=args.model, accelerated=args.accelerated, depth_mode=args.depth_mode,
        dataset_root=str(args.dataset_root), checkpoint=str(args.checkpoint), dino_checkpoint=str(args.dino_checkpoint),
        map=str(args.map), output=str(args.output), gpu=args.gpu, gpu_memory_gib=args.gpu_memory_gib,
        stereo_cache_root=str(args.stereo_cache_root), stereo_conflict_weight=args.stereo_conflict_weight,
        allow_new_checkpoint=args.allow_new_checkpoint, max_frames=args.max_frames, scene_order=selected,
        full22=args.full22, protocol=metadata['protocols'][args.model], seed_scope=metadata['seed_scope'],
        deterministic_profile='strict_cuda_fp32_v1', command=command, cwd=str(ROOT), dry_run=args.dry_run)
    print(json.dumps(description, indent=2, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    for path in (args.dataset_root, args.map, args.checkpoint):
        if not path.exists():
            raise FileNotFoundError(f'{path}；请先按 README 准备数据及权重')
    if sha(args.map) != metadata['map']['sha256']:
        raise ValueError('此冻结发布入口只接受作者0.3m地图；其他地图应使用独立研究协议')
    checkpoint_sha = sha(args.checkpoint)
    if checkpoint_sha != metadata['weights'][args.model]['sha256'] and not args.allow_new_checkpoint:
        raise ValueError('权重与冻结版本不一致；自行训练权重请显式添加 --allow-new-checkpoint')
    if args.model == 'loc2' and sha(args.dino_checkpoint) != metadata['weights']['dino']['sha256']:
        raise ValueError('Loc² DINOv2 ViT-L/14 骨干权重不匹配')
    description['checkpoint_sha256'] = checkpoint_sha
    description['frozen_checkpoint'] = checkpoint_sha == metadata['weights'][args.model]['sha256']
    args.prepared.mkdir(parents=True)
    save(args.prepared / 'launch.json', description)
    if args.model == 'bf':
        import yaml
        manifest = json.loads((ROOT / 'reproduction/reference_bev/inputs/dataset_manifest.json').read_text())
        manifest['root'] = str(args.dataset_root)
        save(args.prepared / 'manifest.json', manifest)
        plan = yaml.safe_load((ROOT / 'reproduction/bev_patch_run_plan.yaml').read_text())
        plan.update(map=str(args.map), checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_sha,
                    manifest=str(args.prepared / 'manifest.json'))
        (args.prepared / 'plan.yaml').write_text(yaml.safe_dump(plan, sort_keys=False))
    elif args.model == 'bevloc':
        reference = args.prepared / 'reference'
        (reference / 'inputs').mkdir(parents=True)
        (reference / 'results').mkdir()
        shutil.copyfile(ROOT / 'reproduction/reference_bev/inputs/dataset_manifest.json', reference / 'inputs/dataset_manifest.json')
        save(reference / 'results/batch_state.json', dict(jobs=[dict(sequence=scene) for scene in selected]))
        for scene in selected:
            (reference / 'results' / scene).mkdir()
            shutil.copyfile(ROOT / 'reproduction/reference_bev/results' / scene / 'pf_traj.csv',
                            reference / 'results' / scene / 'pf_traj.csv')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
    if (ROOT / '.deps').is_dir():
        env['PYTHONPATH'] = str(ROOT / '.deps') + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    if args.model == 'bevloc':
        base = Path(sys.executable).absolute().parents[1]
        if (base / 'lib').is_dir():
            env['LD_LIBRARY_PATH'] = str(base / 'lib') + (os.pathsep + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
        if (base / 'share/proj').is_dir():
            env['PROJ_DATA'] = str(base / 'share/proj')
        env['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
    subprocess.run(command, env=env, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
