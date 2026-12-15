#!/usr/bin/env python3
"""可迁移独立场景BF入口：沿用已验证的状态重置，完整场景各用一个严格确定性进程。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAPS = {
    '03': ('gascola_official_google_EPSG32617_0p3m_082725.tiff', '12620a9f92aaba1e19b899972a9c283ff28afb4ddf21d333dfe065f9b9ba0381'),
    '06': ('gascola_EPSG32617_scale03_082725.tiff', '0752864ea0f4684e4ea550369ee5683b2b22930fa861c462561a63380c8db5ff'),
}


def sha(path):
    """输入文件路径，返回完整内容身份。"""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def replace_once(source, old, new):
    """输入原源码和唯一替换锚点，返回派生源码；原版本变化时拒绝运行。"""
    if source.count(old) != 1:
        raise ValueError('Original BF source anchor changed: ' + old)
    return source.replace(old, new)


def worker(path):
    """输入单场景运行记录，执行原BF循环并完整恢复构造后随机状态与滤波缓存。"""
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
    from geofusion.evaluation.scene_isolation import BFSceneReset
    from geofusion.plugins.independent_depth import IndependentDepthPlugins
    plan = json.loads(path.read_text())
    script = ROOT / 'scripts/run_bev_paper_config.py'
    source = script.read_text()
    source = replace_once(source, 'pf = ParticleFilter(adapter.model, **parameters)',
                          'pf = ParticleFilter(adapter.model, **parameters)\n    scene_reset = _BFSceneReset(pf)')
    source = replace_once(source, 'pf.reset()', 'scene_reset.reset()')
    source = replace_once(source, 'plugin_handle=DepthPoolingPlugin(adapter.model,plugin_mode)',
        "plugin_handle=_IndependentDepthPlugins(adapter.model, 'bf', _mask_enabled, _stereo_enabled)")
    source = replace_once(source, "plugin_mode='stereo' if args.stereo_pooling else 'mask' if args.mask_invalid_depth else 'none'",
        'plugin_mode=_depth_mode')
    source = replace_once(source, "'seed_scope': 'once_before_model_all_scenes_sequential'",
                          "'seed_scope': 'independent_scene_model_initialized_RNG_snapshot'")
    source = replace_once(source, "scope = 'smoke' if args.max_frames or args.check_only else 'single_scene_diagnostic' if args.sequence else 'all22_full'",
                          "scope = 'independent_scene_v1'")
    (path.parent / 'effective_runner.py').write_text(source)
    sys.argv = [str(script), '--config', str(path.parent / 'plan.yaml'), '--profile', 'author_defaults',
                '--dataset-root', plan['dataset_root'], '--input-manifest', str(path.parent / 'manifest.json'),
                '--sequence', plan['scene'], '--output', plan['scene_output'], '--gpu-memory-gib', str(plan['gpu_memory_gib'])]
    if plan['max_frames']:
        sys.argv += ['--max-frames', str(plan['max_frames'])]
    if plan['allow_shared_gpu']:
        sys.argv += ['--allow-shared-gpu']
    if plan['depth_mode'] != 'none':
        sys.argv += ['--mask-invalid-depth' if plan['depth_mode'] == 'mask' else '--stereo-pooling']
    sys.argv += ['--stereo-conflict-weight', str(plan['stereo_conflict_weight']), '--stereo-cache-root', plan['stereo_cache_root']]
    exec(compile(source, str(script), 'exec'), dict(__name__='__main__', __file__=str(script), _BFSceneReset=BFSceneReset,
        _IndependentDepthPlugins=IndependentDepthPlugins, _depth_mode=plan['depth_mode'],
        _mask_enabled=plan['depth_mode'] in ['mask', 'stereo'], _stereo_enabled=plan['depth_mode'] in ['stereo-only', 'stereo']))


def main():
    """输入路径、地图和模块开关，生成可审计计划并独立执行每条场景，拒绝覆盖输出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--map', type=Path)
    parser.add_argument('--map-id', choices=MAPS, default='03')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--sequence')
    parser.add_argument('--full22', action='store_true')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--depth-mode', choices=['none', 'mask', 'stereo-only', 'stereo'], default='none')
    parser.add_argument('--stereo-conflict-weight', type=float, default=.25)
    parser.add_argument('--stereo-cache-root', type=Path, default=ROOT / 'outputs/cache/stereo_pooling')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu-memory-gib', type=float, default=6.)
    parser.add_argument('--allow-shared-gpu', action='store_true')
    parser.add_argument('--allow-new-checkpoint', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.dataset_root or not args.output:
        parser.error('--dataset-root and --output required')
    if args.full22 and (args.sequence or args.max_frames):
        parser.error('--full22 cannot combine with --sequence or --max-frames')
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    if not 0 < args.stereo_conflict_weight <= 1 or not 0 < args.gpu_memory_gib <= 24:
        parser.error('Invalid quality weight or memory budget')
    meta = json.loads((ROOT / 'reproduction/release_evaluation.json').read_text())
    if args.sequence and args.sequence not in meta['scene_order']:
        parser.error('Sequence not in test22')
    scenes = meta['scene_order'] if args.full22 else [args.sequence or meta['scene_order'][0]]
    if args.max_frames is None and not args.full22 and not args.sequence:
        args.max_frames = 24
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        parser.error('Output must be a fresh directory inside release')
    if not args.stereo_cache_root.resolve().is_relative_to(ROOT):
        parser.error('Cache must stay inside release')
    root = args.dataset_root.resolve()
    map_path = (args.map or root / MAPS[args.map_id][0]).resolve()
    checkpoint = (args.checkpoint or ROOT / meta['weights']['bf']['path']).resolve()
    description = dict(protocol='independent_scene_seed42_v1', scenes=scenes, map_id=args.map_id,
        map=str(map_path), checkpoint=str(checkpoint), max_frames=args.max_frames, depth_mode=args.depth_mode,
        depth_plugins=dict(invalid_mask=args.depth_mode in ['mask', 'stereo'], stereo=args.depth_mode in ['stereo-only', 'stereo']),
        output=str(output), process_policy='fresh process per scene', dry_run=args.dry_run)
    print(json.dumps(description, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    if sha(map_path) != MAPS[args.map_id][1]:
        raise ValueError('Native map hash mismatch')
    digest = sha(checkpoint)
    if not args.allow_new_checkpoint and digest != meta['weights']['bf']['sha256']:
        raise ValueError('Frozen BF checkpoint mismatch')
    import yaml
    output.mkdir(parents=True)
    state = dict(status='running', **description, completed=[])
    try:
        for scene in scenes:
            launch = output / 'launch' / scene
            launch.mkdir(parents=True)
            manifest = json.loads((ROOT / 'reproduction/reference_bev/inputs/dataset_manifest.json').read_text())
            manifest['root'] = str(root)
            (launch / 'manifest.json').write_text(json.dumps(manifest))
            settings = yaml.safe_load((ROOT / 'reproduction/bev_patch_run_plan.yaml').read_text())
            settings.update(map=str(map_path), map_sha256=MAPS[args.map_id][1], checkpoint=str(checkpoint), checkpoint_sha256=digest,
                            manifest=str(launch / 'manifest.json'))
            (launch / 'plan.yaml').write_text(yaml.safe_dump(settings, sort_keys=False))
            plan = dict(dataset_root=str(root), scene=scene, scene_output=str(output / 'raw' / scene),
                max_frames=args.max_frames, gpu_memory_gib=args.gpu_memory_gib, allow_shared_gpu=args.allow_shared_gpu,
                depth_mode=args.depth_mode, stereo_conflict_weight=args.stereo_conflict_weight,
                stereo_cache_root=str(args.stereo_cache_root.resolve()))
            record = launch / 'launch.json'
            record.write_text(json.dumps(plan, indent=2))
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(args.gpu), 'HF_HUB_OFFLINE': '1',
                   'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
            subprocess.run([sys.executable, str(ROOT / 'scripts/deterministic_runtime.py'), '--record',
                str(launch / 'runtime.json'), '--', str(Path(__file__).resolve()), '--worker', str(record)],
                cwd=ROOT, env=env, check=True)
            target = output / 'raw' / scene / scene
            with (target / 'pf_traj.csv').open() as stream:
                count = sum(1 for _ in csv.DictReader(stream))
            expected = min(args.max_frames, meta['frame_counts'][scene]) if args.max_frames else meta['frame_counts'][scene]
            if count != expected:
                raise ValueError('Incomplete scene')
            state['completed'].append(dict(scene=scene, frames=count, directory=str(target.relative_to(output)),
                metrics=json.loads((target / 'metrics.json').read_text()), trajectory_sha256=sha(target / 'pf_traj.csv')))
            (output / 'state.json').write_text(json.dumps(state, indent=2))
        state['status'] = 'completed'
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        (output / 'state.json').write_text(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
