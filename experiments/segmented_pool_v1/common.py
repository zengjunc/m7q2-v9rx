"""概率几何实验公共接口；只读取冻结来源，所有新输出留在test。"""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
for directory in (PROJECT / 'src', PROJECT / '.deps', PROJECT / 'external/bev-patch-pf/src', PROJECT / 'scripts'):
    sys.path.insert(0, str(directory))


def sha256(path):
    """输入文件路径，输出流式SHA256；不读取或修改工作区外的其他文件。"""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    """输入JSON路径与可序列化对象，原子保存UTF-8数据。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def split_roles(config):
    """输入实验配置，输出互斥train/tune/calibration轨迹；拒绝测试轨迹混入。"""
    import yaml
    split = yaml.safe_load(Path(config['splits']).read_text())
    roles = config['validation_roles']
    tune_indices, calibration_indices = roles['tune_indices'], roles['calibration_indices']
    if sorted(tune_indices + calibration_indices) != list(range(len(split['validation']))):
        raise ValueError('Validation indices must partition the validation trajectories exactly once')
    result = dict(train=split['train'], tune=[split['validation'][i] for i in tune_indices],
                  calibration=[split['validation'][i] for i in calibration_indices])
    flat = sum(result.values(), [])
    forbidden = set(split['test_seen'] + split['test_unseen'])
    if len(flat) != len(set(flat)) or forbidden.intersection(flat):
        raise ValueError('Overlapping roles or test leakage')
    return result


def load_experiment(path):
    """输入独立JSON配置，核验来源指纹及训练验证输入，返回配置字典。"""
    config = json.loads(Path(path).read_text())
    if Path(config['dataset_root']).resolve() != Path('/data/panzhaorui/TartanDrive2'):
        raise ValueError('Only the authorized TartanDrive2 dataset may be used')
    for key in ('base_checkpoint', 'map', 'splits', 'manifest'):
        if sha256(config[key]) != config[key + '_sha256']:
            raise ValueError(f'{key} provenance hash mismatch')
    external = PROJECT / 'external/bev-patch-pf'
    head = subprocess.check_output(['git', '-C', str(external), 'rev-parse', 'HEAD'], text=True).strip()
    if head != config['official_repository_sha']:
        raise ValueError('Official BF repository changed')
    subprocess.run(['git', '-C', str(external), 'diff', '--quiet', 'HEAD'], check=True)
    sentinel = Path(config['dataset_root']) / '.author_refresh_state.json'
    if json.loads(sentinel.read_text())['status'] != 'completed':
        raise ValueError('Dataset refresh has not completed')
    manifest = json.loads(Path(config['manifest']).read_text())
    if Path(manifest['root']).resolve() != Path(config['dataset_root']).resolve():
        raise ValueError('Manifest dataset root mismatch')
    rows = {row['sequence_id']: row for row in manifest['sequences']}
    for scene in sum(split_roles(config).values(), []):
        row = rows[scene]
        if row.get('status') != 'validated' or row.get('version') != config['data_version']:
            raise ValueError(f'Unvalidated data version: {scene}')
        for name, key in [('odom.csv', 'gt_sha256'), ('pycuvslam.csv', 'vo_sha256'), ('timestamps.txt', 'timestamps_sha256')]:
            if sha256(Path(config['dataset_root']) / scene / name) != row[key]:
                raise ValueError(f'Input changed: {scene}/{name}')
    return config


def configure_runtime(device, gpu_memory_gib, seed):
    """输入设备、显存上限和种子，检查严格数值环境并返回真实运行策略。"""
    import numpy as np
    import torch
    import cv2
    required = {'PYTHONHASHSEED': '42', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
    if any(os.environ.get(key) != value for key, value in required.items()):
        raise RuntimeError('Launch through scripts/deterministic_runtime.py before importing torch')
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError('Strict deterministic algorithms are required')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    runtime = dict(device=str(device), seed=seed, deterministic_algorithms=True,
                   torch=torch.__version__, shared_gpu_diagnostic=True,
                   full_sensor_pipeline_timing=False)
    if torch.device(device).type == 'cuda':
        if str(device) not in ('cuda', 'cuda:0'):
            raise ValueError('Select one physical GPU through CUDA_VISIBLE_DEVICES; use logical cuda:0')
        from geofusion.utils.gpu_budget import configure_gpu_budget
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
        runtime['gpu_budget'] = configure_gpu_budget(gpu, gpu_memory_gib)
        torch.cuda.manual_seed_all(seed)
    return runtime


def load_base_model(config, device):
    """输入已核验配置和设备，输出完整官方权重、全部冻结且eval的BF模型。"""
    from geofusion.models.bev_adapter import BEVObservationAdapter
    model = BEVObservationAdapter(config['base_checkpoint'], device=device).model
    model.requires_grad_(False)
    model.eval()
    return model


def prepare_output(path, config):
    """输入全新输出路径及配置，复制本实验与复用代码来源并记录协议，返回绝对目录。"""
    path = Path(path).resolve()
    if not path.is_relative_to(PROJECT) or path.exists():
        raise ValueError('Use a fresh output directory under test; existing experiments are immutable')
    path.mkdir(parents=True)
    snapshot = path / 'source_snapshot'
    snapshot.mkdir()
    for source in EXPERIMENT.iterdir():
        if source.is_file() and source.suffix in ('.py', '.json', '.md'):
            shutil.copy2(source, snapshot / source.name)
    reused = [PROJECT / 'scripts/deterministic_runtime.py', PROJECT / 'scripts/run_bev_paper_config.py',
              PROJECT / 'src/geofusion/models/bev_adapter.py', PROJECT / 'src/geofusion/plugins/depth_pooling.py',
              PROJECT / 'src/geofusion/utils/gpu_budget.py', PROJECT / 'src/geofusion/evaluation/metrics.py']
    sources = {str(p.relative_to(PROJECT)): sha256(p) for p in reused}
    sources.update({str(p.relative_to(PROJECT)): sha256(p) for p in EXPERIMENT.glob('*.py')})
    save_json(path / 'protocol.json', dict(config=config, roles=split_roles(config), source_sha256=sources,
        test_used=False, frozen_baseline_modified=False,
        uncertainty='uncalibrated_until_independent_calibration_completed',
        prototype='stable_sorted_FP32_segmented_pooling_fixed_weight_inference'))
    return path
