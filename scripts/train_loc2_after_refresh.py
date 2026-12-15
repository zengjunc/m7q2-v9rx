#!/usr/bin/env python3
"""等待58场景完整覆盖及验收，检查新数据后在GPU2独立训练Loc²。"""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import yaml

PROJECT = Path(__file__).resolve().parents[1]
QUEUE = PROJECT / 'outputs/training/loc2_author_refresh_queue_v1'
OUTPUT = PROJECT / 'outputs/training/full_loc2_author_v1'
REFRESH = PROJECT / 'outputs/dataset_author_refresh_v1'
DATASET = Path('/data/panzhaorui/TartanDrive2')
PYTHON = '/home/panzhaorui/miniconda3/envs/bev-patch-pf/bin/python'
DINO = PROJECT / 'checkpoints/dinov2_vitl14_pretrain.pth'
VERSION = 'author_published_vo_foundation235111_bagclock_v1'


def utc():
    """无输入，输出UTC审计时间。"""
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    """输入文件路径，输出流式SHA256摘要。"""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    """输入路径和状态，输出原子JSON更新。"""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def training_command():
    """无输入，输出新数据完整训练命令；不加载旧数据训练的匹配头或优化器。"""
    return [PYTHON, '-u', str(PROJECT / 'scripts/train_loc2_tartan.py'),
            '--output', str(OUTPUT), '--dino-checkpoint', str(DINO),
            '--epochs', '30', '--stride', '1', '--validation-stride', '1',
            '--accumulate', '4', '--learning-rate', '0.0001',
            '--loss-mode', 'official_weak', '--pose-solver', 'metric_rigid',
            '--roi-size', '336', '--geometry-validation-interval', '1',
            '--log-every', '100', '--num-workers', '4', '--feature-batch-size', '8',
            '--device', 'cuda', '--seed', '42']


def initialize():
    """无输入，冻结训练代码、初始化权重和参数，输出独立训练计划。"""
    path = QUEUE / 'plan.json'
    if path.exists():
        return json.loads(path.read_text())
    if OUTPUT.exists():
        raise FileExistsError('New training output already exists; refuse to overwrite or resume old data')
    sources = [PROJECT / 'scripts/train_loc2_tartan.py', Path(__file__).resolve()]
    sources.extend(sorted((PROJECT / 'src').rglob('*.py')))
    old = json.loads((PROJECT / 'outputs/training/full_loc2_tartan_v1/run_metadata_before_author_refresh_stop.json').read_text())
    digest = sha(DINO)
    if digest != old['backbone_sha256']:
        raise ValueError('DINO initialization checkpoint changed')
    plan = {'created_utc': utc(), 'authorization': 'user: stop old Loc2; overwrite all data first; then train with new data',
            'dataset_version': VERSION, 'required_installed_scenes': 58,
            'output': str(OUTPUT), 'gpu': '2', 'command': training_command(),
            'fresh_matcher_heads': True, 'resume_old_training': False,
            'backbone_frozen': True, 'dino_sha256': digest,
            'train_scenes': 27, 'validation_scenes': 9, 'test_used_for_training': False,
            'roi': {'old_px': 168, 'old_m_per_px': 0.6, 'new_px': 336,
                    'new_m_per_px': 0.3, 'physical_width_m': 100.8},
            'code_sha256': {str(source.relative_to(PROJECT)): sha(source) for source in sources}}
    save(path, plan)
    return plan


def migration_ready(state, root_state):
    """输入迁移总状态及原数据目录状态，输出是否全部58条已经覆盖完成。"""
    return (state.get('status') == root_state.get('status') == 'completed' and
            state.get('version') == root_state.get('version') == VERSION and
            state.get('installed') == root_state.get('installed') == 58 and
            len(state.get('jobs', [])) == 58 and
            all(job.get('install') == 'completed' for job in state['jobs']))


def verify_dataset(plan):
    """输入训练计划，核对58条已安装版本、VO/GT时间文件摘要及0.3米地图配置。"""
    config_path = PROJECT / 'configs/dataset.yaml'
    config = yaml.safe_load(config_path.read_text())
    data = config['dataset']
    if (data.get('root') != str(DATASET) or data.get('data_version') != VERSION or
            data.get('vo_source') != 'author_published' or data.get('motion_file') != 'pycuvslam.csv' or
            data.get('resolution_m_per_px') != 0.3 or data.get('map_crs') != 'EPSG:32617'):
        raise ValueError('Final dataset configuration does not match author data protocol')
    manifest_path = PROJECT / 'outputs/data_audit/dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('root') != str(DATASET) or manifest.get('version') != VERSION or len(manifest['sequences']) != 58:
        raise ValueError('Final audit manifest is not the complete new dataset')
    splits = yaml.safe_load((PROJECT / 'configs/splits/tartandrive2.yaml').read_text())
    expected = set(sum([splits[key] for key in ['train', 'validation', 'test_seen', 'test_unseen']], []))
    if {row['sequence_id'] for row in manifest['sequences']} != expected:
        raise ValueError('Installed scenes do not match official splits')
    for row in manifest['sequences']:
        scene = DATASET / row['sequence_id']
        installed = json.loads((scene / 'author_dataset_version.json').read_text())
        audit = json.loads((scene / 'input_validation.json').read_text())
        if (installed.get('version') != VERSION or not installed.get('all_copies_sha256_verified') or
                audit.get('status') != 'validated' or audit.get('vo_source') != 'author_published' or
                audit['ordered_depth_sha256'] != row['ordered_depth_sha256']):
            raise ValueError(f'Incomplete installed scene: {scene.name}')
        for filename, key in [('pycuvslam.csv', 'vo_sha256'), ('odom.csv', 'gt_sha256'),
                              ('timestamps.txt', 'timestamps_sha256')]:
            if sha(scene / filename) != row[key]:
                raise ValueError(f'Installed input hash changed: {scene.name}/{filename}')
    if sha(Path(data['aerial_map'])) != '12620a9f92aaba1e19b899972a9c283ff28afb4ddf21d333dfe065f9b9ba0381':
        raise ValueError('Author aerial map checksum mismatch')
    for filename, digest in plan['code_sha256'].items():
        if sha(PROJECT / filename) != digest:
            raise ValueError(f'Training source changed while queued: {filename}')
    if sha(DINO) != plan['dino_sha256']:
        raise ValueError('DINO weights changed while queued')
    report = {'verified_utc': utc(), 'dataset_version': VERSION, 'verified_scenes': 58,
              'config_sha256': sha(config_path), 'manifest_sha256': sha(manifest_path),
              'train_frames': sum(row['frames'] for row in manifest['sequences'] if row['split'] == 'train'),
              'validation_frames': sum(row['frames'] for row in manifest['sequences'] if row['split'] == 'validation')}
    save(QUEUE / 'verified_dataset.json', report)
    return report


def gpu_available():
    """无输入，输出GPU2是否没有计算进程；不停止其他任务。"""
    identifier = subprocess.check_output(['nvidia-smi', '-i', '2', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
    return identifier not in busy.splitlines()


def run():
    """无输入，等待覆盖、执行真实反向预检，再独立启动30轮训练并记录状态。"""
    QUEUE.mkdir(parents=True, exist_ok=True)
    lock = (QUEUE / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = initialize()
    state_path = QUEUE / 'state.json'
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    if previous.get('status') == 'completed':
        return
    if previous.get('child_pid') and Path('/proc', str(previous['child_pid'])).exists():
        raise RuntimeError('Previous training/preflight process is still alive; refuse duplicate launch')
    state = {'status': 'waiting_for_complete_dataset', 'pid': os.getpid(),
             'created_utc': previous.get('created_utc', utc()), 'training_output': str(OUTPUT),
             'required_installed_scenes': 58, 'gpu': 2, 'fresh_training': True}
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES='2', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    child = None

    def stop(signum, frame):
        """输入终止信号，中止此队列及其自行启动的进程，不触碰其他测评或数据处理。"""
        raise KeyboardInterrupt('Loc2 queue stopped')

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            migration = json.loads((REFRESH / 'state.json').read_text())
            root_state_path = DATASET / '.author_refresh_state.json'
            root_state = json.loads(root_state_path.read_text()) if root_state_path.exists() else {}
            state.update(installed=migration.get('installed', 0),
                         migration_status=migration.get('status'), updated_utc=utc())
            if migration_ready(migration, root_state):
                break
            save(state_path, state)
            time.sleep(30)
        state['verified_dataset'] = verify_dataset(plan)
        state['status'] = 'waiting_for_gpu2'
        save(state_path, state)
        while not gpu_available():
            time.sleep(30)
        for stage, arguments in [('preflight', plan['command'] + ['--preflight']),
                                 ('training', plan['command'])]:
            verify_dataset(plan)
            if OUTPUT.exists():
                raise FileExistsError('Refuse to overwrite existing new-training output')
            stream = (QUEUE / f'{stage}.log').open('a')
            child = subprocess.Popen(arguments, cwd=PROJECT, env=environment,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            state.update(status=stage, child_pid=child.pid, updated_utc=utc())
            save(state_path, state)
            while child.poll() is None:
                state['updated_utc'] = utc()
                save(state_path, state)
                time.sleep(10)
            stream.close()
            if child.returncode:
                raise RuntimeError(f'Loc2 {stage} failed with return code {child.returncode}; see {stage}.log')
            child = None
            state.pop('child_pid', None)
        state.update(status='completed', completed_utc=utc())
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=repr(error), updated_utc=utc())
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
        save(state_path, state)
        raise
    save(state_path, state)


if __name__ == '__main__':
    run()
