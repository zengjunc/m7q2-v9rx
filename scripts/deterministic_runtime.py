#!/usr/bin/env python3
"""在独立进程中配置严格确定性数值策略，再执行原评测入口；不修改上游源码。"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys

PROFILE = 'strict_cuda_fp32_v1'
ENVIRONMENT = dict(PYTHONHASHSEED='42', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                   NUMEXPR_NUM_THREADS='4', MKL_CBWR='COMPATIBLE')


def main():
    """输入运行记录路径和原评测命令，在导入CUDA前固定环境，输出实际运行策略并执行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('Require original evaluation script after --')
    if any(os.environ.get(key) != value for key, value in ENVIRONMENT.items()):
        env = os.environ.copy()
        env.update(ENVIRONMENT)
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)
    import cv2
    import numpy as np
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    versions = {}
    for name in ['torch','numpy','opencv-python','torchvision','timm','rasterio','pyproj','gtsam']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    record = dict(profile=PROFILE, executable=sys.executable, python=platform.python_version(),
                  packages=versions, torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  opencv=cv2.__version__, numpy=np.__version__, environment=ENVIRONMENT,
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  gpu=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip(),
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                  tf32_matmul=False, tf32_cudnn=False, cudnn_benchmark=False, opencv_threads=1,
                  cuda_initialized_before_entrypoint=torch.cuda.is_initialized(), command=command,
                  wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.record.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open('x') as stream:
        json.dump(record, stream, indent=2)
    sys.argv = command
    sys.path.insert(0, str(Path(command[0]).resolve().parent))
    runpy.run_path(command[0], run_name='__main__')
    if (not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or torch.backends.cudnn.benchmark or not torch.backends.cudnn.deterministic):
        raise RuntimeError('Evaluation disabled strict determinism')
    record['evaluation_completed'] = True
    args.record.write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
