#!/usr/bin/env python3
"""发布入口：BF默认逐场景独立初始化，历史连续状态及加速版须显式选择协议。"""
import subprocess
import sys
import os
from pathlib import Path
from evaluate_legacy import sha


def main():
    """输入模型和协议参数，将独立BF交给新生命周期入口，其余保持已登记历史计算。"""
    args = sys.argv[1:]
    mask = '--mask-invalid-depth' in args
    stereo = '--stereo-pooling' in args
    if mask or stereo:
        if '--depth-mode' in args:
            raise SystemExit('请选择独立开关或 --depth-mode，不能混用')
        args = [item for item in args if item not in ['--mask-invalid-depth', '--stereo-pooling']]
        mode = 'stereo' if mask and stereo else 'mask' if mask else 'stereo-only'
        args += ['--depth-mode', mode]
    protocol = None
    if '--protocol' in args:
        index = args.index('--protocol')
        protocol = args[index + 1]
        del args[index:index + 2]
    model = args[args.index('--model') + 1] if '--model' in args else None
    root = Path(__file__).resolve().parent
    if model == 'bf' and protocol != 'legacy-continuous':
        if protocol not in [None, 'independent']:
            raise SystemExit('BF protocol must be independent or legacy-continuous')
        if '--accelerated' in args:
            raise SystemExit('加速版仅验收过旧连续状态协议，请显式使用 --protocol legacy-continuous')
        index = args.index('--model')
        del args[index:index + 2]
        script = root / 'independent_bf.py'
    else:
        if model == 'bf' and 'stereo-only' in args:
            raise SystemExit('仅双目插件请使用默认的独立场景BF入口')
        expected = {'bf': 'legacy-continuous', 'bevloc': 'reference-assisted', 'loc2': 'coarse-reference-assisted'}
        if protocol is not None and protocol != expected.get(model):
            raise SystemExit('协议与模型不匹配')
        script = root / 'evaluate_legacy.py'
    env = os.environ.copy()
    base = Path(sys.base_prefix)
    if (base / 'lib').is_dir():
        env['LD_LIBRARY_PATH'] = str(base / 'lib') + (os.pathsep + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    if (base / 'share/proj').is_dir():
        env['PROJ_DATA'] = str(base / 'share/proj')
    subprocess.run([sys.executable, str(script), *args], env=env, check=True)


if __name__ == '__main__':
    main()
