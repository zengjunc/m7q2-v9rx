#!/usr/bin/env python3
"""对新独立BF批次的全部保存轨迹应用固定短窗口，不重新运行网络或修改原预测。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    """输入已完成BF批次、数据根和新输出目录，逐场景后处理并保存固定参数汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bf-output', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    state = json.loads((args.bf_output / 'state.json').read_text())
    if state['status'] != 'completed' or state['depth_mode'] != 'stereo':
        parser.error('Requires a completed independent BF stereo batch')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        parser.error('Output must be a fresh release directory')
    commands = []
    for row in state['completed']:
        scene = row['scene']
        commands.append([sys.executable, str(ROOT / 'scripts/postprocess_window_refine.py'),
            '--trajectory', str(args.bf_output / row['directory'] / 'pf_traj.csv'),
            '--vo', str(args.dataset_root / scene / 'pycuvslam.csv'),
            '--reference', str(args.dataset_root / scene / 'odom.csv'), '--config', str(ROOT / 'configs/dataset.yaml'),
            '--vo-convention', 'official', '--enable-window-refine', '--lag', '5', '--strength', '1',
            '--trigger', 'either', '--max-correction', '.5', '--model', 'BF independent stereo', '--output', str(output / scene)])
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    output.mkdir(parents=True)
    summary = []
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)
        target = Path(command[-1])
        summary.append(dict(scene=target.name, report=json.loads((target / 'metrics.json').read_text())))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
