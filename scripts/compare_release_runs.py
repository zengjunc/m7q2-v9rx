#!/usr/bin/env python3
"""输入两个已完成评测目录，比较所有场景预测CSV的字节；耗时文件不参与确定性判定。"""
import argparse
import hashlib
import json
from pathlib import Path

NAMES = {'bf': 'pf_traj.csv', 'bevloc': 'trajectory_full.csv', 'loc2': 'trajectory.csv'}


def completed(root, model):
    """输入模型输出目录，检查完成状态并返回该目录，避免把两个中断前缀当成全量复跑。"""
    path = root / ('evaluation_summary.json' if model == 'bf' else 'state.json')
    status = json.loads(path.read_text())
    if status.get('status') != 'completed':
        raise ValueError(f'评测尚未完成：{path}')
    return root


def inventory(root, filename):
    """输入结果根目录及轨迹文件名，返回场景相对路径、帧数和内容指纹。"""
    result = {}
    for path in sorted(root.glob('*/' + filename)):
        content = path.read_bytes()
        result[str(path.relative_to(root))] = {'sha256': hashlib.sha256(content).hexdigest(),
                                              'frames': len(content.splitlines()) - 1}
    if not result:
        raise ValueError(f'找不到 {filename}：{root}')
    return result


def main():
    """解析两次评测目录和模型，打印比较结果；不一致时返回非零退出码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=list(NAMES), required=True)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--second', type=Path, required=True)
    args = parser.parse_args()
    first = inventory(completed(args.first, args.model), NAMES[args.model])
    second = inventory(completed(args.second, args.model), NAMES[args.model])
    equal = first == second
    print(json.dumps({'byte_equal': equal, 'scenes_first': len(first), 'scenes_second': len(second),
                      'frames_first': sum(row['frames'] for row in first.values()),
                      'mismatched': [key for key in sorted(first.keys() | second.keys()) if first.get(key) != second.get(key)],
                      'scope': 'saved predictions only; excludes timing; full22 requires both original runs used --full22'}, indent=2))
    return 0 if equal else 1


if __name__ == '__main__':
    raise SystemExit(main())
