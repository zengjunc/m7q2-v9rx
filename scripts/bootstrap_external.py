#!/usr/bin/env python3
"""按版本锁校验或显式下载上游源码；默认只读，不安装依赖，不改已有仓库。"""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def check_repositories(fetch=False):
    """输入是否允许下载，输出各上游状态；已有版本不符或源码改动时拒绝覆盖。"""
    rows = []
    for item in json.loads((ROOT / 'external.lock.json').read_text()):
        target = ROOT / item['path']
        if not target.exists() and fetch:
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['git', 'clone', '--no-checkout', item['url'], str(target)], check=True)
            subprocess.run(['git', '-C', str(target), 'checkout', '--detach', item['commit']], check=True)
        if not target.exists():
            rows.append(dict(name=item['name'], status='missing'))
            continue
        head = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
        clean = subprocess.run(['git', '-C', str(target), 'diff', '--quiet', 'HEAD']).returncode == 0
        rows.append(dict(name=item['name'], status='ok' if head == item['commit'] and clean else 'mismatch', commit=head))
    return rows


def main():
    """输入命令参数，只读检查默认启用；仅显式--fetch才下载缺失仓库，输出JSON和退出码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='显式允许联网克隆缺失的锁定上游')
    args = parser.parse_args()
    rows = check_repositories(args.fetch)
    print(json.dumps(rows, indent=2))
    raise SystemExit(0 if all(row['status'] == 'ok' for row in rows) else 1)


if __name__ == '__main__':
    main()
