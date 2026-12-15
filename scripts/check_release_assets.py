#!/usr/bin/env python3
"""输入发布配置和本地路径，只读检查权重、地图及同步数据；不联网、不修改资产。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    """输入文件路径，分块读取并输出 SHA256 字符串。"""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_asset(asset, roots, overrides, verify_hash):
    """输入资产条目、根路径和覆盖设置，输出只读存在性、大小及可选哈希检查结果。"""
    path = overrides.get(asset['id'], roots[asset['root']] / asset['path'])
    result = {'id': asset['id'], 'path': str(path), 'ok': False}
    if not path.is_file():
        result['error'] = '文件缺失；请查看 docs/data_and_weights.md 及 preparation 中的准备说明。'
        result['preparation'] = asset.get('preparation', asset.get('source_url'))
        return result
    result['bytes'] = path.stat().st_size
    if asset.get('bytes') is not None and result['bytes'] != asset['bytes']:
        result['error'] = f"大小不符，期望 {asset['bytes']} 字节；文件可能不完整或并非冻结版本。"
        return result
    if verify_hash and asset.get('sha256'):
        result['sha256'] = sha256(path)
        if result['sha256'] != asset['sha256']:
            result['error'] = 'SHA256 与冻结资产不符；不要用其他权重冒充已公布结果。'
            return result
    result['ok'] = True
    return result


def png_header(path):
    """输入 PNG 路径，输出尺寸、位深和颜色类型；仅检查文件头，不宣称完整解码。"""
    with path.open('rb') as stream:
        header = stream.read(29)
    if len(header) != 29 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        raise ValueError(f'不是有效 PNG 文件头: {path}')
    width, height, bits, color, _, _, _ = struct.unpack('>IIBBBBB', header[16:29])
    return {'width': width, 'height': height, 'bits': bits, 'color_type': color}


def csv_timestamps(path, expected_header):
    """输入同步 CSV 路径和列名，检查字段及有限数值，输出时间戳列表。"""
    values = []
    with path.open(newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, []) != expected_header:
            raise ValueError(f'{path.name} 列名应为 {",".join(expected_header)}')
        for row in reader:
            if len(row) != len(expected_header):
                raise ValueError(f'{path.name} 行长度不正确')
            numbers = [float(x) for x in row]
            if not all(math.isfinite(x) for x in numbers):
                raise ValueError(f'{path.name} 包含非有限数值')
            values.append(numbers[0])
    return values


def check_scene(root, scene, profile_names, stereo, verify_hash):
    """输入场景记录和协议，输出图像索引、首尾 PNG、CSV 同步及可选标签哈希检查。"""
    name = scene['sequence_id']
    base = root / name
    result = {'scene': name, 'ok': False, 'errors': [], 'checks': {}}
    folders = ['color']
    if any(p in ('bf', 'bf-fast', 'bevloc', 'loc2') for p in profile_names):
        folders.append('depth')
    if stereo:
        folders.extend(['left', 'right'])
    try:
        timestamps = [float(line.strip()) for line in (base / 'timestamps.txt').read_text().splitlines() if line.strip()]
        if len(timestamps) != scene['frames'] or not all(math.isfinite(t) for t in timestamps):
            raise ValueError('时间戳数量或数值不符合冻结场景')
        if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError('时间戳必须严格递增')
        stems = [f'{i:06d}' for i in range(len(timestamps))]
        for folder in folders:
            files = sorted((base / folder).glob('*.png'))
            if [p.stem for p in files] != stems:
                raise ValueError(f'{folder} 文件编号应与完整时间戳逐帧对应：000000.png 起连续六位编号')
            endpoints = [png_header(files[0]), png_header(files[-1])]
            if any((h['width'], h['height']) != (1024, 544) for h in endpoints):
                raise ValueError(f'{folder} 原始图像尺寸应为 1024×544；勿保存模型缩放后的输入')
            expected_bits = 16 if folder == 'depth' else 8
            if any(h['bits'] != expected_bits for h in endpoints):
                raise ValueError(f'{folder} 位深应为 {expected_bits}')
            if folder == 'depth' and any(h['color_type'] != 0 for h in endpoints):
                raise ValueError('depth 应为单通道 uint16 PNG，单位毫米')
            result['checks'][folder] = {'frames': len(files), 'endpoint_headers': endpoints}
        headers = {'odom.csv': ['timestamp', 'x', 'y', 'angle']}
        if any(p in ('bf', 'bf-fast', 'bevloc') for p in profile_names):
            headers['pycuvslam.csv'] = ['timestamp', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']
        for filename, header in headers.items():
            found = csv_timestamps(base / filename, header)
            if len(found) != len(timestamps) or any(abs(a-b) > 1e-5 for a, b in zip(found, timestamps)):
                raise ValueError(f'{filename} 时间与图像不一致；不允许截断或补齐来掩盖错位')
        if verify_hash:
            for filename, field in [('timestamps.txt', 'timestamps_sha256'), ('odom.csv', 'gt_sha256'), ('pycuvslam.csv', 'vo_sha256')]:
                if filename == 'pycuvslam.csv' and filename not in headers:
                    continue
                if scene.get(field) and sha256(base / filename) != scene[field]:
                    raise ValueError(f'{filename} SHA256 与作者版本不一致')
        result['ok'] = True
    except (OSError, ValueError, IndexError) as error:
        result['errors'].append(str(error))
    return result


def main():
    """解析命令行并输出 JSON 检查报告；全部通过返回 0，缺失或不匹配返回 1。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=PROJECT / 'reproduction/release_assets.json')
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--profile', choices=['bf', 'bf-fast', 'bevloc', 'loc2', 'all'], default='bf')
    parser.add_argument('--asset', action='append', default=[], metavar='ID=PATH', help='覆盖某个资产路径，可重复；仍核对冻结大小/哈希')
    parser.add_argument('--scene', action='append', default=[], help='检查指定场景，可重复；默认检查冻结测试顺序第一条')
    parser.add_argument('--all-scenes', action='store_true', help='检查完整 27/9/22 共 58 条')
    parser.add_argument('--stereo', action='store_true', help='额外检查双目一致性模块需要的 left/right')
    parser.add_argument('--hash', action='store_true', help='核对所需资产及同步 CSV 的 SHA256；不读取全部图像像素')
    parser.add_argument('--weights-only', action='store_true', help='只检查所需资产，不检查场景数据')
    args = parser.parse_args()
    try:
        registry = json.loads(args.registry.read_text())
        roots = {'project': PROJECT, 'dataset': args.dataset_root.expanduser().resolve()}
        overrides = {}
        ids = {item['id'] for item in registry['assets']}
        for option in args.asset:
            key, value = option.split('=', 1)
            if key not in ids or not value:
                raise ValueError(f'未知资产或空路径: {key}')
            overrides[key] = Path(value).expanduser().resolve()
        profiles = list(registry['profiles']) if args.profile == 'all' else [args.profile]
        needed = {asset_id for profile in profiles for asset_id in registry['profiles'][profile]['required_assets']}
        assets = [check_asset(a, roots, overrides, args.hash) for a in registry['assets'] if a['id'] in needed]
        scenes_by_id = {s['sequence_id']: s for s in registry['dataset']['scenes']}
        selected = list(scenes_by_id) if args.all_scenes else args.scene or [registry['dataset']['test_order'][0]]
        unknown = set(selected) - scenes_by_id.keys()
        if unknown:
            raise ValueError(f'不在既定划分中的场景: {sorted(unknown)}')
        scenes = [] if args.weights_only else [check_scene(roots['dataset'], scenes_by_id[s], profiles, args.stereo, args.hash) for s in selected]
        passed = all(item['ok'] for item in assets + scenes)
        print(json.dumps({'ok': passed, 'profiles': profiles, 'assets': assets, 'scenes': scenes,
                          'limits': '仅核对列明文件；图像检查编号和首尾文件头，不等于全帧解码或推理验收。'}, ensure_ascii=False, indent=2))
        return 0 if passed else 1
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({'ok': False, 'error': str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
