#!/usr/bin/env python3
"""原样调用作者同步/筛选算法，以符号链接代替图像复制并核验作者时间戳。"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def main():
    """输入bag时钟场景和新目标目录，输出作者同步数据及与发布版本的逐帧对比。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--lidar-only', action='store_true')
    args = parser.parse_args()
    destination = args.destination.resolve()
    if not destination.is_relative_to(PROJECT / 'outputs/dataset_author_refresh_v1/dataset_author'):
        raise ValueError('Synchronization output must be a fresh scene in the versioned test dataset')
    spec = importlib.util.spec_from_file_location('author_sync',
        PROJECT / 'external/bev-patch-pf/preprocessing/preprocess_tartandrive.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if args.lidar_only:
        if not (destination / 'sync_complete.json').exists():
            raise ValueError('Lidar supplement requires previously verified synchronization')
        if (args.source / 'lidar_odom.csv').exists():
            timestamps = np.loadtxt(destination / 'timestamps.txt').reshape(-1)
            output = module.sync_lidar_odom(args.source / 'lidar_odom.csv', timestamps)
            output.to_csv(destination / 'lidar_odom.csv', index=False, float_format='%.6f')
        return
    if destination.exists():
        raise FileExistsError(destination)

    def link_image(source, target):
        """输入作者选中的原始图像和新编号路径，输出同内容只读符号链接。"""
        target = Path(target)
        if not target.resolve().is_relative_to(destination):
            raise ValueError('Image output escaped the new scene')
        target.symlink_to(Path(source).resolve())
        return str(target)

    def reject_removal(path):
        """输入作者判为过短的场景路径，报错保留审计材料而不递归删除任何目录。"""
        raise ValueError(f'Author preprocessing rejected short scene: {path}')

    module.shutil = SimpleNamespace(copy2=link_image, rmtree=reject_removal)
    module.preprocess_scene(args.source, destination)
    timestamps = np.loadtxt(destination / 'timestamps.txt').reshape(-1)
    with ZipFile(PROJECT / 'assets/calibration/author_tartandrive/tartandrive2_timestamps.zip') as archive:
        published = np.loadtxt(archive.open(f'{destination.name}/timestamps.txt')).reshape(-1)
    comparison = {'frames': len(timestamps), 'published_frames': len(published),
                  'published_timestamps_match': len(timestamps) == len(published) and
                  bool(np.allclose(timestamps, published, rtol=0, atol=1e-6)),
                  'author_preprocess_unmodified': True, 'image_copy_replaced_with_symlink': True}
    if not comparison['published_timestamps_match']:
        (destination / 'sync_failed_audit.json').write_text(json.dumps(comparison, indent=2))
        raise ValueError('Regenerated timestamps differ from author publication; generation blocked')
    index = destination / 'frame_sources.csv'
    with index.open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame_id', 'timestamp', 'color_source', 'left_source', 'right_source'])
        paths = [sorted((destination / side).glob('*.png')) for side in ['color', 'left', 'right']]
        if any(len(values) != len(timestamps) for values in paths):
            raise ValueError('Synchronized modality count mismatch')
        for i, (timestamp, color, left, right) in enumerate(zip(timestamps, *paths)):
            expected = f'{i:06d}'
            if any(path.stem != expected for path in [color, left, right]):
                raise ValueError('Synchronized frame IDs mismatch')
            writer.writerow([expected, f'{timestamp:.6f}', str(color.resolve()),
                             str(left.resolve()), str(right.resolve())])
    comparison['frame_source_index_sha256'] = hashlib.sha256(index.read_bytes()).hexdigest()
    comparison['timestamps_sha256'] = hashlib.sha256((destination / 'timestamps.txt').read_bytes()).hexdigest()
    comparison['gt_sha256'] = hashlib.sha256((destination / 'odom.csv').read_bytes()).hexdigest()
    (destination / 'sync_complete.json').write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison), flush=True)


if __name__ == '__main__':
    main()
