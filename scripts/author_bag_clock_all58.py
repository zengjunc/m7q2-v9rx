#!/usr/bin/env python3
"""重建作者要求的bag时钟；复用经原始header和像素抽检确认的解包图像。"""
import argparse
import csv
import hashlib
import heapq
from io import BytesIO
import json
from pathlib import Path
import struct
import time

import numpy as np
import cv2
import yaml
from rosbags.highlevel import AnyReader
from rosbags.rosbag1.reader import Header, RecordType

CAMERAS = {
    '/multisense/left/image_rect_color': 'color',
    '/multisense/left/image_rect': 'left',
    '/multisense/right/image_rect': 'right',
}


def atomic_json(path, value):
    """输入目标路径和可序列化对象，以原子替换输出JSON进度或审计记录。"""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def sample_pixels(message):
    """输入原始ROS Image，输出与PIL读取导出PNG一致的无padding像素SHA256。"""
    channels = {'mono8': 1, 'rgb8': 3, 'bgr8': 3}[message.encoding]
    array = np.asarray(message.data, dtype=np.uint8).reshape(message.height, message.step)
    array = array[:, :message.width * channels].reshape(message.height, message.width, channels)
    if message.encoding == 'bgr8':
        array = array[:, :, ::-1]
    return hashlib.sha256(array.tobytes()).hexdigest()


def reconstruct(scene, raw_root, existing_root, destination):
    """输入场景、原始bag和既有解包目录，输出bag时间排序的只读图像链接及真实bag时钟GT。"""
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    records = {side: [] for side in CAMERAS.values()}
    odometry = []
    lidar_odometry = []
    extraction_config = Path('/data/panzhaorui/tartandrive2_extract_all_configured.yaml')
    configuration = yaml.safe_load(extraction_config.read_text())['scenes'][scene]
    if configuration.get('start', 0) != 0 or configuration.get('end', -1) != -1:
        raise ValueError('Existing extraction uses a time window; explicit mapping is required')
    bags = [raw_root / name for name in configuration['bagfiles']]
    if not bags:
        raise FileNotFoundError(f'No raw bag for {scene}')
    audit = {'scene': scene, 'timestamp_source': 'bag', 'bags': [], 'pixel_samples': 0,
             'header_only_index_reads': 0, 'compressed_chunk_reads': 0,
             'original_extraction_config_sha256': hashlib.sha256(extraction_config.read_bytes()).hexdigest()}
    for bag in bags:
        started = time.monotonic()
        print(f'BAG_START {scene} {bag.name}', flush=True)
        info = bag.stat()
        audit['bags'].append({'path': str(bag), 'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns})
        with AnyReader([bag]) as reader:
            native = reader.readers[0]
            selected = [c for c in native.connections if c.topic in CAMERAS or c.topic in ['/odom', '/lidar_odometry']]
            by_id = {c.id: c for c in selected}
            seen = {c.id: 0 for c in selected}
            cache = (None, None)
            compression = {}
            for entry in heapq.merge(*(native.indexes[c.id] for c in selected)):
                chunk = native.chunks[entry.chunk_pos]
                if chunk.decompressor not in compression:
                    try:
                        compression[chunk.decompressor] = chunk.decompressor(b'index-audit') == b'index-audit'
                    except Exception:
                        compression[chunk.decompressor] = False
                if compression[chunk.decompressor]:
                    stream = native.bio
                    stream.seek(chunk.datapos + entry.offset)
                    audit['header_only_index_reads'] += 1
                else:
                    if cache[0] != entry.chunk_pos:
                        native.bio.seek(chunk.datapos)
                        cache = (entry.chunk_pos, BytesIO(chunk.decompressor(native.bio.read(chunk.datasize))))
                        audit['compressed_chunk_reads'] += 1
                    stream = cache[1]
                    stream.seek(entry.offset)
                while True:
                    header = Header.read(stream)
                    operation = header.get_uint8('op')
                    length = struct.unpack('<I', stream.read(4))[0]
                    if operation != RecordType.CONNECTION:
                        break
                    stream.seek(length, 1)
                if operation != RecordType.MSGDATA or header.get_time('time') != entry.time:
                    raise ValueError('Bag index/record mismatch')
                connection = by_id[header.get_uint32('conn')]
                prefix = stream.read(12)
                _, seconds, nanos = struct.unpack('<III', prefix)
                header_ns = seconds * 1_000_000_000 + nanos
                number = seen[connection.id]
                seen[connection.id] += 1
                sampled = number in {0, connection.msgcount // 2, connection.msgcount - 1}
                if connection.topic in ['/odom', '/lidar_odometry'] or sampled:
                    raw = prefix + stream.read(length - 12)
                    if len(raw) != length:
                        raise ValueError('Truncated ROS message')
                    message = reader.deserialize(raw, connection.msgtype)
                if connection.topic in ['/odom', '/lidar_odometry']:
                    pose = message.pose.pose
                    position, rotation = pose.position, pose.orientation
                    target = odometry if connection.topic == '/odom' else lidar_odometry
                    target.append((entry.time, position.x, position.y, position.z,
                                     rotation.x, rotation.y, rotation.z, rotation.w))
                else:
                    records[CAMERAS[connection.topic]].append({
                        'bag_ns': entry.time, 'header_ns': header_ns,
                        'sample_pixel_sha256': sample_pixels(message) if sampled else None})
        print(f'BAG_DONE {bag.name} seconds={time.monotonic()-started:.1f}', flush=True)
        atomic_json(destination / 'reconstruction_progress.json', audit)
    for side, values in records.items():
        source = existing_root / scene
        saved = sorted((source / 'multisense' / side).glob('*.png'))
        old_times = np.loadtxt(source / f'timestamp_multisense_{side}.txt').reshape(-1)
        by_header = sorted(values, key=lambda row: row['header_ns'])
        valid = [(index, row) for index, row in enumerate(by_header) if row['header_ns'] >= 1_000_000]
        if len(valid) != len(saved) or len(saved) != len(old_times):
            raise ValueError(f'{scene}/{side}: existing PNG count does not match raw headers')
        old_times_expected = np.array([row['header_ns'] * 1e-9 for _, row in valid])
        if not np.allclose(old_times_expected, old_times, rtol=0, atol=6e-7):
            raise ValueError(f'{scene}/{side}: existing extraction is not exact header-sorted raw messages')
        for (source_index, row), path in zip(valid, saved):
            expected = f'multisense_{side}_{source_index:06d}.png'
            if path.name != expected:
                raise ValueError(f'Unexpected extracted image index: {path} != {expected}')
            row['source_image'] = str(path)
            if row['sample_pixel_sha256']:
                array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if array is None:
                    raise ValueError(f'Unreadable source PNG: {path}')
                if array.ndim == 3:
                    array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
                digest = hashlib.sha256(array.tobytes()).hexdigest()
                if digest != row['sample_pixel_sha256']:
                    raise ValueError(f'Original bag pixels do not match existing PNG: {path}')
                audit['pixel_samples'] += 1
        if len(valid) != len(values):
            raise ValueError('Raw messages with invalid original header need separate image extraction')
        by_bag = sorted(values, key=lambda row: row['bag_ns'])
        out = destination / 'multisense' / side
        out.mkdir(parents=True)
        for index, row in enumerate(by_bag):
            (out / f'{index:06d}.png').symlink_to(row['source_image'])
        np.savetxt(destination / f'timestamp_multisense_{side}.txt',
                   np.array([row['bag_ns'] * 1e-9 for row in by_bag]), fmt='%.6f')
        audit[side] = {'frames': len(values), 'all_source_headers_verified': True}
    if not odometry:
        raise ValueError('Missing /odom GT for author preprocessing')
    with (destination / 'odom.csv').open('w') as output:
        writer = csv.writer(output)
        writer.writerow(['timestamp', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
        writer.writerows((f'{row[0]*1e-9:.8f}', *(f'{v:.8f}' for v in row[1:]))
                         for row in sorted(odometry, key=lambda row: row[0]))
    if lidar_odometry:
        with (destination / 'lidar_odom.csv').open('w') as output:
            writer = csv.writer(output)
            writer.writerow(['timestamp', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
            writer.writerows((f'{row[0]*1e-9:.8f}', *(f'{v:.8f}' for v in row[1:]))
                             for row in sorted(lidar_odometry, key=lambda row: row[0]))
    audit['lidar_odom_rows'] = len(lidar_odometry)
    audit['status'] = 'verified'
    audit['source_order_metadata_sha256'] = hashlib.sha256(
        json.dumps(records, sort_keys=True).encode()).hexdigest()
    atomic_json(destination / 'bag_clock_audit.json', audit)
    return audit


def main():
    """输入命令行场景及目标目录，输出可交给作者预处理脚本的bag时钟数据。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', required=True)
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--raw-root', type=Path, default=Path('/data/panzhaorui/TartanDrive2Raw'))
    parser.add_argument('--existing-root', type=Path, default=Path('/data/panzhaorui/TartanDrive2Extracted'))
    parser.add_argument('--lidar-only', action='store_true')
    args = parser.parse_args()
    if args.lidar_only:
        CAMERAS.clear()
    reconstruct(args.scene, args.raw_root, args.existing_root, args.destination)


if __name__ == '__main__':
    main()
