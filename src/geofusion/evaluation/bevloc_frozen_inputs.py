"""读取已冻结派生输入：同场景的VO、投影和已声明参考辅助字段逐字节一致。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_packets(identity):
    """输入已校验的输入登记对象，读取无pickle数组并设为只读，返回按场景索引的包。"""
    packets = {}
    for scene, item in identity['scenes'].items():
        with np.load(item['path'], allow_pickle=False) as archive:
            packet = {key: archive[key] for key in archive.files}
        for value in packet.values():
            value.setflags(write=False)
        packets[scene] = packet
    return packets


def motion_frame(packet, index):
    """输入场景包与窗口号，返回原生图所需的固定位置、四元数及已计算偏航角，不重新运算。"""
    w, x, y, z = packet['quaternion'][index]
    orientation = SimpleNamespace(w=float(w), x=float(x), y=float(y), z=float(z),
                                  yaw_pitch_roll=tuple(float(v) for v in packet['ypr'][index]))
    return SimpleNamespace(rob_pos=packet['motion_pos'][index].copy(), q=orientation)


def install_decoder(packets):
    """输入场景包，替换当前进程CPU窗口解码的派生字段；RGB/深度仍用原读取和缩放函数。"""
    import torch
    import prefetch
    from sensor_math import load_window, ProjectionFrame

    def decode(root, settings, job):
        """输入原解码签名，输出原RGB/深度和固定VO投影/既有参考字段，避免进程间重算微差。"""
        scene, start = job
        packet = packets[scene]
        index = start // 8
        end = int(packet['ends'][index])
        folder = Path(root) / scene
        images = [folder / 'color' / f'{i:06d}.png' for i in range(start, end + 1)]
        depths = [folder / 'depth' / f'{i:06d}.png' for i in range(start, end + 1)]
        colors, distances, _ = load_window(images, depths, settings, 'cpu')
        frames = [ProjectionFrame(packet['inverse_k'][index], packet['extrinsic'][index], packet['relative'][i])
                  for i in range(start, end + 1)]
        return dict(sequence=scene, first_frame=start, last_frame=end, colors=colors, depth=distances,
            frames=frames, odom=torch.from_numpy(packet['odom'][start:end + 1].copy()),
            reference=packet['reference'][start:end + 1], heading=packet['heading'][start:end + 1],
            input_sha256={})

    prefetch.decode_window = decode
