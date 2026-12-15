"""输入固定作者数据，按原窗口顺序后台解码并异步传输；不改变随机采样或模型计算。"""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path

import numpy as np
import torch

from sensor_math import body_poses, load_window, camera_projection_matrices, ProjectionFrame
from preflight_bevloc_paper_training import sequence_tables


def decode_window(root, settings, job):
    """输入根目录、传感器配置和窗口任务，仅在CPU解码一次，输出图像、深度、VO几何及监督。"""
    sequence, start = job
    motion, labels, times, hashes = sequence_tables(root, sequence)
    end = min(start + 7, len(times) - 1)
    if not 0 <= start <= end:
        raise ValueError('Invalid window start')
    folder = Path(root) / sequence
    images = [folder/'color'/f'{i:06d}.png' for i in range(start, end + 1)]
    depths = [folder/'depth'/f'{i:06d}.png' for i in range(start, end + 1)]
    colors, depth, intrinsic = load_window(images, depths, settings, 'cpu')
    poses = body_poses(motion[start:end + 1], True)
    kinv, ext, relative = camera_projection_matrices(poses, intrinsic)
    reference = labels[start:end + 1, 1:]
    heading = np.pi/2 - reference[:, 2]
    odom = np.column_stack([reference[:, 1], -reference[:, 0], np.zeros((len(reference), 3)),
                           np.sin(-heading/2), np.cos(-heading/2)])
    return dict(sequence=sequence, first_frame=start, last_frame=end, colors=colors,
                depth=depth, frames=[ProjectionFrame(kinv, ext, t) for t in relative],
                odom=torch.from_numpy(odom), reference=reference, heading=heading,
                input_sha256=hashes)


def finish_cpu_sample(model, sample):
    """输入CPU样本，在主线程裁监督遥感图块，输出原训练接口及锁页张量；不改地图先验。"""
    result = {k: v for k, v in sample.items() if k not in ['reference', 'heading']}
    size = model.settings['grid_size'][:2]
    aerial = []
    for row, angle in zip(sample['reference'], sample['heading']):
        chip = model.aero_bev.extract_chip_from_en(row[0], row[1], angle,
                                                mode='3DoF_Multi', override_size=size)
        if chip is None or chip.shape[:2] != tuple(size):
            raise ValueError('Native aerial chip outside available map; no silent dropping')
        aerial.append(torch.from_numpy(chip.copy()).unsqueeze(0))
    result['aerial'] = torch.stack(aerial)
    for key in ['colors', 'depth', 'odom', 'aerial']:
        result[key] = result[key].pin_memory()
    return result


class OrderedDecode:
    """输入窗口列表与有限预取深度，后台只做CPU工作，严格按给定顺序返回，异常不跳过。"""

    def __init__(self, root, settings, jobs, workers=2, ahead=4):
        """输入任务、线程数与缓存窗数，创建有界任务队列，无CUDA调用及随机数消耗。"""
        if workers < 1 or ahead < workers:
            raise ValueError('Require ahead >= workers >= 1')
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='bevloc-decode')
        self.pending = deque()
        self.jobs = iter(jobs)
        self.root, self.settings = root, settings
        for _ in range(ahead):
            self._submit()

    def _submit(self):
        """无输入，将下一固定任务加入有界队列；任务耗尽时不补入。"""
        job = next(self.jobs, None)
        if job is not None:
            self.pending.append(self.pool.submit(decode_window, self.root, self.settings, job))

    def __iter__(self):
        """无输入，返回当前有序迭代器。"""
        return self

    def __next__(self):
        """无输入，按提交顺序返回下一CPU样本；解码失败直接向主线程抛出。"""
        if not self.pending:
            raise StopIteration
        future = self.pending.popleft()
        result = future.result()
        self._submit()
        return result

    def close(self):
        """无输入，取消未开始的任务并等待在途CPU读取结束，无返回值。"""
        self.pool.shutdown(wait=True, cancel_futures=True)


class CudaWindows:
    """输入模型和任务，组合有界CPU预取、锁页内存与独立CUDA传输流，输出原接口GPU样本。"""

    def __init__(self, model, root, jobs, workers=2, ahead=4):
        """输入模型、根目录和任务，预载一窗；始终仅使用当前CUDA设备。"""
        self.model = model
        self.cpu = OrderedDecode(root, model.settings, jobs, workers, ahead)
        self.stream = torch.cuda.Stream()
        self.staging = None
        self.ready = None
        try:
            self._preload()
        except BaseException:
            self.close()
            raise

    def _preload(self):
        """无输入，在主线程完成图块，再在传输流上传下一窗，保留锁页源直到传输完成。"""
        item = next(self.cpu, None)
        if item is None:
            self.staging = self.ready = None
            return
        item = finish_cpu_sample(self.model, item)
        self.staging = item
        self.ready = item.copy()
        with torch.cuda.stream(self.stream):
            for key in ['colors', 'depth', 'odom', 'aerial']:
                self.ready[key] = item[key].to('cuda', non_blocking=True)

    def __iter__(self):
        """无输入，返回GPU窗口迭代器。"""
        return self

    def __next__(self):
        """无输入，等待当前窗传输并预取下一窗，返回可在计算流安全使用的样本。"""
        if self.ready is None:
            raise StopIteration
        current = torch.cuda.current_stream()
        current.wait_stream(self.stream)
        result = self.ready
        for key in ['colors', 'depth', 'odom', 'aerial']:
            result[key].record_stream(current)
        self._preload()
        return result

    def close(self):
        """无输入，释放CPU任务队列并等待传输流，异常时也不遗留后台加载。"""
        self.cpu.close()
        self.stream.synchronize()
        self.staging = self.ready = None
