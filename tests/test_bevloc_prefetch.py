"""验证预取顺序、读取异常与进程身份保护，不将单元测试作为定位精度结果。"""
import os
from pathlib import Path
import sys
import threading

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/bevloc')]
import prefetch
from switch_bevloc_prefetch import identity, active


def test_ordered_decode_preserves_jobs_and_loads_once(monkeypatch):
    """输入刻意乱序完成的解码任务，确认每窗只读取一次且返回顺序与训练顺序一致。"""
    gate = threading.Event()
    visits = []

    def decode(root, settings, job):
        """输入模拟窗口，先完成第二窗以检查迭代器仍按原顺序返回。"""
        visits.append(job)
        if job == 0:
            assert gate.wait(5)
        if job == 1:
            gate.set()
        return job

    monkeypatch.setattr(prefetch, 'decode_window', decode)
    loader = prefetch.OrderedDecode(None, {}, range(8), workers=2, ahead=4)
    try:
        assert list(loader) == list(range(8))
        assert sorted(visits) == list(range(8))
    finally:
        loader.close()


def test_decode_failure_is_not_silently_dropped(monkeypatch):
    """输入损坏窗口的读取异常，确认训练收到原异常，而非跳过或用其它样本替代。"""
    def decode(root, settings, job):
        """输入模拟窗口，对损坏窗口抛出异常。"""
        if job == 1:
            raise OSError('broken depth')
        return job

    monkeypatch.setattr(prefetch, 'decode_window', decode)
    loader = prefetch.OrderedDecode(None, {}, range(3), workers=2, ahead=2)
    try:
        assert next(loader) == 0
        with pytest.raises(OSError, match='broken depth'):
            next(loader)
    finally:
        loader.close()


def test_empty_jobs_and_queue_bound():
    """输入空任务或无效缓存深度，确认空集正常结束且拒绝无界配置误用。"""
    loader = prefetch.OrderedDecode(None, {}, [], workers=1, ahead=1)
    try:
        assert list(loader) == []
    finally:
        loader.close()
    with pytest.raises(ValueError):
        prefetch.OrderedDecode(None, {}, [], workers=3, ahead=2)


def test_process_identity_uses_start_time():
    """输入当前PID及伪造启动时刻，确认切换器不会将复用PID当作旧训练。"""
    pid = os.getpid()
    command, start = identity(pid)
    assert active(pid, (command, start))
    assert not active(pid, (command, str(int(start)+1)))
