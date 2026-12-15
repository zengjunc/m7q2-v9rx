"""检查共享显存预算拒绝超额、正确设置逻辑设备；不触发真实CUDA分配。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from geofusion.utils.gpu_budget import configure_gpu_budget


def test_shared_budget_reserves_headroom(monkeypatch):
    """输入20GiB空闲和8GiB预算，在24GiB设备上仅设置三分之一分配器份额。"""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    with patch('geofusion.utils.gpu_budget.subprocess.check_output',return_value='20480\n'), \
         patch('torch.cuda.get_device_properties',return_value=SimpleNamespace(total_memory=24*2**30)), \
         patch('torch.cuda.set_per_process_memory_fraction') as setter,patch('torch.cuda.reset_peak_memory_stats'):
        report=configure_gpu_budget(0,8)
        setter.assert_called_once_with(1/3,0)
        assert report['initial_free_gib']==20 and report['reserve_gib']==2


def test_insufficient_free_memory_does_not_allocate(monkeypatch):
    """输入9GiB空闲，拒绝8GiB预算加2GiB余量，不触发CUDA初始化。"""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    with patch('geofusion.utils.gpu_budget.subprocess.check_output',return_value='9216\n'), \
         patch('torch.cuda.get_device_properties') as properties:
        with pytest.raises(RuntimeError,match='require'):
            configure_gpu_budget(0,8)
        properties.assert_not_called()


def test_physical_device_mapping_must_match(monkeypatch):
    """物理设备与逻辑可见设备不符时拒绝限额，避免对错误GPU作出余量判断。"""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','1')
    with patch('geofusion.utils.gpu_budget.subprocess.check_output',return_value='20480\n'):
        with pytest.raises(ValueError,match='differ'):
            configure_gpu_budget(0,8)
