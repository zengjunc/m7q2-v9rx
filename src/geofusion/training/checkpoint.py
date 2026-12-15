"""保存整轮训练状态，避免断点续训重置优化器和随机采样。"""
import random
from pathlib import Path
import numpy as np
import torch


def capture_rng(generator=None, rng=None):
    """输入可选独立采样器，输出 Python、NumPy、Torch 与 CUDA 随机状态字典。"""
    state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state())
    if torch.cuda.is_initialized():state['cuda']=torch.cuda.get_rng_state_all()
    if generator is not None:state['generator']=generator.get_state()
    if rng is not None:state['rng']=rng.bit_generator.state
    return state


def restore_rng(state,generator=None,rng=None):
    """输入保存的随机状态和可选采样器，原位恢复；不返回值。"""
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state:torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])
    if generator is not None:generator.set_state(state['generator'].cpu())
    if rng is not None:rng.bit_generator.state=state['rng']


def atomic_save(state,path):
    """输入训练状态和目标路径，通过同目录临时文件原子更新 checkpoint；不返回值。"""
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(state,temporary);temporary.replace(path)


def validate_resume(previous,current,keys):
    """输入新旧训练参数和必须固定的字段，若数据或超参数发生变化则拒绝续训。"""
    changed=[key for key in keys if previous.get(key)!=current.get(key)]
    if changed:raise ValueError('Resume protocol changed: '+', '.join(changed))
