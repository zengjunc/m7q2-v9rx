"""按实际空闲显存限制本进程CUDA分配器；额外余量用于CUDA上下文及其他进程波动。"""
import os
import subprocess


def configure_gpu_budget(gpu, budget_gib, reserve_gib=2.):
    """输入物理GPU与GiB预算，核对当前余量后设置逻辑cuda:0分配上限，返回可审计策略。"""
    import torch
    if budget_gib <= 0 or reserve_gib < 0:
        raise ValueError('Expected positive memory budget and nonnegative reserve')
    report = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                     '--format=csv,noheader,nounits'], text=True)
    free_gib = float(report.strip()) / 1024
    if free_gib < budget_gib + reserve_gib:
        raise RuntimeError(f'GPU{gpu}: {free_gib:.2f}GiB free, require {budget_gib}+{reserve_gib}GiB reserve')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', str(gpu)).split(',')
    if visible[0] != str(gpu):
        raise ValueError('Physical GPU and first CUDA_VISIBLE_DEVICES entry differ')
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = budget_gib * 2**30 / total
    if not 0 < fraction <= 1:
        raise ValueError('Budget exceeds device capacity')
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.cuda.reset_peak_memory_stats(0)
    return dict(physical_gpu=str(gpu), allocator_budget_gib=budget_gib, reserve_gib=reserve_gib,
                initial_free_gib=free_gib, allocator_fraction=fraction)
