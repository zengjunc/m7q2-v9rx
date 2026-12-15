#!/usr/bin/env python3
"""等待原BEVLoc完整轮次落盘，自动在GPU0切换已通过真实对照的预取续训；不操作Loc²。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'scripts'))
from run_bevloc_author_baseline import save, sha, utc


def identity(pid):
    """输入进程号，返回命令行和内核启动计时，防止误操作复用PID。"""
    path = Path('/proc')/str(pid)
    command = (path/'cmdline').read_bytes().decode().replace('\0', ' ')
    fields = (path/'stat').read_text().rsplit(')', 1)[1].split()
    return command, fields[19]


def active(pid, expected):
    """输入PID和已记录身份，输出进程是否仍存活且身份相同；僵尸视为退出。"""
    try:
        return identity(pid) == expected and Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def main():
    """输入旧目录、新目录和对照报告，等待下一完整断点后恢复所有训练状态并监视新任务。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--immediate', action='store_true', help='用户授权舍弃未存档轮次，立即从上一完整断点切换')
    args = parser.parse_args()
    args.queue.mkdir(parents=True, exist_ok=True)
    lock = (args.queue/'workflow.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.output.exists():
        raise FileExistsError('Acceleration output already exists')
    evidence = json.loads((args.benchmark/'state.json').read_text())
    if evidence['status'] != 'completed' or not evidence['accepted']:
        raise ValueError('Requires faster real training with matching inputs/losses/updates')
    state = json.loads((args.previous/'state.json').read_text())
    pid = state['pid']
    expected = identity(pid)
    if 'test/scripts/train_bevloc_paper.py ' not in expected[0]:
        raise ValueError('Unexpected original process')
    initial_epochs = state['completed_epochs']
    paths = [PROJECT/'scripts/train_bevloc_paper_accelerated.py', PROJECT/'scripts/bevloc/prefetch.py']
    hashes = {str(p):sha(p) for p in paths}
    report = dict(status='stopping_original' if args.immediate else 'waiting_for_complete_epoch', pid=os.getpid(), original_pid=pid,
                  wait_after_completed_epochs=initial_epochs, previous=str(args.previous.resolve()),
                  output=str(args.output.resolve()), benchmark=str(args.benchmark.resolve()),
                  benchmark_speedup=evidence['speedup'], source_sha256=hashes, gpu=0,
                  test_access=False, started_utc=utc())
    save(args.queue/'state.json', report)
    original_paused = False
    try:
        while True:
            state = json.loads((args.previous/'state.json').read_text())
            if args.immediate or state['completed_epochs'] > initial_epochs:
                break
            if not active(pid, expected) or state['status'] in ['failed','stopped','completed']:
                raise RuntimeError('Original training stopped before the requested safe boundary')
            report.update(original_epoch=state.get('epoch'), original_status=state['status'],
                          original_completed_windows=state.get('completed_windows'), updated_utc=utc())
            save(args.queue/'state.json', report)
            time.sleep(2)
        if not active(pid, expected):
            raise RuntimeError('Original process identity changed')
        os.kill(pid, signal.SIGSTOP)
        original_paused = True
        # 完整落盘事件由原state报告；SIGSTOP防止后续轮次覆盖断点。
        curves = json.loads((args.previous/'curves.json').read_text())
        if curves[-1]['epoch'] != state['completed_epochs']:
            raise ValueError('Checkpoint boundary and curves disagree')
        for name, digest in hashes.items():
            if sha(Path(name)) != digest:
                raise ValueError('Accelerated implementation changed after acceptance')
        checkpoint = args.previous/'last.pt'
        report.update(status='switching', resume_epoch=state['completed_epochs'],
                      resume_checkpoint_sha256=sha(checkpoint), boundary_state=state,
                      note=('User authorized immediate switch: discard the interrupted epoch updates and replay from last complete checkpoint.' if args.immediate else 'Original may begin a few uncheckpointed next-epoch steps before the 2s poll; those are replayed from the full epoch checkpoint.'),
                      updated_utc=utc())
        save(args.queue/'state.json', report)
        os.kill(pid, signal.SIGINT)
        os.kill(pid, signal.SIGCONT)
        original_paused = False
        deadline = time.monotonic()+120
        while active(pid, expected):
            if time.monotonic()>deadline:
                raise RuntimeError('Original did not exit; refusing a competing training launch')
            time.sleep(1)
        deadline = time.monotonic()+60
        while True:
            used = float(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
            if used <= 512:
                break
            if time.monotonic() > deadline:
                raise RuntimeError('GPU0 did not become free after original exited')
            time.sleep(1)
        base = PROJECT.parent/'bev/m7q2-v9rx/.env-bevloc'
        env = os.environ.copy()
        env.update(LD_LIBRARY_PATH=str(base/'lib'), PROJ_DATA=str(base/'share/proj'),
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4', PYTORCH_ALLOC_CONF='expandable_segments:True')
        command = [str(base/'bin/python'),str(PROJECT/'scripts/train_bevloc_paper_accelerated.py'),
                   '--output',str(args.output.resolve()),'--preflight',state['preflight'],
                   '--epochs',str(state['epochs']),'--resume',str(checkpoint.resolve()),
                   '--workers','2','--ahead','4']
        with (args.queue/'training.log').open('a') as log:
            child = subprocess.Popen(command, env=env, cwd=PROJECT.parent, stdout=log, stderr=subprocess.STDOUT)
            report.update(status='training', child_pid=child.pid, command=command, updated_utc=utc())
            save(args.queue/'state.json',report)
            result = child.wait()
        report.update(status='completed' if result==0 else 'failed', exit_code=result, updated_utc=utc())
        save(args.queue/'state.json',report)
    except BaseException as error:
        report.update(status='failed', error=repr(error), updated_utc=utc())
        save(args.queue/'state.json', report)
        raise
    finally:
        if original_paused and active(pid, expected):
            os.kill(pid, signal.SIGCONT)


if __name__ == '__main__':
    main()
