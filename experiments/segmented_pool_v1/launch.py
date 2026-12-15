"""固定FP32分组归约候选：独占速度→四种子完整验证→原协议22场景双次验收。"""
import concurrent.futures
import csv
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import yaml
from common import PROJECT,EXPERIMENT,sha256,save_json

OUT=PROJECT/'outputs/segmented_pool_v1'
ARCHIVE=PROJECT/'outputs/final/segmented_pool_v1'
LOCK=threading.RLock();STOP=threading.Event();CHILDREN={}


def gpu_pids(gpu):
    """输入物理卡号，返回计算进程ID，用于独占计时审计，不结束其他任务。"""
    uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True).splitlines()
    return [int(p[0]) for line in lines if len(p:=line.split(','))==2 and p[1].strip()==uuid and p[0].strip().isdigit()]


def stop_children():
    """停止本队列直接创建的进程组，不触及其他训练、测评或用户进程。"""
    STOP.set()
    with LOCK:
        for child in CHILDREN.values():
            if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)


def cancel(signum,frame):
    """输入终止信号，结束当前队列并保持已生成的结果。"""
    stop_children();raise KeyboardInterrupt(signum)


def compare_validation(first,second):
    """输入两遍同模式验证结果，排除耗时后比较全部轨迹字段，并检查运行环境相同。"""
    a=json.loads((first/'evaluation_summary.json').read_text());b=json.loads((second/'evaluation_summary.json').read_text())
    if a['status']!='completed' or b['status']!='completed' or a['scene_order']!=b['scene_order']:raise ValueError('Incomplete repetition')
    for scene in a['scene_order']:
        with (first/scene/'trajectory.csv').open() as f:rows_a=list(csv.DictReader(f))
        with (second/scene/'trajectory.csv').open() as f:rows_b=list(csv.DictReader(f))
        for rows in (rows_a,rows_b):
            for row in rows:row.pop('core_seconds',None)
        if rows_a!=rows_b:raise ValueError('Non-repeatable validation trajectory')
    x,y=[json.loads(p.with_suffix('.runtime.json').read_text()) for p in (first,second)]
    for d in (x,y):d.pop('command',None)
    if x!=y or not x.get('evaluation_completed'):raise ValueError('Non-repeatable runtime')


def accuracy(base,candidate):
    """输入场景到指标映射，检查预定总体、尾部和逐轨迹精度门槛。"""
    if set(base)!=set(candidate):raise ValueError('Different scenes')
    if any(base[s]['frames']!=candidate[s]['frames'] or candidate[s]['coverage']!=1 for s in base):raise ValueError('Incomplete frames')
    b=statistics.mean(m['ate_rmse_m'] for m in base.values());c=statistics.mean(m['ate_rmse_m'] for m in candidate.values())
    bp=statistics.mean(m['translation_p95_m'] for m in base.values());cp=statistics.mean(m['translation_p95_m'] for m in candidate.values())
    checks=dict(ate=c<=b*1.02,p95=cp<=bp*1.05,individual=all(candidate[s]['ate_rmse_m']<=max(m['ate_rmse_m']*1.2,m['ate_rmse_m']+.5) for s,m in base.items()))
    return dict(passed=all(checks.values()),checks=checks,baseline_mean_ate_m=b,candidate_mean_ate_m=c,baseline_mean_p95_m=bp,candidate_mean_p95_m=cp,relative_ate_change=c/b-1)


def main():
    """无输入，锁定一个候选及数据来源，完成全部验收或在首个失败门槛结束。"""
    OUT.mkdir(exist_ok=False);ARCHIVE.mkdir(exist_ok=False)
    config=json.loads((EXPERIMENT/'config.json').read_text())
    record=json.loads((PROJECT/'configs/deterministic_baselines_v2.yaml').read_text())
    if record['status']!='frozen_repeat_verified':raise ValueError('Unfrozen baseline')
    sources={str(PROJECT/p):h for p,h in record['source_sha256'].items()}
    sources.update({str(p):sha256(p) for p in EXPERIMENT.iterdir() if p.is_file() and p.suffix in ['.py','.json','.md']})
    for p,digest in sources.items():
        if sha256(p)!=digest:raise ValueError(f'Changed source {p}')
        dest=ARCHIVE/'source_snapshot'/Path(p).relative_to(PROJECT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    for key in ('base_checkpoint','map','manifest','splits'):
        if sha256(config[key])!=config[key+'_sha256']:raise ValueError(f'Changed {key}')
    plan=yaml.safe_load((PROJECT/'reproduction/bev_patch_run_plan.yaml').read_text())
    plan.update(checkpoint=config['base_checkpoint'],checkpoint_sha256=config['base_checkpoint_sha256'],map=config['map'],map_sha256=config['map_sha256'])
    plan_path=ARCHIVE/'run_plan.yaml';plan_path.write_text(yaml.safe_dump(plan,sort_keys=False))
    sources[str(plan_path)]=sha256(plan_path)
    probe=PROJECT/'outputs/segmented_pool_probe_v1'
    shutil.copytree(probe,ARCHIVE/'probe')
    protocol=dict(config=config,source_sha256=sources,baseline_registry=record,probe_sha256=sha256(probe/'results.json'),triton=importlib.metadata.version('triton'),
        kernel='stable_argsort_fixed_128_rows_32_channels_num_warps4_fp_fusion_false_no_atomic_add',baseline_byte_identity_claimed=False,own_repeat_byte_identity_required=True)
    save_json(ARCHIVE/'protocol.json',protocol)
    state=dict(status='benchmark',pid=os.getpid(),jobs=[],source_sha256=sources)
    save_json(OUT/'state.json',state)
    signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)

    def finish(reason,accepted=False,**evidence):
        """保存接受或拒绝的完整结论，绝不覆盖原六组冻结注册表。"""
        status='accepted_acceleration_repeat_verified' if accepted else 'completed_not_accepted'
        result=dict(status=status,reason=reason,**evidence)
        save_json(OUT/'results.json',result);save_json(ARCHIVE/'status.json',result)
        save_json(PROJECT/'configs/segmented_pool_v1.json',dict(status=status,protocol=str(ARCHIVE/'protocol.json'),evaluation=str(OUT),reason=reason))
        state.update(status='completed',accepted=accepted,reason=reason);save_json(OUT/'state.json',state)

    def run(name,gpu,script,args,exclusive=False):
        """在指定卡运行新目录任务，核验源码、环境及外来进程；最多等30分钟，不抢占。"""
        for p,h in sources.items():
            if sha256(p)!=h:raise ValueError(f'Changed source {p}')
        job=dict(name=name,gpu=gpu,status='waiting_gpu',exclusive=exclusive)
        with LOCK:state['jobs'].append(job);save_json(OUT/'state.json',state)
        deadline=time.monotonic()+1800
        while not STOP.is_set():
            free=float(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())/1024
            if free>=10 and (not exclusive or not gpu_pids(gpu)):break
            if time.monotonic()>deadline:raise RuntimeError('GPU availability timeout')
            STOP.wait(5)
        if STOP.is_set():raise RuntimeError('Cancelled')
        directory=OUT/name
        command=[sys.executable,str(PROJECT/'scripts/deterministic_runtime.py'),'--record',str(directory.with_suffix('.runtime.json')),'--',str(script),'--output',str(directory),*args]
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',TRITON_CACHE_DIR=str(PROJECT/'.cache/triton'))
        foreign=set()
        with directory.with_suffix('.log').open('x') as log:
            with LOCK:
                if STOP.is_set():raise RuntimeError('Cancelled')
                child=subprocess.Popen(command,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                CHILDREN[name]=child;job.update(status='running',pid=child.pid,command=command,started=time.time());save_json(OUT/'state.json',state)
            while child.poll() is None:
                if exclusive:
                    for pid in gpu_pids(gpu):
                        try:owned=os.getpgid(pid)==child.pid
                        except ProcessLookupError:continue
                        if not owned:foreign.add(pid)
                if STOP.wait(1):
                    if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
                    child.wait();raise RuntimeError('Cancelled')
            rc=child.returncode
        with LOCK:
            CHILDREN.pop(name,None);job.update(status='completed' if rc==0 else 'failed',returncode=rc,finished=time.time(),foreign_gpu_pids=sorted(foreign));save_json(OUT/'state.json',state)
        if rc:raise RuntimeError(f'{name} exited {rc}')
        runtime=json.loads(directory.with_suffix('.runtime.json').read_text())
        if not runtime.get('evaluation_completed') or not runtime['deterministic_algorithms']:raise ValueError('Unverified runtime')
        if exclusive and foreign:raise RuntimeError(f'Benchmark contaminated: {foreign}')
        return directory

    def validate(name,gpu,mode,seed=42,prefix=False):
        """按原验证协议运行完整9条或固定首条512帧；两执行方式保持全部其他参数一致。"""
        args=['--config',str(EXPERIMENT/'config.json'),'--variant','baseline','--policy','every','--role','all_validation','--seed',str(seed),'--gpu-memory-gib','8','--execution',mode,'--max-frames','512' if prefix else '0']
        if prefix:args+=['--max-scenes','1']
        return run(name,gpu,EXPERIMENT/'evaluate.py',args,prefix)

    def formal(name,mode='segmented',gate=False,original=False):
        """正式22场景沿用原顺序和跨场景状态，eager控制模式只检查新入口恒等性。"""
        args=['--config',str(plan_path),'--profile','author_defaults','--dataset-root',config['dataset_root'],'--input-manifest',record['input_manifest'],'--allow-shared-gpu','--gpu-memory-gib','8']
        if not original:args+=['--execution',mode]
        if gate:args+=['--first-scenes','2','--max-frames','128']
        return run(name,0,PROJECT/'scripts/run_bev_paper_config.py' if original else EXPERIMENT/'evaluate22.py',args)

    def pair(seed,gpu):
        """同卡固定种子完成eager和分组归约的全验证集，并独立检查每个种子的精度门槛。"""
        metrics={}
        for mode in ('eager','segmented'):
            path=validate(f'validation_s{seed}_{mode}',gpu,mode,seed)
            summary=json.loads((path/'evaluation_summary.json').read_text())
            if summary['status']!='completed' or summary['frames']!=10760 or not all(j['metrics']['full_scene'] for j in summary['jobs']):raise ValueError('Incomplete validation')
            metrics[mode]={j['scene']:j['metrics'] for j in summary['jobs']}
        result=dict(seed=seed,gpu=gpu,gate=accuracy(metrics['eager'],metrics['segmented']),metrics=metrics)
        save_json(OUT/f'validation_s{seed}.json',result);return result

    try:
        initial=json.loads((probe/'results.json').read_text())
        if initial['status']!='completed' or not initial['all_tensor_repeats_exact'] or initial['model_only_speedup']<1.2:finish('model_probe_failed');return
        timings={'eager':[],'segmented':[]};paths={'eager':[],'segmented':[]}
        cold={}
        for i,mode in enumerate(('eager','segmented','segmented','eager')):
            path=validate(f'benchmark_{i}_{mode}',0,mode,prefix=True);paths[mode].append(path)
            summary=json.loads((path/'evaluation_summary.json').read_text());scene=summary['scene_order'][0]
            with (path/scene/'timing.csv').open() as f:rows=list(csv.DictReader(f))
            if len(rows)!=512:raise ValueError('Incomplete speed benchmark')
            timings[mode]+=[float(r['frame_wall_seconds']) for r in rows if int(r['frame'])>=64]
            cold[path.name]=summary['jobs'][0]['metrics']['scene_wall_seconds']
        for mode in paths:compare_validation(*paths[mode])
        performance=dict(online_speedup=statistics.mean(timings['eager'])/statistics.mean(timings['segmented']),eager_seconds=statistics.mean(timings['eager']),segmented_seconds=statistics.mean(timings['segmented']),excluded_warmup_frames=64,frames_per_mode=len(timings['eager']),scene_wall_including_first_call_seconds=cold,excludes_offline_depth_and_vo=True,exclusive_gpu=True)
        save_json(OUT/'benchmark.json',performance)
        if performance['online_speedup']<1.2:finish('online_speedup_below_1p2',performance=performance);return
        state['status']='four_seed_full_validation';save_json(OUT/'state.json',state)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(pair,42+i,i) for i in range(4)]
            try:validation=[f.result() for f in futures]
            except BaseException:stop_children();raise
        save_json(OUT/'validation_results.json',validation)
        if not all(r['gate']['passed'] for r in validation):finish('validation_accuracy_failed',performance=performance,gates=[r['gate'] for r in validation]);return
        state['status']='formal_gates';save_json(OUT/'state.json',state)
        spec=importlib.util.spec_from_file_location('original_formal_compare',PROJECT/'scripts/launch_deterministic_evaluation.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        a=formal('control_original128',original=True,gate=True);b=formal('control_eager128',mode='eager',gate=True)
        scenes=record['scene_order'][:2]
        for scene in scenes:
            for name in ['pf_traj.csv','diagnostics.csv']:
                if sha256(a/scene/name)!=sha256(b/scene/name):raise ValueError('Original runner identity failed')
        save_json(OUT/'runner_identity.json',dict(exact=True,scenes=scenes,frames_per_scene=128))
        a=formal('candidate_gate1',gate=True);b=formal('candidate_gate2',gate=True)
        save_json(OUT/'gate_repeat.json',module.compare_runs(a,b,'bev-patch-bf',scenes,{s:128 for s in scenes}))
        state['status']='full22';save_json(OUT/'state.json',state)
        first=formal('full_run1');second=formal('full_run2')
        base=PROJECT/'outputs/final/deterministic_baselines_v2/results/bev_patch_bf_none'
        baseline={s:json.loads((base/s/'metrics.json').read_text()) for s in record['scene_order']}
        candidate={s:json.loads((first/s/'metrics.json').read_text()) for s in record['scene_order']}
        proof=module.compare_runs(first,second,'bev-patch-bf',record['scene_order'],{s:m['frames'] for s,m in baseline.items()})
        for s in record['scene_order']:
            if candidate[s]['observation_count']!=candidate[s]['frames']:raise ValueError('Visual observations were skipped')
            if sha256(first/s/'observation_schedule.csv')!=sha256(second/s/'observation_schedule.csv'):raise ValueError('Different observation schedule')
        save_json(ARCHIVE/'repeat_verification.json',proof)
        gate=accuracy(baseline,candidate);save_json(OUT/'all22_comparison.json',dict(baseline=baseline,candidate=candidate,gate=gate))
        if not gate['passed']:finish('all22_accuracy_failed',performance=performance,all22_gate=gate);return
        shutil.copytree(first,ARCHIVE/'results');shutil.copyfile(first.with_suffix('.runtime.json'),ARCHIVE/'runtime.json')
        finish('all_predeclared_gates_passed',True,performance=performance,all22_gate=gate,validation_gates=[r['gate'] for r in validation])
    except BaseException as error:
        stop_children();state.update(status='failed',error=repr(error));save_json(OUT/'state.json',state)
        save_json(ARCHIVE/'status.json',dict(status='failed_not_accepted',error=repr(error)));raise


if __name__=='__main__':main()
