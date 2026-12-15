"""真实验证传感器上的分组归约逐张量误差和重复性检查和固定输入热态性能诊断。"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from common import PROJECT,load_experiment,configure_runtime,load_base_model,split_roles,save_json,prepare_output
from pooling import SegmentedModel


def main():
    """仅用验证集16个均匀帧检查新输入是否生效，输出精确一致性与模块级耗时。"""
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    config=load_experiment(Path(__file__).parent/'config.json')
    configure_runtime('cuda',18,42)
    output=prepare_output(args.output,config)
    from dataset.tartandrive import TartanDriveSequence
    from geotiff.handler import AerialReframer
    from utils.io import image_to_tensor,normalize_image_tensor
    from run_bev_paper_config import OfficialSensors
    from torch.utils.data import default_collate
    from particle_filter import ParticleFilter
    import yaml
    seqconfig=yaml.safe_load((PROJECT/'external/bev-patch-pf/config/sequence/tartandrive.yaml').read_text())
    scene=split_roles(config)['tune'][0]
    sequence=TartanDriveSequence(config['dataset_root'],scene,ground_image_resize=seqconfig['ground_image_resize'],aerial_image_resize=seqconfig['aerial_image_resize'],geo_tiff_path=config['map'],augment=False,sample_poses=False)
    sensors=OfficialSensors(sequence)
    base=load_base_model(config,'cuda');candidate=SegmentedModel(base).eval()
    parameters=yaml.safe_load((PROJECT/'external/bev-patch-pf/config/run_pf.yaml').read_text())['run']
    pf=ParticleFilter(base,**parameters);pf.initialize(sequence.poses[0,1:4],init_noise_sigma=np.array(parameters['init_noise_sigma']))
    prior=pf.pose.copy()
    rows=[]
    with torch.inference_mode():
        for i in np.unique(np.linspace(0,len(sequence)-1,min(16,len(sequence)),dtype=int)):
            frame=default_collate([sensors[int(i)]])
            assert not any(k.startswith('gt_') for k in frame)
            # 固定首帧先验的网络等价诊断；不声称这是一条闭环定位轨迹。
            reframer=AerialReframer.from_query_coords(sequence.geo_handler,prior,out_size=seqconfig['aerial_image_resize'])
            aer=normalize_image_tensor(image_to_tensor(reframer.crop_image(),device='cuda'),image_type='aerial').unsqueeze(0)
            poses=torch.from_numpy(reframer.to_uvr(np.array([[p.x,p.y,p.theta] for p in pf.particles]))).cuda().unsqueeze(0)
            info={k:v.cuda() for k,v in frame['info'].items()};info['resolution']=torch.tensor([sequence.geo_handler.resolution],device='cuda')
            inputs=(frame['ground_image'].cuda(),frame['ground_depth'].cuda(),aer,info,poses)
            expected=base(*inputs)
            actual=candidate(*inputs)
            again=candidate(*inputs)
            repeated={k:torch.equal(actual[k],again[k]) for k in actual}
            if not all(repeated.values()):raise ValueError('Non-repeatable pooling output')
            checks={k:torch.equal(expected[k],actual[k]) for k in expected}
            errors={k:float((expected[k]-actual[k]).abs().max()) for k in expected if not checks[k]}
            rows.append(dict(frame=int(i),equal=all(checks.values()),fields=checks,max_abs_error=errors))
            save_json(output/'tensor_checks.json',dict(scene=scene,checks=rows))
            if errors.get('score',0)>.001 or errors.get('uncertainty',0)>.001 or not checks['bev_mask']:raise ValueError(f'Numerical gate failed: {errors}')
            del expected,actual,again
        blocks={}
        events={}
        names=['gnd_backbone','gnd_upernet','bev_mapper','bev_encoder','aer_backbone','aer_decoder','patch_sampler','head']
        def before(name,module,arguments):
            """模块开始时记录GPU事件，返回空值，不修改输入。"""
            start=torch.cuda.Event(enable_timing=True);start.record();events[name]=start
        def after(name,module,arguments,result):
            """模块结束时记录GPU事件，返回空值，不改变输出。"""
            end=torch.cuda.Event(enable_timing=True);end.record();blocks.setdefault(name,[]).append((events[name],end))
        hooks=[]
        from functools import partial
        for name in names:
            module=getattr(base,name);hooks.append(module.register_forward_pre_hook(partial(before,name)));hooks.append(module.register_forward_hook(partial(after,name)))
        for _ in range(10):base(*inputs)
        torch.cuda.synchronize()
        profile={k:float(np.mean([a.elapsed_time(b) for a,b in v])) for k,v in blocks.items()}
        for hook in hooks:hook.remove()
        times={'eager':[],'segmented':[]}
        for mode in ['eager','segmented','segmented','eager']:
            model=base if mode=='eager' else candidate
            for _ in range(5):model(*inputs)
            torch.cuda.synchronize()
            started=time.perf_counter()
            for _ in range(40):model(*inputs)
            torch.cuda.synchronize();times[mode].append((time.perf_counter()-started)/40)
        result=dict(status='completed',all_tensor_checks_exact=all(r['equal'] for r in rows),all_tensor_repeats_exact=True,scene=scene,sampled_frames=len(rows),module_gpu_ms=profile,
            model_seconds=times,model_only_speedup=float(np.mean(times['eager'])/np.mean(times['segmented'])),reduction_precision='FP32',
            gpu_peak_bytes=torch.cuda.max_memory_allocated(),scope='real_validation_inputs_model_only_fixed_prior_not_closed_loop_or_end_to_end_speed')
        save_json(output/'results.json',result);print(json.dumps(result))


if __name__=='__main__':main()
