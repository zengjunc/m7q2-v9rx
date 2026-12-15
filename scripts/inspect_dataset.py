#!/usr/bin/env python3
"""只读审计 TartanDrive2；输出实际清单和数据报告。"""
import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rasterio
import yaml

PROJECT = Path(__file__).resolve().parents[1]


def run(command):
    """输入命令列表，输出退出码与文本；不修改被审计数据。"""
    result = subprocess.run(command, capture_output=True, text=True)
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def stats(values):
    """输入数值数组，输出有限值的范围和分位数。"""
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(zip(["min", "p05", "median", "p95", "max"], map(float, np.percentile(values, [0, 5, 50, 95, 100])))) if values.size else None


def main():
    """输入 CLI 数据根目录，输出 JSON 清单、划分和 Markdown 审计报告。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/data/panzhaorui/TartanDrive2'))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    manifest = {"dataset": "TartanDrive2", "root": str(root), "audit_time": datetime.now().astimezone().isoformat(), "read_only": True, "sequences": [], "maps": [], "blockers": []}
    ds_cfg = yaml.safe_load((PROJECT / 'external/bev-patch-pf/config/dataset/tartandrive.yaml').read_text())
    splits = {"source": "official config/dataset/tartandrive.yaml", "train": ds_cfg['train_scenes'], "validation": ds_cfg['val_scenes'], "test_seen": ds_cfg['test_intra_scenes'], "test_unseen": ds_cfg['test_cross_scenes']}
    all_ids = sum([splits[k] for k in ['train', 'validation', 'test_seen', 'test_unseen']], [])
    if len(set(all_ids)) != len(all_ids):
        raise ValueError('Split overlap')
    (PROJECT / 'configs/splits/tartandrive2.yaml').write_text(yaml.safe_dump(splits, allow_unicode=True, sort_keys=False))
    for path in sorted(root.glob('*.tif*')):
        with rasterio.open(path) as ds:
            manifest['maps'].append({"path": str(path), "crs": str(ds.crs), "transform": list(ds.transform)[:6], "bounds": list(ds.bounds), "shape": [ds.height, ds.width, ds.count], "resolution": list(ds.res), "nodata": ds.nodata, "tags": ds.tags()})
    for seq in sorted(p for p in root.iterdir() if p.is_dir()):
        entry = {"sequence_id": seq.name, "files": sorted(p.name for p in seq.iterdir() if p.is_file()), "modalities": {}, "issues": [], "split": next((k for k in ['train','validation','test_seen','test_unseen'] if seq.name in splits[k]), 'unassigned')}
        for modality in ['color', 'left', 'right', 'depth', 'depth_foundation']:
            paths = sorted((seq / modality).glob('*.png'))
            info = {"count": len(paths), "first": paths[0].name if paths else None, "last": paths[-1].name if paths else None}
            if paths:
                indices = sorted(set([0, len(paths)//2, len(paths)-1]))
                samples = []
                for i in indices:
                    image = cv2.imread(str(paths[i]), cv2.IMREAD_UNCHANGED)
                    sample = {"file": paths[i].name, "readable": image is not None}
                    if image is not None:
                        sample.update(shape=list(image.shape), dtype=str(image.dtype))
                        if modality.startswith('depth'):
                            sample.update(raw_stats=stats(image[image > 0]), valid_fraction=float(np.mean(image > 0)))
                    samples.append(sample)
                info['samples'] = samples
            entry['modalities'][modality] = info
        timestamps = np.atleast_1d(np.loadtxt(seq/'timestamps.txt'))
        gt = np.atleast_2d(np.genfromtxt(seq/'odom.csv', delimiter=',', skip_header=1))
        entry['frames'] = len(timestamps)
        entry['timestamps'] = {"count":len(timestamps), "start":float(timestamps[0]), "end":float(timestamps[-1]), "strictly_increasing":bool(np.all(np.diff(timestamps)>0)), "dt_s":stats(np.diff(timestamps)), "gt_max_offset_s":float(np.max(np.abs(timestamps-gt[:,0]))) if len(timestamps)==len(gt) else None}
        entry['ground_truth'] = {"count":len(gt), "columns":(seq/'odom.csv').open().readline().strip(), "xy_range":[gt[:,1:3].min(0).tolist(),gt[:,1:3].max(0).tolist()], "yaw":stats(gt[:,3]), "finite":bool(np.isfinite(gt).all())}
        entry['map_coverage'] = {}
        for mapinfo in manifest['maps']:
            with rasterio.open(mapinfo['path']) as ds:
                inv = ~ds.transform
                col = inv.a*gt[:,1]+inv.b*gt[:,2]+inv.c
                row = inv.d*gt[:,1]+inv.e*gt[:,2]+inv.f
                entry['map_coverage'][Path(mapinfo['path']).name] = float(np.mean((col>=0)&(col<ds.width)&(row>=0)&(row<ds.height)))
        for name in ['pycuvslam.csv','pycuvslam_true.csv','lidar_odom.csv']:
            path = seq/name
            if path.exists():
                motion = np.atleast_2d(np.genfromtxt(path,delimiter=',',skip_header=1))
                entry[name] = {"count":len(motion), "finite":bool(np.isfinite(motion).all()), "timestamp_max_offset_s": float(np.max(np.abs(motion[:,0]-timestamps))) if len(motion)==len(timestamps) else None, "translation_range": np.ptp(motion[:,1:4],axis=0).tolist()}
        for mod in ['color','left','right','depth']:
            count = entry['modalities'][mod]['count']
            if count != len(timestamps):
                entry['issues'].append(f'{mod}: {count} != {len(timestamps)}')
        manifest['sequences'].append(entry)
    manifest['split_counts'] = {k:len(splits[k]) for k in ['train','validation','test_seen','test_unseen']}
    manifest['missing_sequences'] = sorted(set(all_ids)-{s['sequence_id'] for s in manifest['sequences']})
    manifest['depth_interpretation'] = {"encoding": "uint16; local generator writes depth_m * 1000", "scale_to_m": 0.001, "unit_status": "encoding supported by existing generator; original baseline/calibration provenance still requires verification", "rgb_registration": "not independently verified; stereo depth computed on left view, color may differ", "source_code": "../bev-patch-pf/scripts/generate_tartandrive2_stereo_depth.py"}
    manifest['blockers'] = ['需独立确认双目基线、color/left 配准和相机标定来源。', '需核实地图和 GT 的地理配准来源；覆盖范围一致并不证明绝对配准精度。']
    disk = shutil.disk_usage(root)
    manifest['storage'] = {"disk_total_bytes":disk.total,"disk_free_bytes":disk.free, "du":run(['du','-sh',str(root)])}
    output = PROJECT/'outputs/data_audit/dataset_manifest.json'
    output.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False))
    lines = ['# TartanDrive 2.0 数据审计', '', f'实际只读源：`{root}`。完整逐轨迹样本见 `outputs/data_audit/dataset_manifest.json`。', '', f'发现 {len(manifest["sequences"])} 条轨迹；官方划分 {manifest["split_counts"]}；缺失：{manifest["missing_sequences"]}。', '', '目录结构：每轨迹含 color/、left/、right/、depth/、odom.csv、timestamps.txt、pycuvslam.csv、lidar_odom.csv，部分含 depth_foundation/ 和 pycuvslam_true.csv。未发现此处理目录中的 IMU、轮速或独立标定文件。', '', '## 地图（读取实际元数据，不依赖文件名）', '']
    for m in manifest['maps']:
        lines.append(f'- `{Path(m["path"]).name}`：{m["crs"]}；尺寸 {m["shape"]}；仿射 {m["transform"]}；边界 {m["bounds"]}。')
    lines += ['', '## 轨迹与完整性', '', '|轨迹|划分|帧数|RGB/深度|dt 中位数 s|问题|','|---|---|---:|---|---:|---|']
    for s in manifest['sequences']:
        lines.append(f'|{s["sequence_id"]}|{s["split"]}|{s["frames"]}|{s["modalities"]["color"]["count"]}/{s["modalities"]["depth"]["count"]}|{s["timestamps"]["dt_s"]["median"]:.6f}|{"; ".join(s["issues"])}|')
    lines += ['', '## 数值与可用性结论', '', json.dumps(manifest['depth_interpretation'],ensure_ascii=False,indent=2), '', 'GT 为 timestamp,x,y,angle；数值和地图覆盖逐轨迹保存在清单中。原官方预处理使用 x=-y_raw,y=x_raw,yaw+=pi/2；现有文件已经是约 602 km / 4480 km 的地图坐标，禁止再次应用此转换。', '', '时间戳为 Unix 秒，约 10 Hz；检查完整数组单调性、GT 偏差和运动序列长度。lidar_odom 不能简单按行索引配准。当前图像文件没有独立原始曝光时间证明，数值对齐不等于传感器同步已验证。', '', '深度抽样检查首/中/末帧而非全量解码，完整性统计只保证文件清单及 CSV 数值，不能声称全部图片均可解码。', '', *manifest['blockers'], '', '不进行测试 GT 拟合地图，不替换为无地理参考图片；不将历史基线报告当成本次运行结果。', '', f'存储：{manifest["storage"]}']
    (PROJECT/'docs/dataset_audit.md').write_text('\n'.join(lines))
    packages = {}
    for name in ['torch','torchvision','numpy','scipy','rasterio','pyproj','opencv-python','timm','hydra-core','xformers','gdown','einops','kornia','matplotlib']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    environment = {"python":platform.python_version(),"executable":os.sys.executable,"platform":platform.platform(),"packages":packages,"nvidia_smi":run(['nvidia-smi']),"memory":run(['free','-h']),"git":run(['git','--version']),"disk":run(['df','-h',str(PROJECT),str(root)])}
    (PROJECT/'outputs/data_audit/environment.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2))
    (PROJECT/'docs/environment_report.md').write_text('# 实测环境\n\n```json\n'+json.dumps(environment,ensure_ascii=False,indent=2)+'\n```\n\n复用现有 bev-patch-pf 环境；本次未执行全局环境安装。驱动报告的 CUDA 兼容上限和 torch.version.cuda 必须区分。默认单 GPU，避开占用中的 GPU 0。\n')
    print(json.dumps({"manifest":str(output),"sequences":len(manifest['sequences']),"frames":sum(s['frames'] for s in manifest['sequences']),"issues": {s['sequence_id']:s['issues'] for s in manifest['sequences'] if s['issues']},"maps":manifest['maps']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
