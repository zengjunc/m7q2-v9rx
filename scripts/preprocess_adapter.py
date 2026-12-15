#!/usr/bin/env python3
"""非破坏性帧索引导出；不重新预处理、重编号或修改原数据。"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
PROJECT=Path(__file__).resolve().parents[1]


def main():
    """输入轨迹 ID 和项目内目标 CSV，输出指向原图/深度的绝对路径索引。"""
    parser=argparse.ArgumentParser();parser.add_argument('--sequence',required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    target=args.output.resolve()
    if not target.is_relative_to(PROJECT) or target.exists():raise ValueError('Output must be new and inside project')
    manifest=json.loads((PROJECT/'outputs/data_audit/dataset_manifest.json').read_text())
    if args.sequence not in {s['sequence_id'] for s in manifest['sequences']}:raise ValueError('Unknown sequence')
    seq=Path(manifest['root'])/args.sequence
    rgb=sorted((seq/'color').glob('*.png'));depth=sorted((seq/'depth').glob('*.png'));ts=np.atleast_1d(np.loadtxt(seq/'timestamps.txt'))
    if len(rgb)!=len(depth) or len(rgb)!=len(ts) or [p.stem for p in rgb]!=[p.stem for p in depth]:raise ValueError('Misaligned input')
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x') as stream:
        writer=csv.writer(stream);writer.writerow(['sequence_id','frame_id','timestamp','rgb_path','depth_path'])
        writer.writerows((args.sequence,r.stem,float(t),str(r),str(d)) for r,d,t in zip(rgb,depth,ts))


if __name__=='__main__':main()
