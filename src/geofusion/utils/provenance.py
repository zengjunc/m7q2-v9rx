"""实验来源与不可覆盖输出目录。"""
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path):
    """输入文件路径，输出流式 SHA256；避免把大模型整体载入内存。"""
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(8*1024*1024):h.update(chunk)
    return h.hexdigest()


def repository_shas(project):
    """输入工程根目录，输出 external 实际 commit 与 dirty 状态。"""
    result={}
    for name in ['bev-patch-pf','Loc2','tartan_drive_2.0']:
        root=Path(project)/'external'/name
        result[name]={'commit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),'dirty':bool(subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip())}
    return result
