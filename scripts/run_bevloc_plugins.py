#!/usr/bin/env python3
"""BEVLoc独立插件适配入口，原训练来源及历史评测源码保持不变。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/bevloc')]


def main():
    """输入两个独立深度开关，派生原评测入口，仅替换同实例插件安装及协议记录。"""
    from geofusion.plugins.independent_depth import IndependentDepthPlugins
    path = ROOT / 'scripts/run_bevloc_retrained_evaluation.py'
    source = path.read_text()
    changes = [
        ('variants=parser.add_mutually_exclusive_group()', 'variants=parser'),
        ("plugin_mode='stereo' if args.stereo_pooling else 'mask' if args.mask_invalid_depth else 'none'",
         "plugin_mode='stereo' if args.stereo_pooling and args.mask_invalid_depth else 'stereo-only' if args.stereo_pooling else 'mask' if args.mask_invalid_depth else 'none'"),
        ('depth_handle=BEVLocDepthPlugin(model,plugin_mode)',
         "depth_handle=_IndependentDepthPlugins(model, 'bevloc', args.mask_invalid_depth, args.stereo_pooling)"),
    ]
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError('Original BEVLoc source anchor changed: ' + before)
        source = source.replace(before, after)
    exec(compile(source, str(path), 'exec'), dict(__name__='__main__', __file__=str(path),
        _IndependentDepthPlugins=IndependentDepthPlugins))


if __name__ == '__main__':
    main()
