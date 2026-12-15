# 第三方来源与声明

本研究组合工程沿用已有 AGPL-3.0 分发约定，正文见根目录 LICENSE。第三方源码保留其自身许可证；本目录的整理不改变上游声明。

| 上游 | 用途 | 本地声明副本 |
| --- | --- | --- |
| [BEV-Patch-PF](https://github.com/ut-amrl/bev-patch-pf) | BEV-Patch-BF 观测网络和粒子滤波 | licenses/bev-patch-pf.LICENSE（MIT） |
| [BEVLoc](https://github.com/rpl-cmu/bevloc) | BEVLoc 模型、匹配和图优化 | licenses/BEVLoc.LICENSE（MIT） |
| [Loc²](https://github.com/vita-epfl/Loc2) | 跨视角匹配模型、TartanDrive2训练与评测适配 | licenses/Loc2.LICENSE（AGPL-3.0） |
| [robot-eye](https://github.com/klammecr/robot-eye) | BEVLoc 相机与机器人几何 | 当前本地版本未找到独立 LICENSE 文件；不将该上游源码打入发布包 |
| [TartanDrive2](https://github.com/castacks/tartan_drive_2.0) | 数据划分和标定参考 | 按 external.lock.json 从上游恢复 |

固定提交见 external.lock.json。发布包不复制 external 的完整源码或嵌套 .git；bootstrap_external.py 只在显式 --fetch 时下载。DINOv2、ResNet、地图及数据文件是独立资源，来源与已有权重校验和见 reproduction/release_assets.json；不因本项目代码许可证而自动获得重新分发授权。没有将这些二进制加入 Git。
