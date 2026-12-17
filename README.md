# TartanDrive2 跨视角定位 - 无人系统课程作业

在 TartanDrive2 上运行 **BEV-Patch-BF、BEVLoc 和 Loc²**，支持无效深度屏蔽、双目软聚合、短窗口修正，以及 BF 时间增强和推理加速。

## 安装

运行环境：Linux、NVIDIA GPU、Python 3.12、PyTorch。依赖安装见 [环境配置](docs/environment.md)。在仓库根目录获取上游源码并安装本项目：

```bash
python scripts/bootstrap_external.py --fetch
python -m pip install --no-deps --no-build-isolation -e .
```

## 准备数据和权重

按 [数据准备指南](docs/data_and_weights.md) 获取 TartanDrive2，完成图像提取与同步、标定、作者 VO、深度和遥感图准备。程序读取以下结构：

```text
TartanDrive2/
├── gascola_official_google_EPSG32617_0p3m_082725.tiff
└── <场景>/
    ├── color/、left/、right/、depth/
    ├── timestamps.txt
    ├── odom.csv
    └── pycuvslam.csv
```

BF 使用公开的官方基础权重，启用时间增强时还需单独获取时间模块权重。BEVLoc、Loc² 的项目训练权重目前需另行获取。下载方式、文件位置和校验值见指南中的[权重准备](docs/data_and_weights.md#5-权重准备)。

```bash
export DATASET_ROOT=/absolute/path/to/TartanDrive2
export SCENE=2023-11-14-14-52-22_gupta
python scripts/check_release_assets.py --dataset-root "$DATASET_ROOT" --profile bf --hash
```

## 快速运行

先运行 BF 的前 24 帧，检查环境和输入：

```bash
python scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
  --sequence "$SCENE" --max-frames 24 --gpu 0 --output outputs/bf_demo
```

完整 22 场景测评：

```bash
python scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
  --map-id 03 --full22 --gpu 0 --output outputs/bf22
python scripts/evaluate_release.py --model bevloc --dataset-root "$DATASET_ROOT" \
  --full22 --gpu 0 --output outputs/bevloc22
python scripts/evaluate_release.py --model loc2 --dataset-root "$DATASET_ROOT" \
  --full22 --gpu 0 --output outputs/loc2_22
```

BF 默认使用逐场景独立初始化；BEVLoc 使用 GT 派生的 GPS／航向参考，Loc² 使用 GT 派生的粗位置参考。各自的输入、初始化和指标定义见 [测评协议](docs/evaluation_protocols.md)。BF 使用 0.6 米地图时，将 `--map-id` 改为 `06`。

## 插件

屏蔽和双目软聚合是两个独立插件，三个模型均可分别开启：

| 组合 | 命令行开关 |
|---|---|
| 原版 | 不加插件开关 |
| 仅屏蔽 | `--mask-invalid-depth` |
| 仅双目 | `--stereo-pooling` |
| 屏蔽＋双目 | `--mask-invalid-depth --stereo-pooling` |

双目冲突权重默认 0.25，可用 `--stereo-conflict-weight` 调整。独立开关控制新增插件，模型自身的深度有效性规则保留。Python 中的安装与卸载方法见 [插件接口](docs/depth_plugins.md)。

运行双目版 BF，再对保存的轨迹应用短窗口修正：

```bash
python scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
  --mask-invalid-depth --stereo-pooling --full22 --gpu 0 --output outputs/bf_stereo
python scripts/refine_bf_batch.py --bf-output outputs/bf_stereo \
  --dataset-root "$DATASET_ROOT" --output outputs/bf_window
```

短窗口使用独立 VO 和未来 5 帧修正位置。其他模型的轨迹处理方式见 [短窗口模块](docs/window_refine.md)。

## BF 时间增强

BF 可在匹配前融合 5 帧前和 10 帧前的地面鸟瞰图（BEV）特征。时间增强默认关闭，可单独启用，也可与屏蔽和双目软聚合一起使用。权重选择、运行命令和两张地图的结果见 [BF 时间增强](docs/temporal_bev.md)。

### 评测结果

采用 [BF 独立场景协议](docs/evaluation_protocols.md)，在同一环境下对完整 22 个场景的位置 RMSE 取等权平均。单位为米，数值越小越好。每行的最优结果以粗体标出。

| 地图 | 原版 | 仅屏蔽 | 屏蔽＋双目 | 再加短窗口 | 仅时间增强 | 屏蔽＋双目＋时间增强 |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 m/px | 3.001 | 3.173 | 3.163 | 3.162 | 3.062 | **2.891** |
| 0.6 m/px | 4.452 | 4.687 | 23.441 | 23.440 | 4.545 | **4.267** |

“再加短窗口”和“屏蔽＋双目＋时间增强”分别在屏蔽＋双目的基础上加入短窗口修正或时间增强。0.6 m/px 地图上，屏蔽＋双目在 TD20 失锁，该场景的 RMSE 为 422.721 m，加入时间增强后降至 3.691 m。详见[逐场景结果](reproduction/temporal_bev_v1/scene_metrics.csv)。

## BF 加速版

加速版通过固定顺序的 FP32 分组求和优化 BEV 聚合，复用原 BF 权重。独占 GPU 短段测试的在线耗时为 **140.9 → 101.7 ms/帧，约 1.386 倍加速**，不含离线深度与 VO 生成。

```bash
python scripts/evaluate_release.py --model bf --protocol legacy-continuous --accelerated \
  --dataset-root "$DATASET_ROOT" --full22 --gpu 0 --output outputs/bf_fast
```

该入口使用 0.3 米地图和连续场景协议，支持输出后的短窗口处理。聚合实现见 [加速方案](experiments/segmented_pool_v1/README.md)。

## 更多文档

- [数据与权重准备](docs/data_and_weights.md)
- [环境配置](docs/environment.md)
- [测评协议与完整批处理命令](docs/evaluation_protocols.md)
- [训练来源](docs/training.md)
- [第三方代码与许可证](THIRD_PARTY.md)

## 目录

```text
src/geofusion/   模型适配、深度插件、时间增强、短窗口修正与评价
scripts/        数据处理、训练与推理入口
configs/        数据路径和场景划分
preprocessing/  预处理代码
experiments/    被正式入口调用的模型适配和加速实现
reproduction/   运行所需清单、训练设置和精简结果表
requirements/   依赖清单
docs/           使用说明
```
