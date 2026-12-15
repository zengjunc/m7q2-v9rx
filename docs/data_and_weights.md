# 数据与权重准备

仅使用TartanDrive2。原始bag、地图、深度及权重不随代码包分发。准备时写新目录，保留原始数据；不要直接覆盖已有冻结数据。

## 1. 数据来源与固定划分

从 [TartanDrive2项目](https://github.com/castacks/tartan_drive_2.0) 及 [作者补充目录](https://web.corral.tacc.utexas.edu/texasrobotics/web_UT-SARA-GQ/supplementary/TartanDrive2/) 获取原始数据、标定、作者时间戳和公开VO。具体58条名称见 `configs/splits/tartandrive2.yaml`：27训练、9验证、22测试（6 seen+16 unseen），测试共136237帧。完整测试执行顺序见 `reproduction/release_evaluation.json`；不可随机重分或按文件名字典序替代。

官方代码由 `external.lock.json` 固定提交，运行 `python scripts/bootstrap_external.py --fetch` 显式下载后核验。数据与预训练文件的使用范围以各提供方说明为准。

## 2. 原始bag到处理后输入

1. 按固定BF源码中的 [`preprocessing/README.md`](https://github.com/ut-amrl/bev-patch-pf/blob/cf142ddacdc15d203da9656184803720a30cb137/preprocessing/README.md) 在独立提取环境安装rosbagkit，提取彩图、左右相机、GT及标定；设置 `timestamp_source: bag`，使用bag接收时钟。
2. 运行作者同步处理器，输出到新的处理目录：

```bash
python external/bev-patch-pf/preprocessing/preprocess_tartandrive.py \
  --src /absolute/path/to/extracted --dst /absolute/path/to/TartanDrive2
```

3. 按作者时间戳核验帧匹配。发布包保留 `scripts/author_bag_clock*.py`、`author_sync_all58.py` 作为本项目处理记录的实现来源；这些历史批量脚本含原机器约束，不是允许覆盖其他数据目录的通用命令。新用户以作者处理器及新输出路径为准。
4. 为复现本项目输入，取得作者公开的各场景VO并保存为 `pycuvslam.csv`。自行运行作者 `run_pycuvslam_tartandrive.py` 得到的是另一输入版本，应另命名、另记哈希，不能声称与作者已发布VO逐字节一致。
5. 在FoundationStereo自己的环境中，按作者说明准备23-51-11权重和固定BF预处理脚本，再生成深度：

```bash
# 在FoundationStereo仓库根目录，将BF的固定预处理脚本放入scripts/后执行。
python scripts/run_foundationstereo_tartandrive.py \
  --root /absolute/path/to/TartanDrive2 \
  --ckpt_dir pretrained_models/23-51-11/model_best_bp2.pth \
  --scale 1.0 --hiera 1 --valid_iters 16 --remove_invisible 1
```

冻结输入使用 `vit_size=vitl`、16次迭代、移除不可见点，保存uint16毫米PNG。FoundationStereo环境和权重不包含在统一定位环境中。已有相同版本的处理后数据时跳过生成，禁止不记录来源地替换深度或VO。

本次发布整理未重新下载数据，也未从原始bag重做58条预处理；上述步骤的来源是固定上游说明与本地处理记录。上游链接是否仍可访问未在本次联网确认。

## 3. 程序读取的目录与单位

```text
TartanDrive2/
├── gascola_official_google_EPSG32617_0p3m_082725.tiff
├── gascola_EPSG32617_scale03_082725.tiff    # 本地旧文件，实际0.6m
└── <场景>/
    ├── color/000000.png ...
    ├── left/000000.png ...
    ├── right/000000.png ...
    ├── depth/000000.png ...
    ├── timestamps.txt
    ├── odom.csv
    └── pycuvslam.csv
```

| 输入 | 约定 |
|---|---|
| color | 校正后的左相机RGB，1024×544、uint8 |
| left/right | 校正左右灰度图，同分辨率同帧号；双目质量模块使用 |
| depth | 单通道uint16毫米，读取乘0.001转米；0无效，上限约65.535米 |
| timestamps | 秒，每行对应同编号PNG，严格递增 |
| odom.csv | `timestamp,x,y,angle`；GT地图位置米、yaw弧度，不能充当普通VO |
| pycuvslam.csv | `timestamp,x,y,z,qx,qy,qz,qw`；独立相机局部VO，经外参转换计算运动 |

从000000起编号，传感器、GT、VO行数和时间戳必须一致；时间差检查阈值1e-5秒，不能按最短长度截断掩盖缺帧。坐标x向东、y向北，yaw从东向逆时针。UTM绝对值应先用float64减去局部原点再转float32；图像行号向下与地图y轴不同，以GeoTIFF仿射变换和CRS为准。

标定来自作者补充目录；校正内参 `fx=fy=477.6049499511719, cx=499.5, cy=252`，双目基线约0.2096920229米。输入缩放后须同步缩放K，外参以固定上游及对应配置为准。

## 4. 两张原生地图

0.3图来自作者补充目录，下载保存时重命名：

```bash
export DATASET_ROOT=/absolute/path/to/TartanDrive2
curl -fL --retry 3 \
 'https://web.corral.tacc.utexas.edu/texasrobotics/web_UT-SARA-GQ/supplementary/TartanDrive2/gascola_EPSG32617_scale03_082725.tiff' \
 -o "$DATASET_ROOT/gascola_official_google_EPSG32617_0p3m_082725.tiff"
```

| 本地文件 | 实际属性 | SHA256 |
|---|---|---|
| gascola_official_google_EPSG32617_0p3m_082725.tiff | 0.3m/px、EPSG32617 | `12620a9f92aaba1e19b899972a9c283ff28afb4ddf21d333dfe065f9b9ba0381` |
| gascola_EPSG32617_scale03_082725.tiff | 旧图实际0.6m/px、EPSG26917 | `0752864ea0f4684e4ea550369ee5683b2b22930fa861c462561a63380c8db5ff` |

旧0.6图未建立可确认的公开下载地址；外部用户需另行取得同哈希文件，否则不能重现该图数字。不要把新下载的0.3图按旧名字保存后冒充0.6图。两图影像来源、覆盖及CRS不同，比较属于原生地图对比，不是纯分辨率消融。

## 5. 权重准备

完整路径、大小、SHA与来源见 `reproduction/release_assets.json`。

| 模型 | 默认路径 | 可获得性 |
|---|---|---|
| BF和加速BF | assets/bev_patch_pf/BEV-Patch-Net_e4_3.85.pth | 作者Hugging Face公开权重 |
| BEVLoc | outputs/final/deterministic_baselines_v2/weights/best.pt | 本项目重训，尚无公开下载地址 |
| BEVLoc构造依赖 | assets/bevloc/resnet101-5d3b4d8f.pth、dinov2_vitb14_pretrain.pth | 公开骨干，完整模型加载仍需要 |
| Loc² | outputs/final/deterministic_loc2_v1/weights/best.pt | 本项目重训，尚无公开下载地址 |
| Loc²骨干 | checkpoints/dinov2_vitl14_pretrain.pth | 官方公开DINOv2 ViT-L/14 |

```bash
mkdir -p assets/bev_patch_pf assets/bevloc checkpoints
curl -fL 'https://huggingface.co/domlee/bev_patch_net/resolve/main/BEV-Patch-Net_e4_3.85.pth' -o assets/bev_patch_pf/BEV-Patch-Net_e4_3.85.pth
curl -fL 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth' -o assets/bevloc/resnet101-5d3b4d8f.pth
curl -fL 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth' -o assets/bevloc/dinov2_vitb14_pretrain.pth
curl -fL 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth' -o checkpoints/dinov2_vitl14_pretrain.pth
```

已有文件请跳过下载，核验哈希后复用。BEVLoc、Loc²冻结模型需发布者另行分享或自行训练；自行训练属于新实验。Loc²官方KITTI权重不是这里的TartanDrive2冻结匹配器。三个插件不新增学习权重。

## 6. 运行前验收

```bash
python scripts/check_release_assets.py --dataset-root "$DATASET_ROOT" --profile bf --hash
python scripts/check_release_assets.py --dataset-root "$DATASET_ROOT" --profile bevloc --hash
python scripts/check_release_assets.py --dataset-root "$DATASET_ROOT" --profile loc2 --hash
python scripts/check_release_assets.py --dataset-root "$DATASET_ROOT" --profile bf --all-scenes --stereo
```

检查全部编号、CSV同步和首尾PNG头；`--hash`核对登记权重、0.3地图和CSV，不等于解码所有图像。0.6地图由独立BF入口在运行前检查哈希。真实推理仍需先跑短段，不能用预检通过代替定位验收。
