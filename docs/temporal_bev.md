# BF 时间增强

车辆行驶时，前几帧可能拍到了当前被遮挡的路面。时间增强模块用视觉里程计（VO）把这些历史观测对齐到当前车体坐标系，再融合地面鸟瞰图（BEV）特征，供后续航拍地图匹配和粒子滤波使用。

## 融合过程

1. **选取历史帧。** 对当前帧 `t`，从缓存读取 `t−5` 和 `t−10` 两帧的空间编码特征。按首帧编号为 1 计算，前 5 帧只用当前观测，第 6 帧起可用第一帧历史，第 11 帧起可用两帧历史。
2. **对齐到当前帧。** 模块累积与粒子滤波相同的 VO 增量，用相对位移和转角对齐历史网格。特征采用双线性插值，有效掩码采用最近邻采样。视野外或缺少观测的历史网格不参与融合。
3. **逐网格融合。** 在空间编码器和 UPerNet 解码器之间，每个网格以当前特征为查询，结合时间差、相对位移和转角，通过 4 头注意力分配权重。一个可学习的门控系数控制加回当前特征的残差幅度。没有有效历史的网格直接使用当前特征。匹配时沿用当前帧的 BEV 掩码。

模块只缓存融合前的特征。每条序列开始时清空缓存并把累计 VO 位姿归零。序列内若时间戳回退或重复，也会清空特征缓存。时间增强只使用当前和过去的观测。仓库的[短窗口修正](window_refine.md)在生成轨迹后使用未来 5 帧修正位置，下面的时间增强测评未叠加该步骤。

## 数据与权重

按[环境配置](environment.md)安装依赖，按[数据与权重准备](data_and_weights.md)准备处理后的 TartanDrive2、作者提供的 `pycuvslam.csv`、原生地图和 BF 基础权重。启用双目软聚合时，还要准备与深度图逐帧对应的左右图像。

基础权重默认放在 `assets/bev_patch_pf/BEV-Patch-Net_e4_3.85.pth`。时间增强另需一份训练好的权重，需向项目组获取并放入 `checkpoints/`。两套时间模块结构相同，均有 149,633 个参数。下表给出本次测评的配对方式，步数指选中权重对应的训练步。

| 地图编号 | 原生地图 | 时间模块权重 | 训练步 |
|---|---|---|---:|
| `03` | 0.3 m/px，`gascola_official_google_EPSG32617_0p3m_082725.tiff` | `new_temporal.pth`（新版） | 400 |
| `06` | 0.6 m/px，`gascola_EPSG32617_scale03_082725.tiff` | `old_temporal.pth`（旧版） | 200 |

## 运行方法

在仓库根目录执行。先设置数据目录，再按地图选取下列一组参数。程序会核对时间权重的 SHA256，并校验其对应的 BF 基础权重。

```bash
export DATASET_ROOT=/absolute/path/to/TartanDrive2
```

使用 0.3 m/px 地图时执行

```bash
map_id=03
adapter=checkpoints/new_temporal.pth
digest=5cee62faf2e7afd184be04a6a3564b65d93df21baf27d203b9b929ab93e42f3b
```

使用 0.6 m/px 地图时执行

```bash
map_id=06
adapter=checkpoints/old_temporal.pth
digest=ab9a73d1cdd231f56e65d4f4f017dd579150c4b801f7bf68e41e262286125c98
```

选好地图后，在同一终端运行以下两组测评。每次运行都要使用仓库内尚未创建的输出目录。

```bash
# 原版 BF 加时间增强
BF_TEMPORAL_CHECKPOINT="$adapter" BF_TEMPORAL_SHA256="$digest" \
python scripts/evaluate_release.py --model bf --protocol independent \
  --dataset-root "$DATASET_ROOT" --map-id "$map_id" \
  --full22 --gpu 0 --output "outputs/bf_${map_id}_temporal"

# 屏蔽无效深度、双目软聚合和时间增强
BF_TEMPORAL_CHECKPOINT="$adapter" BF_TEMPORAL_SHA256="$digest" \
python scripts/evaluate_release.py --model bf --protocol independent \
  --dataset-root "$DATASET_ROOT" --map-id "$map_id" \
  --mask-invalid-depth --stereo-pooling --full22 --gpu 0 \
  --output "outputs/bf_${map_id}_temporal_stereo"
```

`BF_TEMPORAL_CHECKPOINT` 指定时间权重，`BF_TEMPORAL_SHA256` 提供预期校验值。这里的变量只对紧随其后的命令生效。移除两项赋值并更换输出目录即可运行对应对照组。两个[深度插件](depth_plugins.md)同时启用时等价于 `--depth-mode stereo`，双目冲突权重默认为 0.25。

每个批次的 `state.json` 汇总场景状态与指标。每条场景的时间权重、历史帧间隔和融合方式记录在 `raw/<场景>/temporal.json`，轨迹与指标保存在 `raw/<场景>/<场景>/`，运行环境记录在 `launch/<场景>/runtime.json`。

## 测评结果

采用 [BF 独立场景协议](evaluation_protocols.md)。每条场景启动独立进程，随机种子为 42，恢复模型构造后的随机状态并重置滤波器。粒子以首帧真实位姿为中心，按原配置加入初始化噪声。后续时间对齐使用 VO。每组覆盖 TD01–TD22，共 136,237 帧，包含失锁场景。

位置误差单位为米，越小越好。等权平均给每条序列相同权重。合并 RMSE 将全部帧的位置误差平方后取平均，再开平方。

| 地图 | 配置 | 对照组 | 对照组等权平均 | 加入时间增强后等权平均 | 加入时间增强后合并 RMSE |
|---|---|---|---:|---:|---:|
| 0.3 m/px | 时间增强 | 原版 | 3.0010 | 3.0622 | 3.4773 |
| 0.3 m/px | 屏蔽＋双目＋时间增强 | 屏蔽＋双目 | 3.1635 | 2.8915 | 3.4802 |
| 0.6 m/px | 时间增强 | 原版 | 4.4517 | 4.5448 | 4.8533 |
| 0.6 m/px | 屏蔽＋双目＋时间增强 | 屏蔽＋双目 | 23.4408 | 4.2672 | 4.4973 |

两张地图上，单独加入时间增强后，等权平均误差均略有上升。与屏蔽和双目软聚合一起使用时，等权平均误差均低于对应对照组。0.6 m/px 组合的降幅主要来自 TD20，该序列从 422.721 m 降至 3.691 m。其余 21 条序列的等权平均从 4.427 m 降至 4.295 m。

## 同环境复核

本次测评基于提交 `4587da1` 的 BF 入口，使用 PyTorch 2.5.1 和 CUDA 12.4，启用严格确定性并关闭 TF32。下表汇总同一环境下 22 条场景的位置 RMSE 等权平均，单位为米。短窗口和组合时间增强两列都以屏蔽＋双目为基础，分别应用一种改进。

| 地图 | 原版 | 仅屏蔽 | 屏蔽＋双目 | 再加短窗口 | 仅时间增强 | 屏蔽＋双目＋时间增强 |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 m/px | 3.001 | 3.173 | 3.163 | 3.162 | 3.062 | **2.891** |
| 0.6 m/px | 4.452 | 4.687 | 23.441 | 23.440 | 4.545 | **4.267** |

前 4 种配置在两张地图上的等权平均保留 3 位小数后，均与[仓库发布结果](../reproduction/independent_bf_v1/scene_metrics.csv)一致。176 项逐场景对比中，175 项差值小于 1 mm。最大差值为 8.57 mm，出现在 0.6 m/px 原版的 TD05。两张地图的影像来源、覆盖范围和时间权重不同，建议在同一地图内比较各方法。

[汇总表](../reproduction/temporal_bev_v1/summary.csv)和[逐场景结果](../reproduction/temporal_bev_v1/scene_metrics.csv)中，`temporal` 表示仅加时间增强，对照组为原版。`temporal_stereo` 表示屏蔽、双目软聚合和时间增强同时开启，对照组为屏蔽＋双目。`local_reference` 开头的列是同环境重跑的对照值，`published_reference` 开头的列是仓库发布的对照值。
