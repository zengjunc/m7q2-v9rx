# 可插拔短窗口位置修正

已从 `m7q2-v9rx/scripts/local/window_refine.py` 迁移到
`src/geofusion/plugins/window_refine.py`，独立命令为
`scripts/postprocess_window_refine.py`。默认关闭，仅处理输出位置，不改变航向、模型参数、粒子状态或后续 ROI。
只使用已有 NumPy、SciPy；CSV 的相机 VO 适配使用已有 PyYAML 读取标定。无需访问来源工程或安装新依赖。

来源提交：`340d6a203e895274f17e1d730ac16dd7e2eb0266`。
来源脚本 SHA256：`1d219957e6e68b888e9f11619cbf78d524236c309424035517284bfa882cef67`。

## 方法与接口范围

默认 `lag=5`，每帧使用最多前后各 5 帧，未来等待在 10 Hz 下约 0.5 秒。
运动异常阈值为名义 0.1 秒内 0.25 米，按实际采样间隔缩放。
有粒子时额外使用原版二维双簇密度谷检测；异常附近联合约束原位置和独立里程计位移。
正常/异常位置项权重分别为 1/0.25，运动项系数为 1，修正上限为每帧 0.5 米。
参数沿用来源固定设置，没有依据目标测试集调参。

支持两种接入层次：

- **统一轨迹接口**：BF、BEVLoc、Loc² 或其他模型，传入预测位置、航向、时间戳与独立运动即可。
  无粒子时仅检测运动异常；诊断中的 `particle_support_available=False`，不会伪造粒子或分布。
- **完整粒子接口**：额外传入真实候选及对应的重采样前后验权重，保留原版粒子支持不足检测。
  原 `candidates.npz` 可直接使用；旧似然缓存按上一帧重采样标志恢复后验，不把似然当成权重。

这是批处理/保存轨迹接口，算法每帧的未来依赖限制在 `lag` 帧内；未安装在线回调或流式队列。
连续调用前缀时，只发布截至 `len(prefix)-lag-1` 的帧，末尾等待更多输入；序列结束才发布缩短窗口的尾部。
每条场景独立调用，不能拼接不同场景共同平滑。
失败预测（NaN/Inf）原样保留并切断窗口，保持覆盖率，不插值填充失败结果。

## Python 插件

在工程根目录使用现有环境并设置 `PYTHONPATH=src`：

```python
from geofusion.plugins.window_refine import WindowRefinePlugin

# 默认关闭；启用时需要独立运动。
plugin = WindowRefinePlugin(enabled=True, lag=5, max_correction=0.5)
result = plugin.process(
    timestamps,           # (T,)，秒，严格递增
    predicted_poses,      # (T, 3)，地图 x/y（米）、逆时针 yaw（弧度）
    actions=body_actions, # (T, 2/3)，t-1 到 t，在上一帧机器人系下的 dx/dy[/dyaw]
)
refined_poses = result.poses

# 已有地图系独立位移时，可用 map_steps=(T,2) 替代 actions；二者不能同时提供。
# 有粒子时，增加 particles=(T,P,2/3)、weights=(T,P)。权重必须归一化且非负。
# 候选必须与权重同批，通常在 update 后、resample 前保存；不能混用重采样前后数组。
```

`WindowRefinePlugin()` 关闭时无需运动或粒子输入，复制并保留原数组的 dtype、数值和无效值。
返回的 `poses`、`gate`、`diagnostics` 不与模型状态共享可写数组，不消耗随机数。
启用时首帧动作不进入局部运动约束；可传 `initial_pose=(3,)` 保持原记录的首帧诊断。
`trigger='valley'` 和探索性 `mode_centers=True` 必须有粒子，否则明确报错。

## 三个模型共用的离线命令

在 `/home/panzhaorui/workspace/reproduce/test` 运行。以下使用现有环境，不重新执行网络推理。
将 `--trajectory` 换成待测场景的原始预测文件，`--vo` 换成同场景独立里程计：

```bash
/home/panzhaorui/miniconda3/envs/bev-patch-pf/bin/python \
  scripts/postprocess_window_refine.py \
  --trajectory outputs/final/deterministic_baselines_v2/results/bev_patch_bf_none/2023-11-14-14-52-22_gupta/pf_traj.csv \
  --vo /data/panzhaorui/TartanDrive2/2023-11-14-14-52-22_gupta/pycuvslam.csv \
  --model bev-patch-bf --enable-window-refine \
  --output outputs/window_refine/bf_gupta
```

| 模型/输出 | 轨迹文件 | 支持列名 |
| --- | --- | --- |
| BEV-Patch-BF | `pf_traj.csv` | `timestamp,x,y,angle` |
| BEVLoc | `trajectory_full.csv` | `timestamp,x,y,angle` |
| Loc² 确定性评测 | `trajectory.csv` | `timestamp,x,y,yaw_rad`，其他列忽略 |
| 通用融合评测 | `trajectories.csv` | `timestamp,x,y,yaw`，其他列忽略 |

BEVLoc 用完整逐帧输出，避免把原 8 帧窗口输出误当作 10 Hz。
`--model` 只标记来源，不选择算法分支。省略 `--enable-window-refine` 为原样对照，不要求 `--vo`。
新增命令独立于原评测入口，已有冻结脚本与训练源码无需修改。

VO 文件必须为 `timestamp,x,y,z,qx,qy,qz,qw`。默认读取 `configs/dataset.yaml` 的相机/机体坐标约定与外参；
可用 `--config` 指定其他已有标定。`--vo-convention official` 默认复用 BF/BEVLoc 的 float32 标定及正交化约定；
如需精确匹配通用 `TartanDrive2Dataset` 的运动预处理，显式使用 `--vo-convention dataset`。
当前确定性 Loc² 是独立单帧预测，未使用 VO；给它添加本插件属于**新增时序与 VO 后处理协议**，需单独列报。

也可用 `--actions body_actions.csv` 替代 `--vo`，文件列名为 `timestamp,dx,dy[,dyaw]`。
时间戳以绝对误差 `1e-5` 秒匹配，错位报错，不隐式插值。
VO 遇到稀疏预测会组合中间全部平面动作；`--actions` 要求连续对应，不会把单步动作冒充跨帧动作。
轨迹坐标须与地图系一致，角度须为弧度，不能传相对 ROI 坐标或角度制数据。

原版候选缓存的完整功能入口：

```bash
/home/panzhaorui/miniconda3/envs/bev-patch-pf/bin/python \
  scripts/postprocess_window_refine.py \
  --record /absolute/path/to/candidates.npz \
  --enable-window-refine --model bev-patch-bf \
  --output outputs/window_refine/bf_particles
```

该命令不读取 `record_options.json` 或隐式寻找真值。旧缓存需包含
`timestamps,pf_pose,actions,initial_pose,poses` 以及 `weights`，
或 `log_likelihood,resampled`。读取缓存使用 `allow_pickle=False`。
三个模型公平对比时，建议共同使用无粒子的轨迹接口；BF 完整粒子检测作为单独消融。

## 输出和评测

新目录内保存 `original_traj.csv`、`refined_traj.csv`、`diagnostics.csv`、`metrics.json`。
报告包含开关、固定参数、实际触发/修改帧数、粒子检测可用性、输入与实现 SHA256。
拒绝覆盖已有目录或写入 `outputs/final`；原始轨迹文件只读。

需要配对评分时显式追加 `--reference /场景/odom.csv`。
参考轨迹在修正完成之后才加载，只进入独立评分；没有参考文件也能完成全部后处理。
原始输出与增加未来等待的输出应分别报告，原模型的参考辅助裁图等协议仍需保留说明。
单帧 Loc² 的原召回指标与这里的通用轨迹指标不是同一指标；必要时将修正结果送回独立评测器评分。
`lag=5` 是五个预测帧，不保证所有输入均为 0.5 秒；应按实际采样率报告延迟。

## 已执行验证（2026-11-12）

```bash
PYTHONDONTWRITEBYTECODE=1 /home/panzhaorui/miniconda3/envs/bev-patch-pf/bin/python \
  -m unittest discover -s tests -p test_window_refine.py -v
```

- 17 项技术回归通过：关闭身份变换/RNG、转弯、异常抑制、修正上限、航向不变、未来依赖、旧权重恢复、全失败缓存评分、
  UTM 数值稳定性、无效帧隔离、三种 CSV 列名、真值评分隔离、时间戳校验、两种 VO 外参约定和稀疏动作组合。
- 10 组来源参数对照的位姿与门控逐元素一致，记录在 `outputs/window_refine_migration_check_v1/source_parity.json`。
- BF、BEVLoc、Loc² 已保存真实预测的首个 gupta 场景各取前 128 帧，完成开/关接口验证；
  关闭时预测完全一致，航向、覆盖率和源文件 SHA256 不变，改变量未超 0.5 米（UTM 浮点误差容差 `1e-8`）。
  记录在 `outputs/window_refine_migration_check_v1/real_prefix_checks.json`。

以上是 2026-11-12 的迁移与短段接口验证。后续完整保存轨迹配对评测见下节。

## 完整保存轨迹配对评测（2026-11-14）

已使用当前迁移插件完成三模型、两种地图的完整22条配对评测，共132个场景评测、817,422帧；每组22条、136,237帧。输入来自启用“无效深度屏蔽＋双目一致性加权”的真实完整网络预测，冲突相对权重为0.25，再对保存轨迹增加短窗口修正（W）。因此下表比较的是**双深度模块版与双深度模块＋W版**，不代表在原始无模块版本上增加W的结果。

| 地图分辨率 | 模型 | 修正前场景平均RMSE（米） | 修正后场景平均RMSE（米） | 相对改善 | 改善场景 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.3米/像素 | BEV-Patch-BF | 3.075498 | 3.073953 | 0.0502% | 22/22 |
| 0.3米/像素 | BEVLoc | 26.364618 | 26.355622 | 0.0341% | 22/22 |
| 0.3米/像素 | Loc² | 15.785033 | 15.567152 | 1.3803% | 22/22 |
| 0.6米/像素 | BEV-Patch-BF | 4.436176 | 4.435178 | 0.0225% | 21/22 |
| 0.6米/像素 | BEVLoc | 37.592735 | 37.584985 | 0.0206% | 22/22 |
| 0.6米/像素 | Loc² | 25.167420 | 24.963604 | 0.8098% | 22/22 |

相对改善为 `(修正前−修正后)/修正前×100%`。完整精度保存在[指标CSV](../reproduction/release_v2/window_refine_metrics.csv)。收益总体较小，不能据此宣称达到原先5%的精度提升目标；BF与BEVLoc的改善为毫米至厘米量级。

全部组共同使用无粒子的轨迹接口、独立作者相机VO、`lag=5`、`strength=1`、`trigger=either` 和最大位置修正0.5米。无网络或ROI反馈，航向与有效预测覆盖率保持不变。GT仅在修正完成之后评分。BEVLoc和Loc²原本的参考辅助协议保留；给Loc²增加W同时增加了VO与时序依赖，须与其原单帧协议分开报告。

**该阶段没有重新运行网络，也没有进行全量双次重复验证。** W依赖最多5个未来预测帧，10Hz下等待约0.5秒；此次真实时间戳记录的最大未来等待约0.704秒，不是零延迟推理。每个场景均核验全帧覆盖、航向不变、有效帧不变、修正上限，以及未修正轨迹重新评分与来源一致。

本地历史证据（相对仓库根目录；大结果不随源码包发布）：

- `outputs/stereo_maps22_v1/run_20261112_01/state.json`：三模型、两种地图的完整双深度模块网络预测来源，单次运行。
- `outputs/stereo_window_maps22_v1/run_20261114_01/state.json`：132个场景全部完成、输入及源码指纹。其插件和入口SHA与当前文件一致。
- `outputs/stereo_window_maps22_v1/run_20261114_01/summary.json`：本表及发布CSV的原始汇总来源。
- `outputs/stereo_window_maps22_v1/run_20261114_01/scene_metrics_22.csv`：22条场景的六组修正前后指标。
- `outputs/stereo_window_maps22_v1/run_20261114_01/all_scene_results.json`：逐场景完整指标和完整性证明；各场景目录保留原轨迹、修正轨迹与诊断。
