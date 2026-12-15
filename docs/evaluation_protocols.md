# 测评协议与结果记录


| 入口与协议 | 初始化、输入及GT使用 | 结果身份 |
|---|---|---|
| BF默认：`independent` | RGB-D、作者VO、地图；首帧GT加原初始化噪声；每场景新进程、恢复模型构造后RNG、EMA及动作/位姿缓存 | 2026-11-19两地图八组完整测评 |
| BF：`legacy-continuous` | 相同传感器；原固定顺序连续执行，保留跨场景RNG、EMA及动作历史 | 历史冻结结果；单跑后续场景不能继承完整批次结果 |
| BF加速：`legacy-continuous --accelerated` | 使用固定顺序FP32分组聚合；其余沿用旧连续协议 | 完整22条双次验收；尚无独立场景协议下的完整加速验收 |
| BEVLoc：`reference-assisted` | RGB-D、VO、地图；周期GT派生GPS裁图、逐窗GT航向及GT误差门控 | 明确的参考辅助定位 |
| Loc²：`coarse-reference-assisted` | RGB-D、地图；每帧GT位置加固定随机偏移提供粗位置参考 | 参考辅助单帧定位；不是独立连续PF |

这几种协议不能按ATE作同条件排名。BF新协议的位置误差不能替换旧加速实验的对照数字。新BF的单跑/换序/并行/跨卡门禁使用两条完整验证轨迹，不代表全部22条排列已穷举验证；八组全22测评是一个完整批次，不宣称全量双次复跑。BEVLoc新状态隔离和固定派生输入的门禁证据随结果说明保留，公开BEVLoc入口仍是上述历史参考辅助协议，不冒充新的独立状态验收入口。

```bash
# BF独立协议：0.3图完整22条；0.6图改为 --map-id 06。
"$PY" scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
  --map-id 03 --full22 --gpu 0 --output outputs/bf03_independent
# 深度开关：none=原版，mask=仅屏蔽，stereo=屏蔽+双目软聚合。
"$PY" scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
  --map-id 06 --depth-mode stereo --full22 --gpu 0 --output outputs/bf06_stereo
# 显式重现旧BF / 已验收加速版；限冻结0.3原生图。
"$PY" scripts/evaluate_release.py --model bf --protocol legacy-continuous --accelerated \
  --dataset-root "$DATASET_ROOT" --full22 --gpu 0 --output outputs/bf_fast_legacy
# BEVLoc、Loc²各用自己的参考辅助协议。
"$PY" scripts/evaluate_release.py --model bevloc --protocol reference-assisted \
  --dataset-root "$DATASET_ROOT" --full22 --gpu 0 --output outputs/bevloc_reference
"$PY" scripts/evaluate_release.py --model loc2 --protocol coarse-reference-assisted \
  --dataset-root "$DATASET_ROOT" --full22 --gpu 0 --output outputs/loc2_reference
```

BF独立协议输出位于 `outputs/<批次>/raw/<场景>/<场景>/`，运行身份和有效源码在 `launch/<场景>/`；其余历史入口轨迹位于 `<输出>/<场景>/`。完整22名单和帧数固定，不能丢弃失锁、无解或误差大的场景。

两图四配置的完整重跑方式（需要数小时，不在安装验证时自动执行）：

```bash
for map_id in 03 06; do
  for mode in none mask stereo; do
    "$PY" scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
      --map-id "$map_id" --depth-mode "$mode" --full22 --gpu 0 \
      --output "outputs/bf_${map_id}_${mode}"
  done
  "$PY" scripts/refine_bf_batch.py --bf-output "outputs/bf_${map_id}_stereo" \
    --dataset-root "$DATASET_ROOT" --output "outputs/bf_${map_id}_window"
done
```

## 插件和加速

普通BF、BEVLoc、Loc²支持 `--depth-mode none|mask|stereo`；`stereo` 包含屏蔽，默认冲突相对权重0.25，调整特征/对应权重，不是把深度值乘0.25。三模型聚合实现各有适配，不能假设内部公式完全相同。

BF加速实现见 `experiments/segmented_pool_v1/pooling.py`：稳定排序后按固定树/块顺序执行FP32归约，替代两次scatter累加，不跳帧、不新增权重。独占GPU短段在线耗时140.9→101.7 ms/帧，约1.386倍；不含离线深度与VO，不能称为全数据集端到端提速。加速版自身完整22复跑完全一致；由于累加顺序不同，与原BF允许记录中的微小浮点差异。当前加速版与深度插件组合会被入口拒绝，短窗口可在输出后处理。

短窗口是固定参数的轨迹位置后处理，GT只在修正完成后评分，依赖独立VO及未来5帧，不反馈模型，不宣称零延迟。Loc²接入它会新增VO及时序依赖，必须单列协议。

```bash
"$PY" scripts/postprocess_window_refine.py \
  --trajectory outputs/bf06_stereo/raw/$SCENE/$SCENE/pf_traj.csv \
  --vo "$DATASET_ROOT/$SCENE/pycuvslam.csv" \
  --reference "$DATASET_ROOT/$SCENE/odom.csv" --config configs/dataset.yaml \
  --vo-convention official --enable-window-refine --lag 5 --strength 1 \
  --trigger either --max-correction .5 --model 'BF independent stereo' \
  --output outputs/bf06_window_example
```

## 结果与验证记录


独立BF协议的场景平均位置RMSE（米；每格完整22条）：

| 原生地图 | 原版 | 仅屏蔽 | 屏蔽+双目 | 再加短窗口 |
|---|---:|---:|---:|---:|
| 0.3m/px | 3.001034 | 3.173197 | 3.163482 | 3.161760 |
| 0.6m/px | 4.452048 | 4.686713 | 23.440771 | 23.439937 |

插件在这些条件下存在退化，尤其0.6图双目组包含较大失败；保留所有场景，不宣称模块普遍提升精度。场景平均与按帧合并RMSE是不同统计，详见对应CSV。

历史0.3图各自协议的原版场景平均RMSE：BF连续协议2.822738米、加速BF连续协议2.822737米、BEVLoc参考辅助26.364818米、Loc²粗位置参考辅助15.860948米。仅用于追溯各自实验，不构成同条件排名。

| 数据 | 位置 | 用途 |
|---|---|---|
| 新BF两图四配置、每组完整22条 | `reproduction/independent_bf_v1/summary.csv`、`scene_metrics.csv` | 独立场景协议的主结果；所有失锁和退化保留 |
| 新协议隔离验收 | `reproduction/independent_bf_v1/isolation_acceptance.json` | 120项精确比较汇总；引用的原本机路径仅作来源索引 |
| 历史三模型和模块结果 | `reproduction/release_v2/*.csv` | 按历史协议分别解释，不混入新BF表 |
| 历史BF加速验收 | `bf_acceleration_status.json`、`bf_acceleration_repeat_verification.json`（同上目录） | 速度条件、22条重复结果及精度约束 |
| 本次发布验证 | `reproduction/local_validation.json` | 实际执行的命令、比较和限制；没有执行的检查明确标记 |

