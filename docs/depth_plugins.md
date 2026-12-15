# 独立深度插件

屏蔽与双目软聚合分别控制，四种组合均可用于普通BF、BEVLoc和Loc²。默认不安装新增插件。

| 屏蔽 | 双目 | 独立开关 | `--depth-mode`兼容写法 |
|---|---|---|---|
| 关 | 关 | 无 | `none` |
| 开 | 关 | `--mask-invalid-depth` | `mask` |
| 关 | 开 | `--stereo-pooling` | `stereo-only` |
| 开 | 开 | 两个开关同时使用 | `stereo` |

独立开关和 `--depth-mode` 选择一种写法即可。旧的 `--depth-mode stereo` 继续表示屏蔽＋双目。BF加速版保持原有聚合配置；独立双目使用默认BF独立场景入口。

```bash
# 仅屏蔽
python scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
  --mask-invalid-depth --max-frames 24 --output outputs/bf_mask
# 仅双目
python scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
  --stereo-pooling --max-frames 24 --output outputs/bf_stereo_only
# 两个插件组合；换成bevloc或loc2使用同样开关。
python scripts/evaluate_release.py --model bf --dataset-root "$DATASET_ROOT" \
  --mask-invalid-depth --stereo-pooling --max-frames 24 --output outputs/bf_both
```

## Python接口

两个组件都作用于同一模型实例，不新增训练参数，可分别安装、卸载或使用上下文管理器：

```python
from geofusion.plugins.independent_depth import (
    InvalidDepthMaskPlugin,
    StereoAggregationPlugin,
)

mask = InvalidDepthMaskPlugin(model, backend="bf")
stereo = StereoAggregationPlugin(model, backend="bf")
# BF前向的info中提供当帧depth_quality，大小与BHW深度一致。
output = model(ground_image, ground_depth, aerial_image, info, particles)
mask.close()    # 双目组件继续保留
stereo.close()  # 恢复原mapper和钩子
```

只创建其中一个句柄即可单独启用；`close()`可重复调用。BF支持两种安装顺序和单独卸载。

BEVLoc使用 `backend="bevloc"`，按窗口传递质量：

```python
with StereoAggregationPlugin(model, backend="bevloc") as stereo:
    with stereo.use_quality(window_quality):
        model.test_step(batch, index)
```

Loc²使用 `IndependentLoc2DepthAdapter`，可从 `depth_mode="none"` 开始单独安装两个组件，调用时以 `depth_quality=` 传入同帧质量。

## 各模型的处理位置

| 模型 | 屏蔽组件 | 双目组件 |
|---|---|---|
| BF | BEV投影时额外筛选正有限深度 | 原注意力logit增加温度缩放的log(q)，沿用网格归一化 |
| BEVLoc | lift阶段增加有限性筛选 | 体素内按相对质量重新分配贡献，保留原求和尺度 |
| Loc² | 检查原几何筛选后的有效对应 | 保持对应选择，只对刚体求解权重乘q |

BEVLoc与Loc²本身已有深度有效性处理，所以关闭新增屏蔽插件后，这些内置规则仍然生效。仅双目不会主动安装新增屏蔽组件。左右质量由 `StereoQualityProvider` 计算，质量为1时不改变相对贡献。

插件拆分的测试和真实短段回归结果记录在 `reproduction/plugin_split_validation.json`。
