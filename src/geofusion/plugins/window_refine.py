"""模型无关的短窗口位置后处理；默认关闭，不读取真值、不回写模型状态。

核心算法迁移自 m7q2-v9rx/scripts/local/window_refine.py。
所有位置与位移单位为米，航向为地图平面逆时针弧度。
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


def posterior_weights(record):
    """输入新旧 PF 缓存，输出重采样前的后验权重；旧缓存按重采样标志恢复先验。"""
    if 'weights' in record:
        return np.asarray(record['weights'], dtype=float)
    likelihood = np.asarray(record['log_likelihood'], dtype=float)
    if likelihood.ndim != 2 or likelihood.shape[1] == 0:
        raise ValueError('log_likelihood must be a nonempty TxP matrix')
    resampled = np.asarray(record['resampled'])
    if resampled.shape != (len(likelihood),):
        raise ValueError('resampled must have one flag per frame')
    if np.isnan(likelihood).any() or np.isposinf(likelihood).any():
        raise ValueError('Invalid log_likelihood')
    weights = np.empty_like(likelihood)
    previous = np.full(likelihood.shape[1], 1 / likelihood.shape[1])
    for t, observation in enumerate(likelihood):
        if t and resampled[t - 1]:
            previous = np.full_like(previous, 1 / len(previous))
        score = np.log(previous + 1e-30) + observation
        if not np.isfinite(score.max()):
            raise ValueError('Every frame needs some finite posterior support')
        row = np.exp(score - score.max())
        weights[t] = previous = row / row.sum()
    return weights


def odometry_steps(record):
    """输入预测轨迹和上一帧机体系动作，输出地图二维位移；也接受显式 map_steps。"""
    if 'map_steps' in record:
        return np.asarray(record['map_steps'], dtype=float)
    yaw = np.r_[record['initial_pose'][2], record['pf_pose'][:-1, 2]]
    action = record['actions']
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack((c * action[:, 0] - s * action[:, 1],
                            s * action[:, 0] + c * action[:, 1]))


def analyze(record):
    """输入有限连续轨迹及可选粒子，输出运动跳变、粒子支持度和窗口求解诊断。"""
    base = record['pf_pose'][:, :2]
    frames = len(base)
    centers = np.repeat(base[:, None], 2, axis=1)
    masses = np.tile([1., 0.], (frames, 1))
    spread, separation, contrast = np.zeros((3, frames))
    contrast[:] = 1.
    has_particles = 'poses' in record
    if has_particles:
        weights = posterior_weights(record)
        for t, (pose, weight) in enumerate(zip(record['poses'], weights)):
            xy = pose[:, :2]
            mean = weight @ xy
            delta = xy - mean
            values, vectors = np.linalg.eigh((delta.T * weight) @ delta)
            spread[t] = np.sqrt(max(values.sum(), 0))
            center = mean + np.array([-1., 1.])[:, None] * np.sqrt(max(values[-1], 0)) * vectors[:, -1]
            for _ in range(8):
                label = ((xy[:, None] - center) ** 2).sum(-1).argmin(1)
                mass = np.bincount(label, weights=weight, minlength=2)
                if mass.min() < 1e-8:
                    center[:] = mean
                    mass = np.array([1., 0.])
                    break
                center = np.array([(weight * (label == j)) @ xy / mass[j] for j in (0, 1)])
            centers[t], masses[t] = center, mass
            distance = np.linalg.norm(center[1] - center[0])
            axis = (center[1] - center[0]) / max(distance, 1e-8)
            projected = (xy - mean) @ axis
            within = sum(np.sum(weight * (label == j) * (projected - (center[j] - mean) @ axis) ** 2)
                         for j in (0, 1))
            bandwidth = max(.3, .5 * np.sqrt(within))
            queries = (np.vstack([mean, center]) - mean) @ axis
            density = np.exp(-.5 * ((projected[:, None] - queries) / bandwidth) ** 2).T @ weight
            contrast[t] = density[0] / max(density[1:].max(), 1e-12)
            separation[t] = distance
    steps = odometry_steps(record)
    previous = np.vstack([record['initial_pose'][:2], base[:-1]])
    innovation = np.linalg.norm(base - previous - steps, axis=1)
    # 首帧不触发跳变，避免使用整段时间间隔统计而引入额外未来依赖。
    dt = np.r_[.1, np.diff(record['timestamps'])]
    jump = innovation > .25 * np.maximum(dt / .1, .5)
    jump[0] = False
    valley = (masses.min(axis=1) >= .15) & (separation > 1.) & (contrast < .5)
    return dict(centers=centers, masses=masses, spread=spread, separation=separation,
                support_ratio=contrast, innovation=innovation, jump=jump, valley=valley,
                steps=steps, particle_support_available=np.full(frames, has_particles))


def mode_targets(base, stats, start, stop, strength):
    """输入局部窗口与两簇诊断，输出启发式连贯簇中心路径；仅供显式开启的探索对照。"""
    nodes, parents = [], []
    score = np.zeros(1)
    previous = base[start:start + 1]
    for t in range(start, stop):
        poses = stats['centers'][t] if stats['valley'][t] else base[t:t + 1]
        mass = stats['masses'][t] if stats['valley'][t] else np.ones(1)
        if t == start:
            cost = -np.log(mass + 1e-12)
            parent = np.zeros(len(poses), dtype=int)
        else:
            residual = poses[None] - previous[:, None] - stats['steps'][t]
            total = score[:, None] + strength * np.sum(residual ** 2, axis=-1) / .25 ** 2
            parent = total.argmin(axis=0)
            cost = total[parent, np.arange(len(poses))] - np.log(mass + 1e-12)
        nodes.append(poses)
        parents.append(parent)
        previous, score = poses, cost
    slot = int(score.argmin())
    target = np.empty((stop - start, 2))
    for i in range(len(nodes) - 1, -1, -1):
        target[i] = nodes[i][slot]
        slot = parents[i][slot]
    return target


def smooth_window(observations, steps, reliability, strength):
    """输入窗口观测、地图位移、可靠性及运动系数，输出三对角最小二乘位置解。"""
    n = len(observations)
    origin = observations[0]
    rhs = reliability[:, None] * (observations - origin)
    band = np.zeros((3, n))
    band[1] = reliability
    if n > 1:
        band[1, :-1] += strength
        band[1, 1:] += strength
        band[0, 1:] = band[2, :-1] = -strength
        rhs[:-1] -= strength * steps[1:]
        rhs[1:] += strength * steps[1:]
    return solve_banded((1, 1), band, rhs) + origin


def refine(record, stats=None, lag=5, strength=1., trigger='either',
           mode_centers=False, max_correction=.5):
    """输入已校验记录与固定参数，输出修正位姿和门控；第 t 帧仅使用截至 t+lag 的数据。"""
    if (not isinstance(lag, (int, np.integer)) or lag < 0
            or not np.isfinite([strength, max_correction]).all() or strength <= 0 or max_correction <= 0):
        raise ValueError('lag >= 0, strength > 0 and max_correction > 0 required')
    stats = analyze(record) if stats is None else stats
    base = np.asarray(record['pf_pose'], dtype=float)
    result = base.copy()
    events = dict(jump=stats['jump'], valley=stats['valley'],
                  either=stats['jump'] | stats['valley'],
                  all=np.ones(len(base), dtype=bool))[trigger]
    gate = np.zeros(len(base))
    for t in range(len(base)):
        start, stop = max(0, t - lag), min(len(base), t + lag + 1)
        indices = np.arange(start, stop)
        gate[t] = np.max(events[start:stop] * (1 - np.abs(indices - t) / (lag + 1)))
        if gate[t] == 0 or lag == 0:
            continue
        observed = (mode_targets(base[:, :2], stats, start, stop, strength)
                    if mode_centers else base[start:stop, :2])
        reliability = np.ones(stop - start)
        reliability[stats['jump'][start:stop] | stats['valley'][start:stop]] = .25
        smoothed = smooth_window(observed, stats['steps'][start:stop], reliability, strength)
        delta = gate[t] * (smoothed[t - start] - base[t, :2])
        delta *= min(1., max_correction / max(np.linalg.norm(delta), 1e-12))
        result[t, :2] += delta
    return result, gate


@dataclass(frozen=True)
class WindowRefineResult:
    """输入位姿、门控和诊断数组，封装独立后处理结果；不持有模型或滤波器引用。"""

    poses: np.ndarray
    gate: np.ndarray
    diagnostics: dict


class WindowRefinePlugin:
    """输入固定参数创建默认关闭的插件；process 返回新数组，允许无粒子的模型接入。"""

    def __init__(self, enabled=False, lag=5, strength=1., trigger='either',
                 mode_centers=False, max_correction=.5):
        """输入启用开关、未来帧数和优化参数，校验后保存；不加载模型或消耗随机数。"""
        if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer)) or lag < 0:
            raise ValueError('lag must be a nonnegative integer')
        if not np.isfinite([strength, max_correction]).all() or strength <= 0 or max_correction <= 0:
            raise ValueError('strength and max_correction must be positive and finite')
        if trigger not in ('either', 'jump', 'valley', 'all'):
            raise ValueError('Unknown trigger')
        self.enabled = bool(enabled)
        self.options = dict(lag=int(lag), strength=float(strength), trigger=trigger,
                            mode_centers=bool(mode_centers), max_correction=float(max_correction))

    def process(self, timestamps, poses, *, actions=None, map_steps=None,
                particles=None, weights=None, initial_pose=None):
        """输入 T×3 预测、时间戳及动作/地图位移，输出修正结果；无效预测保留且切断窗口。

        actions[t] 是 t-1 到 t 的上一帧机体系位移；particles 为 T×P×2/3，
        weights 为同批重采样前后验。首帧动作不参与窗口约束。关闭时只复制位姿。
        """
        original = np.asarray(poses)
        if original.ndim != 2 or original.shape[1] != 3:
            raise ValueError('poses must have shape Tx3')
        count = len(original)
        gate = np.zeros(count)
        valid = np.isfinite(original).all(axis=1)
        diagnostics = dict(valid=valid, jump=np.zeros(count, dtype=bool),
                           valley=np.zeros(count, dtype=bool),
                           particle_support_available=np.zeros(count, dtype=bool))
        for key in ('spread', 'support_ratio', 'innovation'):
            diagnostics[key] = np.full(count, np.nan)
        if not self.enabled:
            return WindowRefineResult(original.copy(), gate, diagnostics)
        stamps = np.asarray(timestamps, dtype=float)
        if stamps.shape != (count,) or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
            raise ValueError('timestamps must be finite, strictly increasing and match poses')
        if (actions is None) == (map_steps is None):
            raise ValueError('Provide exactly one of actions or map_steps')
        motion = np.asarray(actions if actions is not None else map_steps, dtype=float)
        allowed = (2, 3) if actions is not None else (2,)
        if motion.ndim != 2 or motion.shape[0] != count or motion.shape[1] not in allowed or not np.isfinite(motion).all():
            raise ValueError('Motion must be finite Tx2 (or Tx3 body actions)')
        if (particles is None) != (weights is None):
            raise ValueError('particles and posterior weights must be supplied together')
        if particles is None and (self.options['trigger'] == 'valley' or self.options['mode_centers']):
            raise ValueError('valley and mode_centers require real particles and posterior weights')
        if particles is not None:
            particles, weights = np.asarray(particles, dtype=float), np.asarray(weights, dtype=float)
            if (particles.ndim != 3 or particles.shape[0] != count or particles.shape[1] == 0
                    or particles.shape[2] not in (2, 3) or weights.shape != particles.shape[:2]):
                raise ValueError('Expected particles TxPx2/3 and weights TxP')
            if (not np.isfinite(particles[valid]).all() or not np.isfinite(weights[valid]).all()
                    or np.any(weights[valid] < 0) or not np.allclose(weights[valid].sum(1), 1., rtol=0, atol=1e-6)):
                raise ValueError('Finite particles and normalized nonnegative posterior weights required')
        if initial_pose is not None:
            initial_pose = np.asarray(initial_pose, dtype=float)
            if initial_pose.shape != (3,) or not np.isfinite(initial_pose).all():
                raise ValueError('initial_pose must be finite with shape (3,)')
        result = original.astype(float, copy=True)
        # 失败帧原样保留，不插值补全，不允许窗口跨过失败帧改变覆盖率。
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        for start, stop in zip(edges[::2], edges[1::2]):
            section = slice(start, stop)
            record = dict(timestamps=stamps[section], pf_pose=result[section].copy(),
                          initial_pose=initial_pose if start == 0 and initial_pose is not None else result[start].copy())
            record['actions' if actions is not None else 'map_steps'] = motion[section]
            if particles is not None:
                record.update(poses=particles[section], weights=weights[section])
            stats = analyze(record)
            result[section], gate[section] = refine(record, stats, **self.options)
            for key in diagnostics:
                if key != 'valid':
                    diagnostics[key][section] = stats[key]
        return WindowRefineResult(result, gate, diagnostics)

    def process_record(self, record):
        """输入原 m7q2-v9rx candidates.npz 字典，输出统一插件结果；兼容旧似然缓存。"""
        kwargs = {}
        if self.enabled:
            if 'map_steps' in record:
                kwargs['map_steps'] = record['map_steps']
            else:
                kwargs['actions'] = record['actions']
            if 'poses' in record:
                kwargs.update(particles=record['poses'], weights=posterior_weights(record))
            kwargs['initial_pose'] = record.get('initial_pose')
        return self.process(record['timestamps'], record['pf_pose'], **kwargs)
