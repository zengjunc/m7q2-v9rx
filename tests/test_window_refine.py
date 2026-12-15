"""短窗口迁移回归：合成算法语义、模型无关接口、时间/坐标适配和离线命令；不是科研成绩。"""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from geofusion.plugins.window_refine import WindowRefinePlugin, analyze, odometry_steps, posterior_weights, smooth_window
from geofusion.plugins.window_refine_io import actions_from_vo, load_actions, load_trajectory, match_timestamps


def toy_record(frames=31):
    """输入帧数，输出直线行驶的预测、局部动作及确定性单峰粒子记录。"""
    rng = np.random.default_rng(13)
    stamps = np.arange(frames) * .1
    base = np.column_stack([stamps, np.zeros((frames, 2))])
    cloud = rng.normal(0, .04, (frames, 128, 3)) + base[:, None]
    return dict(poses=cloud, weights=np.full((frames, 128), 1 / 128),
                pf_pose=base, timestamps=stamps, initial_pose=np.array([-.1, 0, 0]),
                actions=np.tile([.1, 0, 0], (frames, 1)))


def load_module(name, path):
    """输入模块名与本工程脚本路径，输出仅导入的模块对象，不执行其命令入口。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WindowRefineTests(unittest.TestCase):
    """输入合成记录，检验原算法语义、插件开关及异常帧处理的不变性。"""

    def test_disabled_identity_dtype_missing_motion_and_rng(self):
        """无运动输入且关闭时输出逐元素相同，保留 dtype/失败帧并不消耗全局随机数。"""
        poses = toy_record()['pf_pose'].astype(np.float32)
        poses[7] = np.nan
        state = np.random.get_state()
        result = WindowRefinePlugin().process(None, poses)
        after = np.random.get_state()
        np.testing.assert_array_equal(result.poses, poses)
        self.assertEqual(result.poses.dtype, poses.dtype)
        self.assertFalse(np.shares_memory(poses, result.poses))
        for a, b in zip(state, after):
            np.testing.assert_array_equal(a, b)

    def test_body_forward_rotates_into_map_north(self):
        """输入北向航向及前向动作，输出地图北向位移。"""
        record = toy_record(3)
        record['initial_pose'][2] = np.pi / 2
        record['pf_pose'][:, 2] = np.pi / 2
        np.testing.assert_allclose(odometry_steps(record), [[0, .1]] * 3, atol=1e-12)

    def test_turn_unchanged(self):
        """输入与里程计一致的正常转弯，强制窗口也不能把转弯拉直。"""
        record = toy_record()
        record['pf_pose'][:, 2] = np.linspace(0, 1., 31)
        record['pf_pose'][:, :2] = record['initial_pose'][:2] + np.cumsum(odometry_steps(record), axis=0)
        result = WindowRefinePlugin(True, trigger='all').process_record(record)
        np.testing.assert_allclose(result.poses, record['pf_pose'], atol=1e-10)

    def test_outlier_cap_heading_and_input_unchanged(self):
        """输入单帧异常，输出局部抑制且不越上限、不改航向、不改调用方任何记录。"""
        record = toy_record()
        record['pf_pose'][15, 1] = 1.
        original = {key: value.copy() for key, value in record.items()}
        result = WindowRefinePlugin(True, trigger='jump').process_record(record)
        self.assertLess(abs(result.poses[15, 1]), 1.)
        self.assertGreater(result.gate[15], 0)
        np.testing.assert_array_equal(result.poses[:, 2], record['pf_pose'][:, 2])
        np.testing.assert_array_equal(result.poses[:10], record['pf_pose'][:10])
        self.assertLessEqual(np.linalg.norm(result.poses - record['pf_pose'], axis=1).max(), .5 + 1e-10)
        for key in record:
            np.testing.assert_array_equal(record[key], original[key])

    def test_future_lag_and_prefix_stability(self):
        """输入完整轨迹、截断前缀和远期扰动，已达到等待帧数的输出保持一致。"""
        record = toy_record()
        record['pf_pose'][15, 1] = 1.
        plugin = WindowRefinePlugin(True, lag=3, trigger='all')
        full = plugin.process_record(record).poses
        prefix = {key: value[:20] if key != 'initial_pose' else value for key, value in record.items()}
        np.testing.assert_allclose(full[:17], plugin.process_record(prefix).poses[:17], atol=1e-12)
        record['pf_pose'][20:, :2] += 100
        record['poses'][20:, :, :2] += 100
        record['timestamps'][20:] += 100
        np.testing.assert_allclose(full[:17], plugin.process_record(record).poses[:17], atol=1e-12)

    def test_zero_lag_and_single_frame_identity(self):
        """输入零延迟或仅一帧记录，输出原始位置。"""
        record = toy_record()
        record['pf_pose'][15, 1] = 1.
        result = WindowRefinePlugin(True, lag=0, trigger='all').process_record(record)
        np.testing.assert_array_equal(result.poses, record['pf_pose'])
        one = toy_record(1)
        np.testing.assert_array_equal(WindowRefinePlugin(True, trigger='all').process_record(one).poses, one['pf_pose'])

    def test_particle_valley_and_broad_gaussian(self):
        """输入双峰粒子能检出均值支持不足，输入宽单峰则不能只因扩散而误触发。"""
        record = toy_record(3)
        record['poses'][:, :64, 1] -= 3
        record['poses'][:, 64:, 1] += 3
        self.assertTrue(analyze(record)['valley'].all())
        record = toy_record()
        record['poses'] = record['pf_pose'][:, None] + 100 * (record['poses'] - record['pf_pose'][:, None])
        result = WindowRefinePlugin(True).process_record(record)
        self.assertFalse(result.diagnostics['valley'].any())
        np.testing.assert_array_equal(result.poses, record['pf_pose'])

    def test_legacy_weights_and_record(self):
        """输入旧似然及重采样标志，恢复真实后验并可通过旧 NPZ 接口修正。"""
        weights = posterior_weights(dict(log_likelihood=np.log([[.2, .8], [.9, .1], [.4, .6]]),
                                         resampled=np.array([False, True, False])))
        np.testing.assert_allclose(weights, [[.2, .8], [.18 / .26, .08 / .26], [.4, .6]])
        record = toy_record()
        expected = WindowRefinePlugin(True).process_record(record).poses
        record['log_likelihood'] = np.log(record.pop('weights'))
        record['resampled'] = np.zeros(31, dtype=bool)
        np.testing.assert_array_equal(WindowRefinePlugin(True).process_record(record).poses, expected)

    def test_utm_translation(self):
        """输入平移至大 UTM 坐标的窗口，输出保持相同的局部修正。"""
        values = np.array([[0., 0], [1., 1], [2., 0]])
        steps = np.tile([1., 0], (3, 1))
        origin = np.array([500000., 4500000.])
        expected = smooth_window(values, steps, np.ones(3), 1.)
        actual = smooth_window(values + origin, steps, np.ones(3), 1.) - origin
        np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_no_particles_and_map_steps_equivalent(self):
        """输入无粒子轨迹，机体系动作与地图位移两种接口输出一致并标记检测能力。"""
        record = toy_record()
        record['pf_pose'][15, 1] = 1.
        plugin = WindowRefinePlugin(True)
        a = plugin.process(record['timestamps'], record['pf_pose'], actions=record['actions'])
        b = plugin.process(record['timestamps'], record['pf_pose'], map_steps=odometry_steps(record))
        np.testing.assert_array_equal(a.poses, b.poses)
        self.assertFalse(a.diagnostics['particle_support_available'].any())
        self.assertTrue(a.diagnostics['jump'].any())

    def test_invalid_frames_are_retained_and_split_windows(self):
        """输入含失败帧的预测，输出保留覆盖率且失败帧后的突变不能影响之前窗口。"""
        record = toy_record()
        record['pf_pose'][15] = np.nan
        plugin = WindowRefinePlugin(True, trigger='all')
        first = plugin.process_record(record)
        record['pf_pose'][16:, :2] += 100
        second = plugin.process_record(record)
        np.testing.assert_array_equal(first.poses[:16], second.poses[:16])
        self.assertTrue(np.isnan(first.poses[15]).all())
        self.assertEqual(first.diagnostics['valid'].sum(), 30)

    def test_bad_configuration_and_inputs_rejected(self):
        """输入错位时间、缺少粒子、非法权重或优化参数，输出明确错误而非静默降级。"""
        for options in [dict(lag=-1), dict(lag=1.5), dict(strength=float('nan')),
                        dict(max_correction=0), dict(trigger='unknown')]:
            with self.assertRaises(ValueError):
                WindowRefinePlugin(**options)
        record = toy_record()
        for options in [dict(trigger='valley'), dict(mode_centers=True)]:
            with self.assertRaises(ValueError):
                WindowRefinePlugin(True, **options).process(record['timestamps'], record['pf_pose'], actions=record['actions'])
        record['weights'][0] *= 2
        with self.assertRaises(ValueError):
            WindowRefinePlugin(True).process_record(record)
        record = toy_record()
        record['timestamps'][3] = record['timestamps'][2]
        with self.assertRaises(ValueError):
            WindowRefinePlugin(True).process_record(record)


class WindowIOTests(unittest.TestCase):
    """输入临时预测和运动文件，验证三种模型格式及原有 VO 坐标约定的兼容性。"""

    def test_all_failed_record_cli_preserves_coverage(self):
        """输入全失败原版缓存和参考轨迹，命令仍保存零覆盖率与 null 指标，不伪造预测。"""
        cli = load_module('window_failed_cli', ROOT / 'scripts/postprocess_window_refine.py')
        record = toy_record(12)
        reference = record['pf_pose'].copy()
        record['pf_pose'][:] = np.nan
        with tempfile.TemporaryDirectory(prefix='window_failed_', dir=ROOT) as temporary:
            directory = Path(temporary)
            np.savez(directory / 'candidates.npz', **record)
            np.savetxt(directory / 'reference.csv', np.column_stack([record['timestamps'], reference]),
                       delimiter=',', header='timestamp,x,y,angle', comments='')
            output = directory / 'result'
            cli.main(['--record', str(directory / 'candidates.npz'), '--enable-window-refine',
                      '--reference', str(directory / 'reference.csv'), '--output', str(output)])
            report = json.loads((output / 'metrics.json').read_text())
            self.assertEqual(report['refined']['coverage'], 0.)
            self.assertEqual(report['refined']['lost_frame_fraction'], 1.)
            self.assertIsNone(report['refined']['ate_rmse_m'])
            self.assertIsNone(report['refined']['yaw_mae_deg'])
            self.assertTrue(np.isnan(load_trajectory(output / 'refined_traj.csv')[1]).all())

    def test_timestamp_alignment_is_absolute_and_unique(self):
        """输入大时间戳近邻、错位或重复值，输出匹配索引或明确拒绝。"""
        stamps = 1.7e9 + np.arange(5) * .1
        np.testing.assert_array_equal(match_timestamps(stamps, stamps + 1e-6), np.arange(5))
        for target in [stamps + .02, stamps[[0, 0, 2]], stamps + 100]:
            with self.assertRaises(ValueError):
                match_timestamps(stamps, target)

    def test_csv_cli_three_heading_formats_and_reference_isolation(self):
        """输入 angle/yaw/yaw_rad 三类 CSV，命令可开关、配对评分且真值变化不影响修正。"""
        cli = load_module('postprocess_window_refine_test', ROOT / 'scripts/postprocess_window_refine.py')
        record = toy_record()
        record['pf_pose'][15, 1] = 1.
        with tempfile.TemporaryDirectory(prefix='window_test_', dir=ROOT) as temporary:
            directory = Path(temporary)
            motion = directory / 'actions.csv'
            np.savetxt(motion, np.column_stack([record['timestamps'], record['actions']]), delimiter=',',
                       header='timestamp,dx,dy,dyaw', comments='')
            for index, heading in enumerate(['angle', 'yaw', 'yaw_rad']):
                trajectory = directory / f'traj{index}.csv'
                np.savetxt(trajectory, np.column_stack([record['timestamps'], record['pf_pose']]), delimiter=',',
                           header=f'timestamp,x,y,{heading}', comments='')
                output = directory / f'output{index}'
                cli.main(['--trajectory', str(trajectory), '--actions', str(motion),
                          '--enable-window-refine', '--output', str(output), '--reference', str(trajectory)])
                times, poses = load_trajectory(output / 'refined_traj.csv')
                expected = WindowRefinePlugin(True).process(record['timestamps'], record['pf_pose'], actions=record['actions'])
                np.testing.assert_array_equal(poses, expected.poses)
                np.testing.assert_array_equal(times, record['timestamps'])
                with self.assertRaises(SystemExit):
                    cli.main(['--trajectory', str(trajectory), '--output', str(output)])
            # 改变评分真值并重新运行；修正 CSV 应完全相同。
            reference = directory / 'reference.csv'
            wrong = record['pf_pose'].copy()
            wrong[:, :2] += 100
            np.savetxt(reference, np.column_stack([record['timestamps'], wrong]), delimiter=',',
                       header='timestamp,x,y,angle', comments='')
            output = directory / 'wrong_reference'
            cli.main(['--trajectory', str(trajectory), '--actions', str(motion), '--enable-window-refine',
                      '--output', str(output), '--reference', str(reference)])
            self.assertEqual((output / 'refined_traj.csv').read_bytes(), (directory / 'output0/refined_traj.csv').read_bytes())
            disabled = directory / 'disabled'
            cli.main(['--trajectory', str(trajectory), '--output', str(disabled)])
            np.testing.assert_array_equal(load_trajectory(disabled / 'refined_traj.csv')[1], record['pf_pose'])

    def test_vo_exact_official_convention_and_sparse_motion(self):
        """输入旋转平移 VO，官方适配输出与既有 BF/BEVLoc 几何相同，稀疏帧保留中间动作。"""
        sensor = load_module('window_test_sensor_math', ROOT / 'scripts/bevloc/sensor_math.py')
        stamps = np.arange(7) * .1
        rotations = Rotation.from_euler('xyz', np.column_stack([stamps * .2, stamps * .1, stamps])).as_quat()
        rows = np.column_stack([stamps, stamps, stamps ** 2, stamps * .3, rotations])
        with tempfile.TemporaryDirectory(prefix='window_vo_', dir=ROOT) as temporary:
            path = Path(temporary) / 'vo.csv'
            np.savetxt(path, rows, delimiter=',', header='timestamp,x,y,z,qx,qy,qz,qw', comments='')
            expected = sensor.planar_actions(sensor.body_poses(rows))
            actual = actions_from_vo(path, stamps, motion_frame='camera', cam_to_robot=sensor.CAM2ENU)
            np.testing.assert_allclose(actual, expected, atol=1e-15)
            sparse = actions_from_vo(path, stamps[[0, 3, 6]], motion_frame='camera', cam_to_robot=sensor.CAM2ENU)
            np.testing.assert_allclose(sparse[1], sensor.accumulated_motion(expected, 0, 3), atol=1e-15)
            np.testing.assert_allclose(sparse[2], sensor.accumulated_motion(expected, 3, 6), atol=1e-15)
            # 通用数据加载器使用直接 float64 外参，与 official 分支分别验证。
            transform = sensor.CAM2ENU.astype(float)
            poses = sensor.body_poses(rows, camera_frame=False)
            expected = sensor.planar_actions(transform @ poses @ np.linalg.inv(transform))
            actual = actions_from_vo(path, stamps, motion_frame='camera', cam_to_robot=transform, convention='dataset')
            np.testing.assert_allclose(actual, expected, atol=1e-15)

    def test_actions_reject_skipped_timestamps(self):
        """输入未组合的稀疏机体系动作，返回错误防止把单帧位移当作跨帧位移。"""
        with tempfile.TemporaryDirectory(prefix='window_actions_', dir=ROOT) as temporary:
            path = Path(temporary) / 'actions.csv'
            np.savetxt(path, [[0, 0, 0], [.1, .1, 0], [.2, .1, 0]], delimiter=',',
                       header='timestamp,dx,dy', comments='')
            with self.assertRaises(ValueError):
                load_actions(path, np.array([0., .2]))


if __name__ == '__main__':
    unittest.main()
