"""场景隔离生命周期回归；使用官方PF和CPU小网络，不作为定位精度结果。"""
import copy
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'external/bev-patch-pf/src')]
from geofusion.evaluation.scene_isolation import BFSceneReset, BEVLocSceneReset, SceneRandomState
from particle_filter import ParticleFilter


class SceneIsolationTests(unittest.TestCase):
    """输入真实PF状态与小型BEVLoc接口，验证状态/随机数恢复和权重保持。"""

    def test_random_snapshot_restores_all_cpu_generators(self):
        """输入三种CPU随机流，消费后恢复，输出逐元素相同的下一批随机数。"""
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        snapshot = SceneRandomState()
        first = (random.random(), np.random.normal(size=10), torch.randn(10))
        snapshot.restore()
        second = (random.random(), np.random.normal(size=10), torch.randn(10))
        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertTrue(torch.equal(first[2], second[2]))

    def test_official_bf_returns_to_identical_initial_particles_after_motion_and_resample(self):
        """输入已运动/重采样/污染EMA的官方PF，重置后初始粒子及后续噪声完全相同。"""
        np.random.seed(42)
        torch.manual_seed(42)
        model = torch.nn.Linear(1, 1)
        pf = ParticleFilter(model, n_particles=16, n_eff_threshold=.3,
            resample_noise_sigma=(.1, .1, .1), action_gain=(1., 1., 1.), drift_gain=(1., 1., 1.),
            aerial_image_resize=(768, 768), var_ema_alpha=.2, var_temp=.3, var_gamma=2., likelihood_temp=1.)
        reset = BFSceneReset(pf)
        reference = None
        for iteration in range(2):
            reset.reset()
            self.assertEqual(pf.observation_model.var_ema, 1.)
            self.assertEqual(len(pf.motion_model.action_buffer), 0)
            np.testing.assert_array_equal(pf._pose, np.zeros(3))
            pf.initialize(np.array([10., 20., .3]), np.array([3., 3., .174]))
            pf.predict(np.array([.2, -.1, .02]))
            actual = np.array([[p.x, p.y, p.theta] for p in pf.particles])
            if reference is None:
                reference = actual
            else:
                np.testing.assert_array_equal(reference, actual)
            pf.observation_model.var_ema = .0123
            for p in pf.particles:
                p.weight = 0.
            pf.particles[0].weight = 1.
            self.assertTrue(pf.resample())
            pf.predict(np.array([1., 2., .1]))

    def test_bevloc_resets_nested_state_without_changing_weights(self):
        """输入污染的标定、图、先验和临时窗，恢复构造态且保留网络参数。"""
        model = torch.nn.Linear(1, 1)
        model.cam_calib = dict(K=np.eye(3), E=np.eye(4))
        model.aero_bev = SimpleNamespace(prior_loc=None, prior_yaw=0.)
        model.k = model.traj_num = 0
        reset = BEVLocSceneReset(model)
        weights = copy.deepcopy(model.state_dict())
        model.cam_calib['K'][0, 0] = 999.
        model.aero_bev.prior_loc = np.array([1., 2.])
        model.aero_bev.prior_yaw = 1.
        model.aero_bev.grid_cells_coarse = [object()]
        model.k = 7
        model.traj_num = 3
        model.vo_factor_graph = object()
        model.projection_frames = [object()]
        reset.reset()
        np.testing.assert_array_equal(model.cam_calib['K'], np.eye(3))
        self.assertIsNone(model.aero_bev.prior_loc)
        self.assertEqual(model.aero_bev.prior_yaw, 0.)
        self.assertFalse(hasattr(model.aero_bev, 'grid_cells_coarse'))
        self.assertFalse(hasattr(model, 'projection_frames'))
        self.assertIsNone(model.vo_factor_graph)
        self.assertEqual(model.k, 0)
        for key, value in weights.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
