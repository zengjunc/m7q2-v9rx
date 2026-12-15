"""独立场景协议：保存模型构造后的随机状态，完整恢复BF的可变推理状态。"""
import copy
import hashlib
import pickle
import random

import numpy as np
import torch


class SceneRandomState:
    """输入当前进程随机状态，提供可重复恢复；不重新初始化网络权重。"""

    def __init__(self):
        """无输入，捕获Python、NumPy、Torch及已初始化CUDA生成器，输出独立快照。"""
        self.python = random.getstate()
        self.numpy = copy.deepcopy(np.random.get_state())
        self.torch = torch.get_rng_state().clone()
        self.cuda = [x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None

    def restore(self):
        """无输入，恢复全部已捕获生成器，不消耗随机数。"""
        random.setstate(self.python)
        np.random.set_state(copy.deepcopy(self.numpy))
        torch.set_rng_state(self.torch.clone())
        if self.cuda is not None:
            torch.cuda.set_rng_state_all([x.clone() for x in self.cuda])

    def fingerprint(self):
        """无输入，返回快照内容摘要，便于核对不同调度任务的初始随机条件。"""
        digest = hashlib.sha256(pickle.dumps((self.python, self.numpy), protocol=4))
        digest.update(self.torch.numpy().tobytes())
        for state in self.cuda or []:
            digest.update(state.cpu().numpy().tobytes())
        return digest.hexdigest()


class BFSceneReset:
    """输入已完成权重加载的官方PF，恢复所有已审计场景状态和模型构造后随机快照。"""

    def __init__(self, pf):
        """输入PF实例，核验官方状态接口并捕获初始随机状态；不修改external源码。"""
        if not all(hasattr(pf, key) for key in ('particles', '_pose', '_pose_valid', 'motion_model', 'observation_model')):
            raise TypeError('Unrecognized PF lifecycle')
        if not hasattr(pf.motion_model, 'action_buffer') or not hasattr(pf.observation_model, 'var_ema'):
            raise TypeError('Unrecognized PF observation/motion state')
        self.pf = pf
        self.rng = SceneRandomState()

    def reset(self):
        """无输入，清空粒子及动作历史、恢复EMA=1和零位姿缓存，并恢复独立场景随机条件。"""
        self.pf.reset()
        self.pf.motion_model.action_buffer.clear()
        self.pf.observation_model.var_ema = 1.
        self.pf._pose = np.zeros(3, dtype=np.float64)
        self.pf._pose_valid = False
        self.rng.restore()
        if self.pf.particles or self.pf.motion_model.action_buffer or self.pf.observation_model.var_ema != 1.:
            raise RuntimeError('Incomplete scene reset')


class BEVLocSceneReset:
    """输入重训BEVLoc，恢复相机标定、地图先验及图状态；指标由原场景循环新建。"""

    def __init__(self, model):
        """输入完成权重加载的模型，保存构造态标定、地图先验、临时字段及随机快照。"""
        self.model = model
        self.cam_calib = copy.deepcopy(model.cam_calib)
        self.aero_keys = ('prior_loc', 'prior_yaw', 'grid_cells_coarse')
        self.aero_initial = {key: copy.deepcopy(getattr(model.aero_bev, key))
                             for key in self.aero_keys if hasattr(model.aero_bev, key)}
        self.rng = SceneRandomState()

    def reset(self):
        """无输入，恢复每场景图、VO包装、计数器、原始相机内参和地图先验，保留网络权重。"""
        model = self.model
        for key in ('vo_factor_graph', 'vio_factor_graph', 'bevloc_factor_graph', 'odom_wrapper', 'imu_proc', 'prior_loc'):
            setattr(model, key, None)
        model.k = model.traj_num = 0
        model.cam_calib = copy.deepcopy(self.cam_calib)
        for key in self.aero_keys:
            if key in self.aero_initial:
                setattr(model.aero_bev, key, copy.deepcopy(self.aero_initial[key]))
            elif hasattr(model.aero_bev, key):
                delattr(model.aero_bev, key)
        for key in ('projection_frames', 'motion_frame', 'sensor_timestamp'):
            if hasattr(model, key):
                delattr(model, key)
        model.eval()
        self.rng.restore()
