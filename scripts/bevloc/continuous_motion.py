"""将连续相机VO转换后的机体动作送入BEVLoc运动因子，不读取任何GT。"""
from types import SimpleNamespace
import numpy as np


def native_motion_frame(action):
    """输入前左/逆时针SE2动作，返回原生因子图需要的前右/顺时针运动帧。"""
    from pyquaternion import Quaternion
    action = np.asarray(action, dtype=float)
    if action.shape != (3,) or not np.isfinite(action).all():
        raise ValueError('Expected finite local body SE2 action')
    return SimpleNamespace(rob_pos=np.array([action[0], -action[1], 0.]),
                           q=Quaternion(axis=[0, 0, 1], angle=float(-action[2])))


def install_continuous_motion():
    """无输入，以进程内适配替换BEVLoc运动帧来源，返回必须每窗显式赋值的独立VO上下文。"""
    from state_estimation.factor_graphs import BEVLocFactorGraph, SE2VOFactorGraph
    context = {'action': None}
    original = SE2VOFactorGraph.process

    def process(graph, legacy_frame):
        """输入原图和旧窗口帧，用连续VO动作构造相同原Between因子；不改变地图因子或噪声。"""
        if context['action'] is None:
            raise RuntimeError('Continuous VO action must be supplied before native test_step')
        return original(graph, native_motion_frame(context['action']))

    BEVLocFactorGraph.process = process
    return context
