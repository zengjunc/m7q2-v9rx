"""复用原生BEVLoc因子图和固定尺寸地图采样接口，不包含参考辅助推理循环。"""
import numpy as np
import torch
from types import SimpleNamespace,MethodType
from geometry import fixed_crop

class NativeGraph:
    """适配原BEVLocFactorGraph的N/E与前右坐标，保持其运动因子、地图因子和先验噪声。"""

    def __init__(self,initial):
        """输入绝对ENU起点，建立以起点为原点的原生因子图，无返回值。"""
        import gtsam
        from state_estimation.factor_graphs import BEVLocFactorGraph
        self.gtsam = gtsam
        self.origin = np.asarray(initial[:2]).copy()
        raw_angle = initial[2]-np.pi/2
        q = torch.tensor([0.,0.,np.sin(raw_angle/2),np.cos(raw_angle/2)])
        self.graph = BEVLocFactorGraph(np.zeros(2),q)
        self.pose = gtsam.Pose2(0.,0.,np.pi/2-initial[2])

    def predict(self,action):
        """输入前左/逆时针局部动作，转前右/顺时针后加入原Between因子，返回ENU预测。"""
        from pyquaternion import Quaternion
        movement = self.gtsam.Pose2(float(action[0]),float(-action[1]),float(-action[2]))
        frame = SimpleNamespace(rob_pos=np.array([action[0],-action[1],0.]),
            q=Quaternion(axis=[0,0,1],angle=float(-action[2])))
        expected = self.pose.compose(movement)
        self.graph.process(frame)
        # 原实现以更新后角度构造初值；改用标准SE2组合，仅修正优化初值，不改变因子。
        self.graph.values.update(self.graph.latest_pose_key,expected)
        self.graph.init_loc = np.array([expected.x(),expected.y()])
        self.graph.yaw = expected.theta()
        self.pose = expected
        return self.enu()

    def add_match(self,position,yaw,sigma):
        """输入绝对EN地图位置、ENU朝向和米制标准差，转换后加入原地图先验因子。"""
        self.graph.add_reg_factor(np.asarray(position)-self.origin,np.pi/2-yaw,np.asarray(sigma))

    def optimize(self):
        """无输入，运行原优化器并回存优化初值，返回绝对ENU位姿。"""
        north,east,bearing = self.graph.opt()
        self.pose = self.gtsam.Pose2(north,east,bearing)
        self.graph.values = self.graph.opt_values
        self.graph.init_loc = np.array([north,east])
        self.graph.yaw = bearing
        return self.enu()

    def enu(self):
        """无输入，将当前原生N/E/北向角状态转换为绝对ENU位姿。"""
        yaw = np.pi/2-self.pose.theta()
        return np.r_[self.origin+[self.pose.y(),self.pose.x()],np.arctan2(np.sin(yaw),np.cos(yaw))]


def install_crop(aero,valid,view_resolution=.3):
    """输入原地图包装器、有效掩码和模型采样分辨率，安装实例级定尺寸采样，无返回值。"""
    source_resolution=aero.coord_tform.resolution.copy()
    source_origin=aero.coord_tform.origin.copy()
    aero.coord_tform.resolution=np.array([view_resolution,-view_resolution])
    def crop(self,easting,northing,yaw=0.,mode='map',override_size=None):
        """输入原裁剪参数，返回固定尺寸BGR图块并保存本次有效区域掩码。"""
        center = [(float(np.asarray(easting).item())-source_origin[0])/source_resolution[0],
                  (float(np.asarray(northing).item())-source_origin[1])/source_resolution[1]]
        size = self.crop_size if override_size is None else override_size
        if mode == '3DoF_Single':
            raise ValueError('本评测只使用map与3DoF_Multi')
        chip,self.last_valid = fixed_crop(self.img,valid,center,0. if mode=='map' else float(yaw),size,
                                         pixel_scale=view_resolution/abs(source_resolution[0]))
        return chip
    aero.extract_chip_from_en = MethodType(crop,aero)

