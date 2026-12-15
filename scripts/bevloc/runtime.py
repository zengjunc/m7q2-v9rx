"""在进程内适配固定官方BEVLoc源码：完整权重离线初始化、无界面及无GT候选网格。"""
from pathlib import Path
import importlib.util
import sys

PROJECT = Path(__file__).resolve().parents[2]


def prepare_runtime(initial_sigma):
    """输入共同起点先验标准差，输出官方BEVLoc类；不修改external文件或网络参数结构。"""
    sys.path[:0] = [str(PROJECT / 'external/BEVLoc'), str(PROJECT / 'external/robot-eye')]
    import torch
    import torchvision.models as vision
    from transformers import Dinov2Backbone, Dinov2Config
    constructor = vision.resnet101

    def resnet_without_initial_download(*args, **kwargs):
        """输入ResNet构造参数，输出被完整checkpoint覆盖的同结构随机初始化网络。"""
        kwargs['pretrained'] = False
        kwargs.pop('weights', None)
        return constructor(*args, **kwargs)

    def dino_without_initial_download(cls, name, *args, **kwargs):
        """输入官方DINO-Base初始化请求，输出完整checkpoint对应的同结构骨干。"""
        if name != 'facebook/dinov2-base':
            raise ValueError(f'Unexpected DINO model: {name}')
        return cls(Dinov2Config(image_size=518, patch_size=14,
                               out_indices=kwargs.get('out_indices', [0, 1, 2, 3])))

    vision.resnet101 = resnet_without_initial_download
    Dinov2Backbone.from_pretrained = classmethod(dino_without_initial_download)
    # 仅将未使用的ROS导出依赖设为不可用；官方匹配/统计函数仍从原源码加载。
    utility_path = PROJECT / 'external/BEVLoc/aeromatch/eval/eval_utils.py'
    utility_name = 'aeromatch.eval.eval_utils'
    spec = importlib.util.spec_from_file_location(utility_name, utility_path)
    utility = importlib.util.module_from_spec(spec)
    source = utility_path.read_text().replace('import rospy\n', 'rospy = None\n')
    source = source.replace('from geometry_msgs.msg import PoseStamped\n', 'PoseStamped = None\n')
    exec(compile(source, str(utility_path), 'exec'), utility.__dict__)
    sys.modules[utility_name] = utility
    import aeromatch.models.ground_networks as ground
    import aeromatch.models.bev_loc as model
    import aeromatch.utils.aerial_processing as aerial
    import state_estimation.factor_graphs as graphs
    import gtsam
    import numpy as np

    def headless_trajectory(*args, **kwargs):
        """输入可视化构造请求，返回None；不影响网络或定位计算。"""
        return None

    def headless_features(self, trajectory):
        """输入场景编号，保存编号并禁用特征视频输出，无定位状态变更。"""
        self.traj_num = trajectory
        self.feat_viz = None

    def reference_free_grid(self, gps_locs, grid_size, padding, yaw_deg=0.0):
        """输入预测裁图先验及官方网格参数，输出官方同序候选块；拒绝GT/GPS标签。"""
        if gps_locs is not None:
            raise ValueError('GT/GPS labels are forbidden during inference')
        chip = self.extract_chip_from_en(self.prior_loc[0], self.prior_loc[1], yaw_deg,
                                         mode='map', override_size=self.crop_size)
        self.grid_cells_coarse = []
        locations = []
        for i in range(padding, chip.shape[0] - padding - grid_size[0] // 2, grid_size[0] // 2):
            for j in range(padding, chip.shape[1] - padding - grid_size[1] // 2, grid_size[1] // 2):
                patch = chip[i:i + grid_size[0], j:j + grid_size[1]]
                if patch.shape[:2] == tuple(grid_size[:2]):
                    locations.append(torch.tensor([j + grid_size[1] // 2, i + grid_size[0] // 2]))
                    self.grid_cells_coarse.append(torch.tensor(patch))
        if not self.grid_cells_coarse:
            return None, None, None
        return torch.stack(self.grid_cells_coarse).permute(0, 3, 1, 2).float() / 255, torch.stack(locations), None

    ground.BEVLiftNet.set_traj = headless_features
    model.TrajTracer = headless_trajectory
    aerial.AeroBEVNetWrapper.divide_fine_map_grid = reference_free_grid
    graphs.PRIOR_NOISE_SE2 = gtsam.noiseModel.Diagonal.Sigmas(np.asarray(initial_sigma))
    return model.BEVLoc
