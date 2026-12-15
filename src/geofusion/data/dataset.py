"""基于审计清单读取数据；常规推理不加载标签；显式GT运动诊断只暴露相对增量。"""
from dataclasses import dataclass
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from geofusion.geometry.se2 import wrap_angle


def planar_gt_increments(poses):
    """输入有限N×3世界平面GT，输出N×3上一帧机器人系运动增量；首帧为零，无绝对位姿输出。"""
    poses=np.asarray(poses,dtype=np.float64)
    if poses.ndim!=2 or poses.shape[1]!=3 or len(poses)==0 or not np.isfinite(poses).all():
        raise ValueError("Expected finite nonempty Nx3 planar GT")
    actions=np.zeros_like(poses);delta=poses[1:,:2]-poses[:-1,:2]
    c,s=np.cos(poses[:-1,2]),np.sin(poses[:-1,2])
    actions[1:,0]=c*delta[:,0]+s*delta[:,1]
    actions[1:,1]=-s*delta[:,0]+c*delta[:,1]
    actions[1:,2]=wrap_angle(np.diff(poses[:,2]))
    return actions


@dataclass(frozen=True)
class InferenceFrame:
    """输入传感器、标定和相对运动字段，输出不含 GT 的只读单帧容器。"""
    sequence_id: str
    frame_id: str
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray
    depth_type: str
    camera_intrinsics: np.ndarray
    camera_extrinsics: np.ndarray
    odometry_delta: np.ndarray | None
    aerial_map_ref: str
    validity_masks: np.ndarray


class TartanDrive2Dataset:
    """输入统一配置、审计清单及轨迹，输出无标签传感器帧；拒绝错位文件。"""
    def __init__(self,config,sequence_id,manifest_path,require_motion=True):
        """输入配置字典、轨迹 ID、manifest 路径，建立严格匹配的只读索引。"""
        self.config,self.sequence_id = config,sequence_id
        manifest = json.loads(Path(manifest_path).read_text())
        self.root = Path(config['dataset']['root']).resolve(strict=True)
        migration = self.root / '.author_refresh_state.json'
        if migration.is_file() and json.loads(migration.read_text()).get('status') != 'completed':
            raise ValueError('Dataset author refresh is in progress; use the frozen evaluation inputs or wait for completion')
        if str(self.root)!=manifest['root'] or manifest['dataset']!='TartanDrive2':
            raise ValueError('Manifest does not match dataset root')
        seq = self.root/sequence_id
        if seq.parent!=self.root or sequence_id not in {s['sequence_id'] for s in manifest['sequences']}:
            raise ValueError('Unknown sequence')
        self.rgb_paths = sorted((seq/'color').glob('*.png'))
        self.depth_paths = sorted((seq/config['dataset']['depth_dir']).glob('*.png'))
        if [p.stem for p in self.rgb_paths]!=[p.stem for p in self.depth_paths]:
            raise ValueError('RGB/depth frame ID mismatch')
        self.timestamps = np.atleast_1d(np.loadtxt(seq/'timestamps.txt'))
        if len(self.timestamps)!=len(self.rgb_paths) or not np.all(np.diff(self.timestamps)>0):
            raise ValueError('Invalid timestamps')
        self.k = np.asarray(config['calibration']['intrinsics'],dtype=np.float64)
        self.cam2robot = np.asarray(config['calibration']['cam_to_robot'],dtype=np.float64)
        if not require_motion:
            # 单帧匹配训练不需要里程计；明确返回 None，禁止构造假运动。
            self.actions = None
            return
        motion_path = seq/config['dataset']['motion_file']
        if not motion_path.exists():
            raise FileNotFoundError(f'Independent motion prior missing: {motion_path}')
        motion = np.atleast_2d(np.genfromtxt(motion_path,delimiter=',',skip_header=1))
        if len(motion)!=len(self.timestamps) or not np.allclose(motion[:,0],self.timestamps,atol=1e-5,rtol=0):
            raise ValueError('Motion timestamps not synchronized; no padding or index truncation allowed')
        if not np.isfinite(motion).all():
            raise ValueError('Nonfinite motion')
        self.k = np.asarray(config['calibration']['intrinsics'],dtype=np.float64)
        self.cam2robot = np.asarray(config['calibration']['cam_to_robot'],dtype=np.float64)
        motion_format=config['dataset'].get('motion_format','quaternion_pose')
        if motion_format=='planar_gt_diagnostic':
            if motion.shape[1]!=4 or config['dataset']['motion_file']!='odom.csv' or config['dataset']['motion_frame']!='robot':
                raise ValueError('GT diagnostic requires timestamp,x,y,angle in world planar coordinates')
            self.actions=planar_gt_increments(motion[:,1:4])
            return
        if motion_format!='quaternion_pose' or motion.shape[1]!=8:
            raise ValueError('Ordinary VO requires timestamp,x,y,z,qx,qy,qz,qw; odom.csv only via explicit GT diagnostic')
        poses = np.tile(np.eye(4),(len(motion),1,1))
        poses[:,:3,:3] = Rotation.from_quat(motion[:,4:8]).as_matrix()
        poses[:,:3,3] = motion[:,1:4]
        if config['dataset']['motion_frame']=='camera':
            poses = self.cam2robot@poses@np.linalg.inv(self.cam2robot)
        elif config['dataset']['motion_frame']!='robot':
            raise ValueError('Unknown motion frame')
        delta = np.linalg.inv(poses[:-1])@poses[1:]
        self.actions = np.zeros((len(motion),3))
        self.actions[1:,:2] = delta[:,:2,3]
        self.actions[1:,2] = np.arctan2(delta[:,1,0],delta[:,0,0])

    def __len__(self):
        """无输入，输出轨迹帧数。"""
        return len(self.timestamps)

    def __getitem__(self,index):
        """输入帧索引，输出 RGB、米制深度、标定和独立 VO 增量；无当前真实位姿。"""
        rgb = cv2.imread(str(self.rgb_paths[index]),cv2.IMREAD_COLOR)
        raw = cv2.imread(str(self.depth_paths[index]),cv2.IMREAD_UNCHANGED)
        if rgb is None or raw is None:
            raise ValueError(f'Unreadable image at {index}')
        if raw.shape!=rgb.shape[:2] or raw.dtype!=np.uint16:
            raise ValueError('Unexpected depth encoding or unregistered shape')
        depth = raw.astype(np.float32)*self.config['dataset']['depth_scale_to_m']
        valid = np.isfinite(depth)&(depth>=.1)&(depth<=65.5)
        depth[~valid] = 0
        return InferenceFrame(self.sequence_id,self.rgb_paths[index].stem,float(self.timestamps[index]),cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),depth,'metric_z',self.k.copy(),self.cam2robot.copy(),None if self.actions is None else self.actions[index].copy(),self.config['dataset']['aerial_map'],valid)


def load_config(path):
    """输入 YAML 路径，输出配置字典；相对工程路径由调用端解析。"""
    return yaml.safe_load(Path(path).read_text())
