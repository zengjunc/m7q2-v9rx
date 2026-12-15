"""从历史预测粒子裁剪地图；不接受当前 GT。"""
from dataclasses import dataclass
import cv2
import numpy as np
import rasterio
from affine import Affine
from geofusion.geometry.coordinates import world_to_pixel


@dataclass(frozen=True)
class MapROI:
    """输入 ROI 图像、像素中心仿射和粒子 ID，输出可追踪的地图区域。"""
    roi_id: str
    image: np.ndarray
    affine: Affine
    crs: str
    particle_ids: np.ndarray


class ROIManager:
    """输入 GeoTIFF，输出基于完整仿射变换的预测区域。"""
    def __init__(self,path):
        """输入地图路径，读取前三个 RGB 波段并保留 CRS、仿射。"""
        with rasterio.open(path) as ds:
            if ds.crs is None or not ds.crs.is_projected or ds.count<3:
                raise ValueError('Expected georeferenced projected RGB map')
            self.image = ds.read([1,2,3]).transpose(1,2,0)
            self.affine,self.crs = ds.transform,str(ds.crs)

    def crop(self,center_xy,size=768,out_size=768,roi_id='predicted',particle_ids=None):
        """输入因果预测中心、原图边长和输出边长，输出可逆 ROI；禁止越界中心。"""
        uv = world_to_pixel(center_xy,self.affine)
        h,w = self.image.shape[:2]
        if not (0<=uv[0]<w and 0<=uv[1]<h) or size>min(h,w):
            raise ValueError('Predicted ROI outside georeferenced map')
        x = int(np.clip(np.floor(uv[0]-size/2),0,w-size))
        y = int(np.clip(np.floor(uv[1]-size/2),0,h-size))
        image = cv2.resize(self.image[y:y+size,x:x+size],(out_size,out_size))
        affine = self.affine*Affine.translation(x,y)*Affine.scale(size/out_size)
        return MapROI(roi_id,image,affine,self.crs,np.asarray([] if particle_ids is None else particle_ids,dtype=int))

    def from_particles(self,particles,weights,max_rois=1,size=768,out_size=768):
        """输入 N×3 粒子和权重，输出少量分离候选及所属粒子索引；无 GT。"""
        if max_rois<1:
            raise ValueError('max_rois must be positive')
        xy = particles[:,:2]
        centers = [(xy*weights[:,None]).sum(0)]
        separation = size*min(abs(self.affine.a),abs(self.affine.e))*.35
        for idx in np.argsort(weights)[::-1]:
            if len(centers)>=max_rois:
                break
            if min(np.linalg.norm(xy[idx]-c) for c in centers)>separation:
                centers.append(xy[idx].copy())
        distances = np.stack([np.linalg.norm(xy-c,axis=1) for c in centers],1)
        groups = np.argmin(distances,1)
        return [self.crop(c,size,out_size,f'predicted_{j}',np.flatnonzero(groups==j)) for j,c in enumerate(centers)]
