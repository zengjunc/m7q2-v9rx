"""BEVLoc固定尺寸地图采样和图像/ENU几何；不访问参考轨迹。"""
import cv2
import numpy as np


def fixed_crop(image, valid, center, yaw, size, pixel_scale=1.):
    """输入地图/掩码、中心、旋转、高宽及输出到源像素比例，返回定物理尺度图块与有效掩码。"""
    height,width = map(int,size)
    cx,cy = np.asarray(center,dtype=np.float64).reshape(2)
    if not np.isfinite([cx,cy,yaw]).all():
        raise ValueError('裁剪坐标或朝向非有限')
    yy,xx = np.indices((height,width),dtype=np.float32)
    dx,dy = (xx-width//2)*pixel_scale,(yy-height//2)*pixel_scale
    c,s = np.cos(yaw),np.sin(yaw)
    map_x = (cx+c*dx-s*dy).astype(np.float32)
    map_y = (cy+s*dx+c*dy).astype(np.float32)
    chip = cv2.remap(image,map_x,map_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    mask = cv2.remap(valid.astype(np.uint8),map_x,map_y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>0
    chip[~mask] = 0
    return chip,mask


def map_offset(best,shape,yaw,resolution):
    """输入旋转块中的xy匹配、块形状、旋转和带符号像素尺度，返回ENU米制偏移。"""
    c,s = np.cos(yaw),np.sin(yaw)
    rotation = np.array([[c,-s],[s,c]])
    transform = np.diag(resolution)@rotation
    delta = np.asarray(best)-np.array([shape[1]//2,shape[0]//2])
    return transform@delta,transform


def match_uncertainty(best,probability,yaw,resolution):
    """输入匹配点与归一化概率，返回米制二阶矩、标准差及原门控使用的legacy离散程度。"""
    probability = np.asarray(probability,dtype=np.float64)
    if not np.isfinite(probability).all() or probability.sum()<=0:
        raise ValueError('匹配概率无效')
    probability = probability/probability.sum()
    yy,xx = np.indices(probability.shape)
    delta = np.stack([xx-best[0],yy-best[1]],-1)
    covariance_pixel = np.einsum('hw,hwi,hwj->ij',probability,delta,delta)
    _,transform = map_offset(best,probability.shape,yaw,resolution)
    covariance = transform@covariance_pixel@transform.T
    sigma = np.sqrt(np.maximum(np.diag(covariance),.05**2))
    c,s = np.cos(yaw),np.sin(yaw)
    legacy = np.abs(np.array([[c,-s],[s,c]])@np.diag(covariance_pixel))*abs(resolution[0])
    return covariance,sigma,legacy


def position_in_chip(position,center,shape,yaw,resolution):
    """输入ENU位置及裁剪信息，返回对应旋转块内xy；用于独立几何检查或明确标注的参考门控。"""
    _,transform = map_offset([shape[1]//2,shape[0]//2],shape,yaw,resolution)
    return np.array([shape[1]//2,shape[0]//2])+np.linalg.solve(transform,np.asarray(position)-np.asarray(center))
