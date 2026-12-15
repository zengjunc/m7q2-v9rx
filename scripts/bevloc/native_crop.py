"""输入官方地图像素坐标，复现OpenCV warpAffine的定点采样，仅计算最终裁图区域。"""
import cv2
import numpy as np


def native_chip(image, center_x, center_y, yaw, crop_size, mode='3DoF_Multi'):
    """输入BGR整图、中心、弧度朝向和官方裁图大小，输出与整图warp再切片相同的局部图像。"""
    half = np.asarray(crop_size)//2
    cx, cy = float(np.asarray(center_x).item()), float(np.asarray(center_y).item())
    if not np.isfinite(cx) or not np.isfinite(cy):
        return None
    if mode == 'map':
        yaw = 0.
    x1, x2 = int(np.round(cx-half[0])), int(np.round(cx+half[0]))
    low_y, high_y = (-2*half[1], 0) if mode == '3DoF_Single' else (-half[1], half[1])
    y1, y2 = int(np.round(cy+low_y)), int(np.round(cy+high_y))
    matrix = cv2.getRotationMatrix2D((cx, cy), float(yaw)*180/np.pi, 1.)
    if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
        # 保留原NumPy切片的边界行为，不悄悄补齐或丢弃地图越界样本。
        return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]))[y1:y2, x1:x2]
    inverse = cv2.invertAffineTransform(matrix)
    xs = np.arange(x1, x2)
    ys = np.arange(y1, y2)
    # OpenCV affine内核以10位定点积累坐标，再按5位插值表量化；使用全图x/y以保留其舍入顺序。
    adelta = np.rint(inverse[0, 0]*xs*1024).astype(np.int64)
    bdelta = np.rint(inverse[1, 0]*xs*1024).astype(np.int64)
    xbase = np.rint((inverse[0, 1]*ys+inverse[0, 2])*1024).astype(np.int64)+16
    ybase = np.rint((inverse[1, 1]*ys+inverse[1, 2])*1024).astype(np.int64)+16
    xx = (xbase[:, None]+adelta[None, :]) >> 5
    yy = (ybase[:, None]+bdelta[None, :]) >> 5
    grid = np.stack([xx >> 5, yy >> 5], axis=-1)
    grid = np.clip(grid, -32768, 32767).astype(np.int16)
    fraction = (((yy & 31) << 5)+(xx & 31)).astype(np.uint16)
    return cv2.remap(image, grid, fraction, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
