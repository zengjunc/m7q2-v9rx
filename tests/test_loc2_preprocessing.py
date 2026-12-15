"""验证官方 Loc² 输入约定与历史先导权重的兼容预处理。"""
import unittest
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from geofusion.models.loc2_adapter import prepare_loc2_image


class Loc2PreprocessingTests(unittest.TestCase):
    """输入合成RGB，验证官方ToTensor一致性及历史归一化不被隐式修改。"""
    def test_official_matches_resize_to_tensor(self):
        """输入随机RGB与新尺寸，输出应逐元素等于官方PIL Resize+ToTensor。"""
        image=np.random.default_rng(42).integers(0,256,size=(35,47,3),dtype=np.uint8)
        expected=transforms.Compose([transforms.Resize([28,42]),transforms.ToTensor()])(Image.fromarray(image))[None]
        actual=prepare_loc2_image(image,(28,42),'cpu','official_to_tensor')
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertGreaterEqual(float(actual.min()),0.)
        self.assertLessEqual(float(actual.max()),1.)

    def test_legacy_mode_is_preserved(self):
        """输入随机RGB，验证旧先导模型仍使用原OpenCV AREA与ImageNet归一化。"""
        image=np.random.default_rng(123).integers(0,256,size=(35,47,3),dtype=np.uint8)
        value=torch.tensor(cv2.resize(image,(42,28),interpolation=cv2.INTER_AREA),dtype=torch.float32).permute(2,0,1)/255
        expected=((value-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None])[None]
        actual=prepare_loc2_image(image,(28,42),'cpu','imagenet_legacy')
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        with self.assertRaises(ValueError):prepare_loc2_image(image,(28,42),'cpu','unknown')


if __name__=='__main__':unittest.main()
