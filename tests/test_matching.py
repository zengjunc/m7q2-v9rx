"""官方概率矩阵对应提取的掩码、互为最近邻和复现测试。"""
import unittest
import torch
from geofusion.models.matching import select_correspondences


class MatchingSelectionTests(unittest.TestCase):
    """输入已知概率矩阵，验证两种提取方法均不采样无效深度。"""
    def test_mutual_and_dustbin(self):
        """输入歧义/无效匹配，输出唯一互配且高于dustbin的点。"""
        p=torch.tensor([[.9,.7,.0],[.1,.8,.0],[.0,.1,.0]])
        logits=torch.tensor([[5.,2.,-float('inf')],[1.,4.,-float('inf')],[0.,1.,-float('inf')]])
        si,gi,w=select_correspondences(p,logits,torch.tensor([True,True,False]),mode='mutual',dustbin_score=torch.tensor(3.))
        self.assertEqual(si.tolist(),[0,1]);self.assertEqual(gi.tolist(),[0,1]);torch.testing.assert_close(w,torch.tensor([.9,.8]))
        si,gi,_=select_correspondences(p,logits,torch.tensor([True,True,False]),mode='mutual',dustbin_score=torch.tensor(6.))
        self.assertEqual(len(si),0)

    def test_probabilistic_reproducible_and_empty(self):
        """输入同种子概率与全无效mask，验证确定性以及无伪匹配。"""
        p=torch.tensor([[.3,.2],[.4,.1]])
        a=select_correspondences(p,p,torch.tensor([True,False]),max_matches=2,seed=42)
        b=select_correspondences(p,p,torch.tensor([True,False]),max_matches=2,seed=42)
        for x,y in zip(a,b):torch.testing.assert_close(x,y)
        self.assertEqual(a[1].tolist(),[0,0])
        empty=select_correspondences(p,p,torch.zeros(2,dtype=torch.bool))
        self.assertEqual(len(empty[0]),0)


if __name__=='__main__':unittest.main()
