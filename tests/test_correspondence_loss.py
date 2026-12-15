"""训练对应损失的坐标、掩码与梯度验证，仅使用合成单元数据。"""
import unittest
import torch
from geofusion.training.correspondence_loss import geometric_infonce,batched_geometric_infonce


class CorrespondenceLossTests(unittest.TestCase):
    """输入已知米制对应，确认正确标签更低损失且能反向传播。"""
    def test_correct_matches_and_finite_gradients(self):
        """输入旋转和平移后的对应及可训练logits，验证损失排序和有限梯度。"""
        p=torch.tensor([[0.,0.],[2.,0.],[0.,2.],[2.,2.]])
        r=torch.tensor([[0.,-1.],[1.,0.]])
        t=torch.tensor([4.,7.]);q=p@r.T+t
        correct=(torch.eye(4)*8).requires_grad_()
        loss,statistics=geometric_infonce(correct,p,q,torch.ones(4,dtype=torch.bool),r,t,.2)
        incorrect=torch.roll(correct.detach(),1,0)
        bad,_=geometric_infonce(incorrect,p,q,torch.ones(4,dtype=torch.bool),r,t,.2)
        self.assertLess(float(loss.detach()),float(bad));self.assertEqual(statistics['positive_pairs'],4)
        loss.backward();self.assertTrue(torch.isfinite(correct.grad).all())

    def test_invalid_and_outside_points(self):
        """输入无效深度/图外点，验证不构造假正样本且有效子集仍有限。"""
        p=torch.tensor([[0.,0.],[3.,0.],[99.,99.]])
        q=torch.tensor([[0.,0.],[3.,0.]])
        logits=torch.tensor([[3.,-2.,float('-inf')],[-2.,3.,float('-inf')]],requires_grad=True)
        output=geometric_infonce(logits,p,q,torch.tensor([True,True,False]),torch.eye(2),torch.zeros(2),.2)
        self.assertEqual(output[1]['supervised_ground_points'],2);output[0].backward();self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertIsNone(geometric_infonce(logits,p,q,torch.zeros(3,dtype=torch.bool),torch.eye(2),torch.zeros(2),.2))


    def test_batched_matches_single_and_empty_batch(self):
        """输入有支持和全无效样本组成的批次，验证与单样本损失一致且梯度有限。"""
        p=torch.tensor([[0.,0.],[2.,0.],[0.,2.]])
        logits=torch.eye(3,requires_grad=True)*4
        single,_=geometric_infonce(logits,p,p,torch.ones(3,dtype=torch.bool),torch.eye(2),torch.zeros(2),.2)
        stacked=torch.stack([logits,logits]).detach().requires_grad_()
        loss,each,supported=batched_geometric_infonce(stacked,p.repeat(2,1,1),p.repeat(2,1,1),torch.tensor([[True]*3,[False]*3]),torch.eye(2).repeat(2,1,1),torch.zeros(2,2),.2)
        torch.testing.assert_close(loss,single);self.assertEqual(supported.tolist(),[True,False]);self.assertEqual(float(each[1]),0.)
        loss.backward();self.assertTrue(torch.isfinite(stacked.grad).all())


if __name__=='__main__':unittest.main()
