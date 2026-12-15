"""稳定排序后的FP32分组归约，无原子浮点累加；原几何、深度点和加权公式均保留。"""
import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _segment_sum(Values,Order,Offsets,Keys,Output,C:tl.constexpr,BLOCK:tl.constexpr,CHANNELS:tl.constexpr):
    """输入排序索引、段边界和FP32特征，每段/通道块独占输出位置，按固定树和块序累加。"""
    segment=tl.program_id(0)
    cols=tl.program_id(1)*CHANNELS+tl.arange(0,CHANNELS)
    lo=tl.load(Offsets+segment)
    hi=tl.load(Offsets+segment+1)
    key=tl.load(Keys+segment)
    total=tl.full((CHANNELS,),0,tl.float32)
    for start in range(lo,hi,BLOCK):
        rows=start+tl.arange(0,BLOCK)
        index=tl.load(Order+rows,rows<hi,other=0)
        value=tl.load(Values+index[:,None]*C+cols[None,:],(rows[:,None]<hi)&(cols[None,:]<C),other=0)
        total=total+tl.sum(value,axis=0)
    tl.store(Output+key*C+cols,total,cols<C)


def segment_sum(values,order,offsets,keys,size):
    """输入连续FP32值和固定分组索引，返回指定行数的分组和；无数据的格子为零。"""
    if values.dtype!=torch.float32 or not values.is_cuda or not values.is_contiguous():raise ValueError('Contiguous CUDA FP32 values required')
    if values.requires_grad:raise ValueError('This inference-only kernel has no backward')
    channels=values.shape[1]
    output=torch.zeros((size,channels),device=values.device,dtype=torch.float32)
    if keys.numel():
        width=min(32,triton.next_power_of_2(channels))
        _segment_sum[(keys.numel(),triton.cdiv(channels,width))](values,order,offsets,keys,output,channels,128,width,num_warps=4,enable_fp_fusion=False)
    return output


class SegmentedMapper(nn.Module):
    """包裹原BEV映射器，仅替换两次scatter_add为稳定分组的固定顺序归约。"""
    def __init__(self,original):
        """输入冻结原映射器，共享权重与几何实现，避免重新初始化或改变参数。"""
        super().__init__();self.original=original

    def forward(self,x,depth,K,cam2enu,resolution):
        """输入与作者映射器相同，输出FP32加权BEV及原有有效格掩码；不屏蔽额外深度点。"""
        original=self.original
        C=x.shape[1];B,H,W=depth.shape;nx,ny=original.bev_shape
        valid,idx=original.compute_geometry(depth,K,cam2enu,resolution)
        x_up=F.interpolate(x,size=(H,W),mode='bilinear',align_corners=False)
        clean_depth=torch.nan_to_num(depth,nan=0.,posinf=100.,neginf=0.)
        norm_depth=(clean_depth.unsqueeze(1).clamp(0,100.)/100.).to(x.dtype)
        log_w=original.feat_attn(torch.cat([x_up,norm_depth],dim=1))/torch.exp(original.log_temp)
        valid_feat=x_up.permute(0,2,3,1).reshape(-1,C)[valid].float()
        valid_log_w=log_w.permute(0,2,3,1).reshape(-1,1)[valid].float()
        weights=torch.exp(valid_log_w-valid_log_w.max())
        order=torch.argsort(idx,stable=True)
        keys,counts=torch.unique_consecutive(idx[order],return_counts=True)
        offsets=torch.cat([counts.new_zeros(1),counts.cumsum(0)])
        weight_sum=segment_sum(weights,order,offsets,keys,B*nx*ny)
        weighted_feat=valid_feat*weights/weight_sum[idx].clamp_min(1e-4)
        bev=segment_sum(weighted_feat.contiguous(),order,offsets,keys,B*nx*ny)
        bev=bev.view(B,nx,ny,C).permute(0,3,1,2).to(x.dtype).flip(2,3).contiguous()
        mask=(weight_sum>1e-6).view(B,nx,ny,1).permute(0,3,1,2).to(x.dtype).flip(2,3).contiguous()
        return bev,mask


class SegmentedModel(nn.Module):
    """与原模型共享所有权重，按原顺序调用网络，仅使用新的BEV求和执行器。"""
    def __init__(self,model):
        """输入冻结eval模型，创建独立池化封装，不修改原模型对象。"""
        super().__init__()
        if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen eval model required')
        self.original=model;self.mapper=SegmentedMapper(model.bev_mapper)

    @torch.inference_mode()
    def forward(self,ground_image,ground_depth,aerial_image,info,pose_uvr,**kwargs):
        """接收当帧传感器及PF预测粒子，返回全部官方观测字段，保持每帧视觉更新。"""
        model=self.original
        gnd=model.gnd_upernet(model.gnd_backbone(ground_image))
        emb,mask=self.mapper(gnd,ground_depth,info['K'],info['cam2enu'],info['resolution'])
        bev=model.bev_encoder(emb)
        aer=model.aer_decoder(model.aer_backbone(aerial_image))
        patches=model.patch_sampler(aer,pose_uvr)
        score,uncertainty,distinct,feat,patch_feat,uncertainty_map=model.head(bev,patches,mask)
        return dict(score=score.detach(),uncertainty=uncertainty,distinct_logits=distinct,bev_feat=feat,bev_mask=mask,aer_patches_feat=patch_feat,aer_raw_feat=aer,uncertainty_map=uncertainty_map.detach())
