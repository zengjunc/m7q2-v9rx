"""从官方dual-softmax矩阵提取可审计对应，不改变特征网络。"""
import torch


def select_correspondences(probabilities,raw_logits,valid_ground,max_matches=1024,mode='probabilistic',seed=42,dustbin_score=None):
    """输入 S×G 概率/logits与地面mask，输出卫星ID、地面ID及官方概率权重；支持原采样和互为最近邻。"""
    if probabilities.ndim!=2 or raw_logits.shape!=probabilities.shape:
        raise ValueError('Expected equal S x G score matrices')
    if valid_ground.shape!=(probabilities.shape[1],) or max_matches<1:
        raise ValueError('Invalid ground mask or match count')
    finite=torch.isfinite(probabilities)&(probabilities>0)&valid_ground[None]
    if mode=='probabilistic':
        flat=torch.where(finite,probabilities,0).flatten()
        count=min(max_matches,int(finite.sum()))
        if count==0:
            empty=torch.empty(0,dtype=torch.long,device=probabilities.device)
            return empty,empty,flat[:0]
        generator=torch.Generator(device=probabilities.device).manual_seed(seed)
        ids=torch.multinomial(flat,count,replacement=False,generator=generator)
        si,gi=ids//probabilities.shape[1],ids%probabilities.shape[1]
    elif mode=='mutual':
        masked=probabilities.masked_fill(~finite,-1.)
        best_sat=masked.argmax(0);best_ground=masked.argmax(1)
        ground=torch.arange(probabilities.shape[1],device=probabilities.device)
        keep=(best_ground[best_sat]==ground)&finite[best_sat,ground]
        if dustbin_score is not None:
            # dustbin属于官方学习参数；只有匹配logit高于它时保留。
            keep &= raw_logits[best_sat,ground]>dustbin_score
        gi=ground[keep];si=best_sat[keep]
        if len(gi)>max_matches:
            top=torch.topk(probabilities[si,gi],max_matches).indices;si,gi=si[top],gi[top]
    else:raise ValueError('Unknown correspondence selection mode')
    return si,gi,probabilities[si,gi]
