"""训练期从位姿与深度构造多正样本对应监督；不得在在线推理调用。"""
import torch


def geometric_infonce(logits,ground_points,aerial_points,valid_ground,rotation,translation,radius_m):
    """输入 S×G 匹配logits、米制点、有效mask和训练标签变换，输出双向多正样本InfoNCE及监督统计。"""
    if logits.ndim!=2 or logits.shape!=(len(aerial_points),len(ground_points)):
        raise ValueError('Expected S x G logits and corresponding point sets')
    if radius_m<=0:raise ValueError('Positive radius must be positive')
    target=ground_points@rotation.T+translation.reshape(1,2)
    distances=torch.cdist(aerial_points,target)
    valid=valid_ground.bool()&torch.isfinite(target).all(-1)
    positives=(distances<=radius_m)&valid[None]
    columns=positives.any(0)
    rows=positives.any(1)
    if not columns.any() or not rows.any():
        return None
    # 分母也只允许有监督支持的地面点；排除图外/无效深度，避免人为假负样本。
    selected=logits[:,columns]
    positive_selected=positives[:,columns]
    numerator=selected.masked_fill(~positive_selected,float('-inf'))
    ground_loss=(torch.logsumexp(selected,dim=0)-torch.logsumexp(numerator,dim=0)).mean()
    satellite_loss=(torch.logsumexp(selected[rows],dim=1)-torch.logsumexp(numerator[rows],dim=1)).mean()
    return .5*(ground_loss+satellite_loss),{'supervised_ground_points':int(columns.sum()),'supervised_aerial_cells':int(rows.sum()),'positive_pairs':int(positive_selected.sum())}


def batched_geometric_infonce(logits,ground_points,aerial_points,valid_ground,rotation,translation,radius_m):
    """输入 B×S×G logits 与批次位姿/米制点，输出有效样本平均多正样本损失和支持mask；全无效时安全零梯度。"""
    if logits.ndim!=3 or ground_points.ndim!=3 or aerial_points.ndim!=3:
        raise ValueError('Expected batched logits and coordinates')
    target=ground_points@rotation.transpose(1,2)+translation[:,None,:]
    distances=torch.cdist(aerial_points,target)
    positive=(distances<=radius_m)&valid_ground[:,None,:].bool()
    columns=positive.any(1);rows=positive.any(2);supported=columns.any(1)&rows.any(1)
    # 使用有限极小值避免全mask行的 -inf - -inf 及NaN反向传播。
    floor=-10000.
    safe=torch.where(torch.isfinite(logits)&columns[:,None,:],logits.float(),floor)
    positive_logits=safe.masked_fill(~positive,floor)
    g=(torch.logsumexp(safe,1)-torch.logsumexp(positive_logits,1))*columns
    s=(torch.logsumexp(safe,2)-torch.logsumexp(positive_logits,2))*rows
    each=.5*(g.sum(1)/columns.sum(1).clamp_min(1)+s.sum(1)/rows.sum(1).clamp_min(1))
    loss=(each*supported).sum()/supported.sum().clamp_min(1)
    return loss,each,supported
