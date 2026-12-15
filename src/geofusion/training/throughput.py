"""只改变数据与冻结特征的执行方式，不改变 Loc² 逐帧匹配损失和梯度累计。"""
import random
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset,default_collate
from geofusion.models.loc2_adapter import prepare_loc2_geometry,prepare_loc2_image
from geofusion.filtering.roi_manager import ROIManager


def initialize_worker(worker_id):
    """输入工作进程编号，限制CPU线程并按DataLoader给定种子初始化增强随机源。"""
    torch.set_num_threads(1);cv2.setNumThreads(1)
    seed=torch.initial_seed()%2**32
    random.seed(seed);np.random.seed(seed)


def compact_bev_collate(samples):
    """输入官方BEV样本，输出模型所需张量；不通过进程队列重复传输完整地图对象。"""
    keys=('ground_image','ground_depth','aerial_image','pose_uvr','info')
    return default_collate([{key:sample[key] for key in keys} for sample in samples])


def parallel_loader(dataset,batch_size,workers,seed,collate_fn,shuffle=False):
    """输入数据集、批次及CPU进程数，输出使用独立随机生成器和spawn的预取加载器。"""
    options=dict(batch_size=batch_size,shuffle=shuffle,num_workers=workers,pin_memory=True,collate_fn=collate_fn,generator=torch.Generator().manual_seed(seed))
    if workers:options.update(multiprocessing_context='spawn',prefetch_factor=2,worker_init_fn=initialize_worker)
    return DataLoader(dataset,**options)


class PreparedLoc2Dataset(Dataset):
    """输入固定帧序列与已生成ROI扰动，输出CPU预处理结果；每个进程独立读取地图。"""
    def __init__(self,datasets,labels,examples,order,offsets,map_path,roi_size,ground_hw,aerial_hw,sat_bev_res,normalization,max_depth_m=65.5):
        """输入监督索引及适配器几何配置，保存只读数据引用，不初始化CUDA。"""
        self.datasets,self.labels,self.examples=datasets,labels,examples
        self.order,self.offsets=order,offsets
        self.map_path,self.roi_size=map_path,roi_size
        self.ground_hw,self.aerial_hw=ground_hw,aerial_hw
        self.sat_bev_res,self.normalization=sat_bev_res,normalization
        self.max_depth_m=max_depth_m
        self.manager=None

    def __len__(self):
        """无输入，输出本轮需要访问的帧数，含之后可能被几何检查拒绝的帧。"""
        return len(self.order)

    def __getitem__(self,position):
        """输入本轮位置，输出裁剪、标准预处理和几何；越界ROI显式返回跳过记录。"""
        item=int(self.order[position]);seq,index=self.examples[item]
        frame=self.datasets[seq][index];truth=self.labels[seq][index]
        if self.manager is None:self.manager=ROIManager(self.map_path)
        try:roi=self.manager.crop(truth[:2]+self.offsets[position],size=self.roi_size,out_size=self.aerial_hw[0],roi_id='training_supervised')
        except ValueError:return dict(position=position+1,skip=True)
        mask,p,q,_,_=prepare_loc2_geometry(frame,roi,self.ground_hw,self.sat_bev_res,self.max_depth_m)
        return dict(position=position+1,item=item,seq=seq,index=index,truth=truth,skip=False,
                    ground=prepare_loc2_image(frame.rgb,self.ground_hw,'cpu',self.normalization),
                    aerial=prepare_loc2_image(roi.image,self.aerial_hw,'cpu',self.normalization),
                    mask=mask,p=p,q=q,width_m=roi.image.shape[0]*abs(roi.affine.a))


def collate_loc2(samples):
    """输入CPU预处理记录，输出连续图像批次和不含大图像的逐帧几何，保留实际访问计数。"""
    records=[sample for sample in samples if not sample['skip']]
    result=dict(records=records,attempted=len(samples),last_position=samples[-1]['position'])
    if records:
        result['ground']=torch.cat([record.pop('ground') for record in records])
        result['aerial']=torch.cat([record.pop('aerial') for record in records])
    return result


def feature_samples(adapter,loader):
    """输入CPU预取器和冻结DINO，输出批量提取、逐帧消费的特征；匹配头仍逐帧训练。"""
    for batch in loader:
        if not batch['records']:continue
        with torch.no_grad():
            ground=batch['ground'].to(adapter.device,non_blocking=True)
            aerial=batch['aerial'].to(adapter.device,non_blocking=True)
            gf=adapter.extractor(ground);sf=adapter.extractor(aerial)
        for i,record in enumerate(batch['records']):
            prepared=(gf[i:i+1],sf[i:i+1],torch.as_tensor(record['mask'],device=adapter.device)[None],record['p'],record['q'],record['width_m'])
            yield record,prepared
        del ground,aerial,gf,sf,batch
