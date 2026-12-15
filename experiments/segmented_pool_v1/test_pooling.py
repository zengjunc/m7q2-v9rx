"""归约内核的边界、冲突和确定性测试；合成结果只验证实现，不作为定位性能。"""
import torch
from pooling import segment_sum


def main():
    """用包含大规模同格冲突和空格的输入，与CPU float64累加比较并检验重复一致。"""
    torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    for n,channels in [(0,1),(1,128),(2049,3),(131073,128)]:
        index=torch.zeros(n,dtype=torch.int64)
        if n>1:index[n//2:]=torch.arange(n-n//2)%97
        values=torch.randn(n,channels,dtype=torch.float32)
        expected=torch.zeros(100,channels,dtype=torch.float64)
        expected.index_add_(0,index,values.double())
        index=index.cuda();values=values.cuda();order=torch.argsort(index,stable=True)
        keys,counts=torch.unique_consecutive(index[order],return_counts=True)
        offsets=torch.cat([counts.new_zeros(1),counts.cumsum(0)])
        a=segment_sum(values,order,offsets,keys,100);b=segment_sum(values,order,offsets,keys,100)
        assert torch.equal(a,b)
        # 固定块FP32求和误差相对于高精度真值作绝对边界检查，覆盖严重相消和大量冲突。
        error=(a.cpu().double()-expected).abs().max().item()
        assert error<.002,(n,channels,error)
        print(n,channels,'repeat_exact',True,'max_abs_error_vs_fp64',error,flush=True)


if __name__=='__main__':main()
