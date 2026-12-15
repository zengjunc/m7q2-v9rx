# Python环境与验证边界

统一候选使用项目内新建的venv，复用原BEVLoc基础环境的只读site-packages，在自己的site-packages放置本地已有的einops；原环境不变。完整conda复制因大库离线复制耗时中断，其未完成副本和记录保留在本机工作目录。这个venv依赖原BEVLoc基础环境，不是可直接搬到其他机器的自包含环境。

兼容目标为 Python 3.12、PyTorch 2.14.0、torchvision 0.29.0、NumPy 1.26.4、Transformers 4.38.2、GTSAM 4.2.1、GDAL 3.13.3、Triton 3.8.0、einops 0.8.2。原BF环境的Transformers是5.17.0；因此统一环境需要实际模型验证，不能只比较pip列表。发布入口根据sys.base_prefix设置地理库路径，不要求复制原作者的绝对路径。

以 `reproduction/local_validation.json` 为当前实际验收记录。环境身份、参考依赖和本机离线克隆说明随验证生成。`requirements/bev-patch-bf.freeze.txt` 和 `bevloc.freeze.txt` 保留原环境快照，仅用于追溯。统一候选的 `unified.freeze.txt` 也不是跨CUDA、驱动或操作系统的二进制可移植保证。

新机器参考安装顺序（本次未联网从零重装，不能当作已验证的一键安装）：

```bash
conda create -n geofusion-reference python=3.12 gdal=3.13.3 -c conda-forge
conda activate geofusion-reference
python -m pip install -r requirements/unified.freeze.txt
python -m pip install --no-deps --no-build-isolation -e .
```

系统GDAL与Python GDAL绑定、PyTorch的CUDA发行版、GTSAM的Python ABI都须匹配。GDAL不可只靠pip覆盖系统动态库。若统一环境出现实测差异，保留差异证据，不放宽阈值或改测试场景来声明与旧环境一致。

严格评测由入口调用 `scripts/deterministic_runtime.py`：固定随机种子、关闭TF32，启用严格确定性算法。发布验证中的同环境重复一致只覆盖记录的场景、帧数及硬件；不能延伸为22条或任意硬件的证明。

原始bag提取、FoundationStereo离线深度生成有独立依赖和GPU成本，不属于已验证的统一定位环境，也不计入BF推理加速比。处理后输入已就绪时不必重跑这些步骤。
