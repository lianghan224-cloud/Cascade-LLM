# A6：量化 Linear 验收（不授予模型资格）

首发是单卡 BF16 Dense。W8A16 是显式研究选项，不因构建、CPU 参考或通过单算子而写入 production。W4 和未实现的量化布局不借用 W8 证据。

每个压测环境用匹配 Torch 的 CUDA 工具链。每个目标只构建一个包含对应 SASS 的动态库，不使用 PTX 向上推定兼容：

```bash
export PATH="$CUDA_HOME/bin:$PATH"
python -m layer_streaming.providers.cutlass.build --sm 86 --cutlass-root "$CUTLASS_ROOT" \
  --cuda-runtime-root "$CUDA_HOME" --output "$OUT/libcascade_sm86.so"
python tools/accept_cutlass_linear.py --library "$OUT/libcascade_sm86.so" --out "$OUT/static.json"
# 仅授权上卡时执行下一条。按目标设备分别归档，不合并 SM 分组。
python tools/accept_cutlass_linear.py --library "$OUT/libcascade_sm86.so" --cuda-device 0 --out "$OUT/live.json"
```

库字节、旁车记录、实际 cuobjdump SASS、readelf NEEDED 的 cudart 主版本、加载对象导出的 ABI 和目标 SM 必须一致；独立保留构建命令/源码/编译器信息。只支持 Linux，验证需要 cuobjdump 和 readelf。裸旧库无 SHA/target 导出时请重建，不回退。SM80/86/89/90 是可请求编译的研究目标，不是已验架构。非 SM86 没有新增公共服务资格。

实验记录夹紧真实 M∈{1,2,7,16}、N=24、K=128、BF16/FP16 输入及尺度、group 32/64/128 与 per-channel；宿主 FP64 仅用同一组整数权重与尺度还原参考。group 路径仅 M=1，其他 M 必须明确拒绝；不会改用另一个算子。每行保存旧有 .08/.04 算子门限的错误数和最大绝对误差。另行对比量化整模型与原 BF16 模型的 D2 强制轨迹/自由生成。单算子成功不回答量化后模型质量、端到端服务或性能，完整证据缺一项即标 NOT_RUN/未完成。

静态案例：CUTLASS 3.4.1、nvcc 11.6 从同一源码产生 SM80 和 SM86 两份 SASS；Torch 2.4.1+cu121 上必须以 cudart 主版本不匹配拒绝，不得运行。此案例不意味着两张卡上数值相符。生产编译应冻结 CUTLASS 版本、源码树、权重/scale 文件和设备规格，复跑独立对照。

部署说明：仓库 Dockerfile 的 devel 阶段有 CUDA 工具和 binutils，最后的 CUDA runtime 阶段不承诺包含 cuobjdump/readelf。本项不是默认 BF16 部署所需。显式运行 W8A16 前在目标镜像核对两种可执行程序；缺少时拒绝加载，使用带对应 toolkit 和 binutils 的诊断环境。未修改或发布 Docker 镜像。
