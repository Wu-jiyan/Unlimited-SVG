[English](DEPLOYMENT.md) | 简体中文

# Unlimited-SVG 本地部署说明 (RTX 4090 / Windows)

## 项目本体
- **baidu/Unlimited-SVG**(百度官方,MIT):基于 DeepSeek-OCR 的多模态模型,
  **照片/任意图片 → 结构化可编辑 SVG**。DeepEncoder 把 2048×2048 图压成 1024 个视觉
  token,MoE 解码每 token 仅激活 ~0.5B 参数,长 SVG(>10k token)也能实时生成。
- 本目录 = 官方仓库克隆 + 本地权重 + 项目级 Python 运行时,全部自包含。

## 目录结构
```
E:\Unlimited-SVG\
├─ infer_hf.py                     # 官方推理脚本(已本地化改造)
├─ infer_vllm.py                   # 官方 vLLM 脚本(Linux only,Windows 不可用)
├─ models\Unlimited-SVG\           # HF 权重全套(bf16, 6.36GB, 16 文件)
├─ runtime\Python312\              # 项目级 Python 3.12.10(不进 PATH,不动 conda)
├─ runtime\wheels\                 # torch 2.6.0+cu124 / torchvision 0.21.0+cu124
├─ test_image.png                  # 内置测试图
├─ svg-cli.bat                      # 一键转绘:把图片拖到这个 bat 上
└─ docs\DEPLOYMENT_zh.md            # 本文件
```

## 可视化工作台(推荐入口)
双击 **`workbench.bat`** → 自动起后端(端口 8765)并打开浏览器 **http://127.0.0.1:8765**
- Naive UI(Vue3)面板,全程可视:**上传 → 预处理 → 视觉编码 → SVG 解码 → 后处理** 步骤条
- 实时:token 数 / 30k 预算进度条、瞬时+平均解码速度(tok/s)、各阶段耗时、显存/GPU 占用
- 流式输出日志、`</svg>` 闭合检测、path/text 元素计数、结果预览 + 下载、**取消按钮**
- 架构:`server.py`(Python 标准库 HTTP + SSE 推流,零第三方依赖)+ `ui/`(Vue3 源码,
  pnpm 构建,dist 已内置);SSE 快照含 CountStreamer 逐 token 计数(注入官方 generate)
- 后端首次转换时才加载模型(约 17s),之后常驻;前端 `ui/src` 可改,`pnpm exec vite build` 重建

## 使用(转绘)
- **图形界面**:把任意图片(png/jpg/webp...)拖到 `svg-cli.bat` 上
- **命令行**:`runtime\Python312\python.exe infer_hf.py <图片路径>`
- 输出:`<图片名>_unlimitedsvg.svg` 保存在图片同目录(`.txt` 为原始输出,失败时排查用)
- **实测(4090,2026-12-01)**:工作台常驻后约 **12~14s/张**(解码 10.8s @ **~123 tok/s**);
  冷启动首张 +17s 模型加载;2048×2048 全局推理,bf16,输出为分组结构化 SVG(文字带 data-ocr 可编辑)
- 验证样例:test_image.png → test_image_unlimitedsvg.svg

## 提速说明(2026-12-02 实测调优,最终态 ~530 tok/s)
- **关键修复 1:模型一直以 FP32 运行!** 官方权重无 format 元数据 → state_dict 直载路径参数按
  默认 dtype(float32)创建,bf16 权重被上转。已改为 meta 设备 + bf16 加载(显存 12.4→6.2GB)
- **关键修复 2:语言模型实为标准 LlamaAttention**(use_mla=false,config 里 qk 维度是 0 但被
  Llama 模板的默认值取代)→ 注入 mha_sdpa(LlamaSdpaAttention)融合注意力
- **Triton 底层重建(自研核,参考 vLLM 思路)**:triton-windows 3.2.0 + 手写融合核
  (fast_kernels.py / engine_kernels.py):
  - flash-decoding 分块注意力(只读已填充 KV;注意力 1/√d 缩放缺失的坑已修)
  - 融合路由(fp32 GEMV+softmax+迭代 greedy top-6,单核)
  - 融合 MoE 三核(gate+up+silu+mul / down / 加权和,共享专家并入网格)
  - 融合 RMSNorm、融合 RoPE、加法+RMSNorm 融合;QKV 权重预拼接单 GEMV
- **CUDA Graph 引擎**(server.py 的 GraphEngine):argmax/EOS 检测/位置推进全部并入图;
  解码循环零分配(预分配环形缓冲);同步降至 ~3 次/张;**每 job 重捕获**(视觉塔的 GB 级
  分配会挤走旧图池物理页,复用旧图会逐 job 缺页恶化)
- **关键修复 3: 8192 注意力覆盖墙** — flash-decoding 分片的启动网格是 `(10, 32)` 而
  S 参数已改为 64, 导致 KV 槽 8192..16383 从未被读取: 长生成在 ~7800 token 处崩成黑条/垃圾。
  网格修正为 `(10, 64)`, 16384 槽全覆盖, 与 torch 参考在 pos=7800/9000/12000 对拍误差 ~6e-5
- **关键修复 4: KV 直存 bf16** — 去掉 fp8 时代残留的按头缩放+±448 截断, 消除不必要的数值失真
- **三种模式**: `whole`(引擎, 440-490 tok/s, 自动检测退化并切官方兜底) / `tiles`(2×2 分片合成,
  细节最细) / `official`(官方原生数值, ~5.5 分钟/张, 质量基准); 全身立绘经自动兜底可完整产出
- **实测:547-549 tok/s 稳定(自动 boost 频率比手动锁频更快更优),解码 0.70s,整张转换
  ~1.5-1.6s**(fp32 eager 原始 12-14s → **提速 ~8 倍**);闲置 9.7W/P8(勿锁 GPU 频率,
  -lgc 会让速度反降且闲置白耗电)
- 模型真实规模修正:checkpoint 6363MB ≈ **3.2B 参数全量 bf16 常驻 6.4GB**(非 1.55B);
  视觉塔(SAM+CLIP+投影)本就是 bf16。常驻 14.4GB 构成:模型 6.4 + 专家 fp8 副本 0.22 +
  bf16 专家原权 0.44(预填充每 job 必需)+ KV fp8 0.25 + QKV 拼接 0.12 + 图池/引擎 ~1 +
  CUDA 上下文 ~0.7 + 桌面其他 ~4.8
- 显存治理:expandable_segments(段可收缩)、预填充瞬态提前 del、失败时 empty_cache(否则
  进程握着 20GB 不放)、gpu_poll 3s 间隔
- **fp8 最终结论(2026-12-02,torch 2.8 + triton 3.4 复测)**:tl.dot fp8 全套(KV fp8 +
  专家权重 fp8 + M=16 padding MMA)实现并验证——数值正确(合法 SVG,384 token,与 bf16 同
  分布)、显存更省(13.3GB)、**但速度与 bf16 持平(516-524)**。结论:每步字节已从 1.86GB
  砍到 1.19GB 而耗时不变,**瓶颈已越过带宽墙,转移到 ~148 个图节点的调度开销**——字节类
  优化(fp8/int8)在此架构下已无收益。800+ 需要 megakernel 级熔合(C++/CUDA 手写,把
  148 核熔成 ~40)或 Linux + vLLM
- 栈已升级:torch 2.6→2.8.0+cu126、triton-windows 3.2→3.4.0、torchvision 0.23(旧轮子
  存档于 runtime/wheels 与 wheels2 可回滚)
- 调优历程:146(sdpa+图)→ 470(融合核+零分配循环)→ 529(图内 argmax/EOS+注意力分块
  加细+节距 128)→ 修复"逐 job 恶化"(实为 decode_t0 跨 job 残留的测量假象 + 图池换页)
- 长度上限:prompt + 生成 ≤ 8192 token;需更长改 server.py 的 MAX_LEN
- **显存治理**:视觉激活瞬态自动释放(瞬态→缓存池→empty_cache 归还);预填充 KV/logits 提前
  del;**PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True** 让分配器段可收缩——实测常驻
  19.2→13.1GB,整张转换 4.3s→1.54s(分配器 malloc/free 干扰消除)
- vLLM/llama.cpp 不可直接用:vLLM 无本模型多模态注册且 Windows 原生不支持;llama.cpp 卡在
  2 个共享专家(qwen2moe 仅支持 1)与 SAM 视觉塔无 mtmd 实现
- 注:不同注意力实现(eager/sdpa/图)间 bf16 贪心路径有轻微数值分歧,输出均为合法 SVG

## 温度建议(来自官方 README)
- 默认贪婪解码(do_sample=False),CAD/图表/需要精确一致的场景直接用
- 自然照片类场景建议温度 0.5~0.8 避免重复线条(改 infer_hf.py 里 generate 的 kwargs)

## 环境说明(为什么不用 conda)
本机 conda 4.9.2(2020)解压不了新版 .conda(zstd)格式的 python 包(3.11/3.12 全部
报 corrupted),且升级 base conda 风险大,故改用 python.org 官方 3.12.10 安装器静默装进
`runtime\Python312`(项目内自包含,零 PATH/conda 污染)。
依赖严格按官方 pin:torch==2.6.0+cu124, transformers==4.46.3, tokenizers==0.20.3,
safetensors==0.8.0, pillow==13.0.0, einops==0.8.2, addict==2.4.0, easydict==1.14,
accelerate==1.16.0, requests==2.34.2, huggingface_hub==0.36.0

## 与 agent/harness 集成
无特殊集成需求:CLI 即接口,任何 agent 都可直接调用
`runtime\Python312\python.exe infer_hf.py <图>` 并读取输出 SVG 文本。

## 下载路线
模型与轮子走 hf-mirror.com / download.pytorch.org,经 Rayburst aria2 RPC(29100)多连接下载;
python 安装器走 huaweicloud 镜像。

## 已排除的路线
- vLLM 0.33 官方服务:Linux-only,Windows 原生不可用
- conda 建新环境:老 conda 无法解压新版包(见上)
