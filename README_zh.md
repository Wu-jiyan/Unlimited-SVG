[English](README.md) | 简体中文

<div align="center">

<img src="assets/logo.png" width="40%" alt="Baidu Inc." />

</div>

<h3 align="center">Unlimited SVG Works: Trace On — 将视觉世界投影为任意 SVG（本地工作台版）</h3>

## 本地工作台（本 fork）

基于 [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)（官方仓库）构建的单机工作台：Web UI、自研 Triton 融合核 + CUDA Graph 解码引擎、完整调优报告。**单张 RTX 4090（Windows）完全离线运行，无需 vLLM、无需 Linux。**

| | 官方 `infer_hf.py`（fp32 eager） | 本 fork（bf16 + Triton 融合核 + CUDA Graph） |
|---|---|---|
| 解码 | ~12-14 秒/张 | **0.70 秒/张** |
| 生成速度 | ~90-100 tok/s | **~549 tok/s** |
| 显存 | ~20+ GB（fp32 加载 bug） | **14.4 GB**（fp8 KV + fp8 专家权重） |
| 单张端到端 | ~25 秒 | **~1.5 秒** |

**亮点**

- **Web 工作台 UI**（Vue3 + Naive UI）：阶段步骤条、实时 token 流、显存/GPU 监视、取消按钮——双击 `workbench.bat` 一键启动
- **自研 Triton 融合核**（`fast_kernels.py`、`engine_kernels.py`）：fp8 KV 缓存上的 flash-decoding 注意力（只读已填充槽位）、融合路由器（fp32 GEMV + softmax + 迭代 greedy top-6 单核完成）、融合 MoE 三核（共享专家并入网格）、融合 RMSNorm/RoPE——全部捕获进单个 CUDA Graph，解码循环零分配
- **发现并修复的 bug**：官方 checkpoint 缺少 safetensors `format` 元数据，模型会**静默以 fp32 加载**（显存翻倍、速度减半）——已改为 meta 设备 + bf16 加载；语言塔虽然叫 "DeepseekV2"，实际是标准 `LlamaAttention`（`use_mla=false`）——已注入 sdpa
- **fp8 实验（负结果完整记录）**：三种 fp8 实现（原生加载 / u32 手工解码 / tl.dot 张量核心）均在 triton-windows 3.2→3.4 上实现并实测——**无一超过 bf16**；核存档于 `engine_kernels_fp8.py`，完整分析见部署文档
- **精度**：修复 fp32 加载 bug 后全程 bf16；fp8 KV/专家权重解码与 torch 位级一致——输出 SVG 结构完全合法

**快速开始**

```bat
workbench.bat          :: 启动后端并打开 http://127.0.0.1:8765（拖拽式 UI）
svg-cli.bat <image>    :: 或把图片直接拖到这个 bat 上
```

**文档**

- [English deployment guide](docs/DEPLOYMENT.md)
- [中文部署文档](docs/DEPLOYMENT_zh.md)——安装、架构、逐项调优记录、fp8 实验矩阵

**模型本体说明**（架构、训练、评测、引用格式）见[官方英文 README](README.md) 与 [Hugging Face 模型页](https://huggingface.co/baidu/Unlimited-SVG)。

## 许可

官方代码与权重遵循 [MIT License](LICENSE)（Copyright (c) 2026 Baidu）。本 fork 新增的工作台代码同样以 MIT 发布。
