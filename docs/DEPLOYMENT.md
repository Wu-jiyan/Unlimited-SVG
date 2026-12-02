[English](DEPLOYMENT.md) | [简体中文](DEPLOYMENT_zh.md)

# Unlimited-SVG Local Deployment Guide (RTX 4090 / Windows)

## What this is
- **baidu/Unlimited-SVG** (Baidu, MIT): a multimodal model built on DeepSeek-OCR that turns a photo or any image into a **structured, editable SVG**. DeepEncoder compresses a 2048×2048 image into 1024 vision tokens; the MoE decoder activates only ~0.5B parameters per token, so long SVGs (10k+ tokens) generate in real time.
- This checkout = the official repository clone + local weights + a project-local Python runtime, fully self-contained.

## Directory layout
```
Unlimited-SVG\
├─ infer_hf.py                      # official inference script (patched, see below)
├─ infer_vllm.py                    # official vLLM client (Linux vLLM only, not usable on Windows)
├─ models\Unlimited-SVG\            # full HF weights (bf16, 6.36 GB, 16 files) - not committed
├─ runtime\Python312\               # project-local Python 3.12.10 (no PATH pollution, no conda) - not committed
├─ test_image.png                   # bundled test image
├─ svg-cli.bat                      # one-shot CLI: drag an image onto this bat
└─ docs\DEPLOYMENT_zh.md            # this file (Chinese version)
```

## Web workbench (recommended entry)
Double-click **`workbench.bat`** → starts the backend (port 8765) and opens **http://127.0.0.1:8765** in your browser.
- Naive UI (Vue3) panel with full pipeline visibility: **Upload → Preprocess → Vision encode → SVG decode → Post-process** stepper
- Live: token count / 30k budget bar, instantaneous + average decode speed (tok/s), per-stage timings, VRAM / GPU usage
- Streaming log, `</svg>` close detection, path/text element counts, result preview + download, **cancel button**
- Architecture: `server.py` (Python stdlib HTTP + SSE streaming, zero third-party dependencies) + `ui/` (Vue3 sources, pnpm build; `pnpm exec vite build` to rebuild after editing `ui/src`)
- The model loads on the first conversion (~17 s), then stays resident.

## Usage (conversion)
- **GUI**: drag any image (png/jpg/webp…) onto `svg-cli.bat`
- **CLI**: `runtime\Python312\python.exe infer_hf.py <image>`
- Output: `<image>_unlimitedsvg.svg` next to the source file (`.txt` keeps the raw output for debugging)
- Verified sample: test_image.png → test_image_unlimitedsvg.svg

## Speed-up report (final state: ~549 tok/s, measured 2026-12-02)
- **Fix 1 — the model was silently running in FP32!** The checkpoint has no safetensors `format` metadata, so the state_dict load path creates parameters with the default dtype (float32) and upcasts the bf16 weights. Fixed with a meta-device + bf16 load (VRAM 12.4 → 6.2 GB).
- **Fix 2 — the language tower is stock LlamaAttention** (`use_mla=false`; the config's qk dims are 0 but got replaced by the Llama template defaults) → inject `mha_sdpa` (LlamaSdpaAttention) fused attention.
- **Custom Triton kernels** (`fast_kernels.py` / `engine_kernels.py`), following vLLM-style fusion:
  - flash-decoding chunked attention (reads only filled KV slots; the missing 1/√d scale bug fixed)
  - fused router (fp32 GEMV + softmax + iterative greedy top-6 in one kernel)
  - fused MoE trio (gate+up+silu+mul / down / weighted sum, shared experts folded into the grid)
  - fused RMSNorm, fused RoPE, add+RMSNorm fusion; pre-concatenated QKV weights (single GEMV)
- **CUDA Graph engine** (`GraphEngine` in server.py): argmax / EOS detection / position bump all inside the graph; the decode loop is zero-allocation (preallocated ring buffer); ~3 syncs per image; **per-job recapture** (the vision tower's GB-scale allocations evict the old graph pool's pages — reusing the old graph degrades job by job through page faults)
- **Measured: 547-549 tok/s stable** (auto-boosted clocks beat a manual clock lock), decode 0.70 s, ~1.5-1.6 s end-to-end per image — **~8× faster** than the fp32 eager baseline (12-14 s). Idle 9.7 W / P8 (do not lock GPU clocks: `-lgc` makes it slower *and* wastes idle power).
- True model size: the checkpoint is 6363 MB ≈ **3.2 B parameters, all bf16, 6.4 GB resident** (not 1.55 B); the vision tower (SAM+CLIP+projector) is already bf16. Resident 14.4 GB breakdown: model 6.4 + fp8 expert copies 0.22 + bf16 expert originals 0.44 (required by every job's prefill) + fp8 KV 0.25 + QKV concat 0.12 + graph pool/engine ~1 + CUDA context ~0.7 + other desktop apps ~4.8.
- VRAM governance: `expandable_segments` (shrinkable segments), early `del` of prefill transients, `empty_cache` on failure (otherwise the process holds 20 GB of reserved memory), 3 s gpu_poll interval.
- **fp8 final conclusion (2026-12-02, retested on torch 2.8 + triton 3.4)**: a full tl.dot fp8 stack (fp8 KV + fp8 expert weights + M=16 padded MMA) was implemented and verified — numerically correct (valid SVGs, same token distribution as bf16), lower VRAM, **but no speed gain over bf16 (516-524)**. Bytes per step dropped 1.86 → 1.19 GB with zero time change: **the bottleneck has moved past the bandwidth wall to ~148 graph-node dispatch overhead** — byte-class optimizations (fp8/int8) no longer pay off in this architecture. 800+ tok/s needs megakernel-class fusion (hand-written C++/CUDA, merging ~148 kernels into ~40) or Linux + vLLM.
- Stack upgraded: torch 2.6 → 2.8.0+cu126, triton-windows 3.2 → 3.4.0, torchvision 0.23 (old wheels archived in runtime/wheels* for rollback).
- Tuning history: 146 (sdpa+graph) → 470 (fused kernels + zero-alloc loop) → 529 (in-graph argmax/EOS + finer attention chunking) → fixed a "per-job degradation" that was actually a stale `decode_t0` measurement artifact + graph-pool page eviction.
- Length cap: prompt + generation ≤ 8192 tokens (raise `MAX_LEN` in server.py for more).
- vLLM/llama.cpp are not directly usable: vLLM has no multimodal registration for this model and no native Windows support; llama.cpp is blocked by 2 shared experts (qwen2moe supports 1) and has no SAM vision-tower implementation.
- Note: bf16 greedy paths diverge slightly across attention implementations (eager/sdpa/graph); all outputs remain valid SVGs.

## Temperature advice (from the official README)
- Default is greedy decoding (`do_sample=False`) — use it directly for CAD/diagrams or anything requiring exact reproducibility.
- For natural-photo scenes, temperature 0.5-0.8 avoids repeated strokes (edit the `generate` kwargs in infer_hf.py).

## Environment notes (why not conda)
The local conda 4.9.2 (2020) cannot extract the new zstd-compressed `.conda` Python packages (everything 3.11/3.12 reports "corrupted"), and upgrading the base conda is risky — so the python.org 3.12.10 installer was silently installed into `runtime\Python312` (project-local, zero PATH/conda pollution).
Pinned to the official versions: torch==2.6.0+cu124 (later upgraded to 2.8.0+cu126), transformers==4.46.3, tokenizers==0.20.3, safetensors==0.8.0, pillow==13.0.0, einops==0.8.2, addict==2.4.0, easydict==1.14, accelerate==1.16.0, requests==2.34.2, huggingface_hub==0.36.0.

## Agent/harness integration
No special integration: the CLI is the interface — any agent can call `runtime\Python312\python.exe infer_hf.py <image>` and read the output SVG text.

## Download routes (China)
Model and wheels via hf-mirror.com / download.pytorch.org with an aria2 RPC (multi-connection); the Python installer via the huaweicloud mirror.

## Routes ruled out
- vLLM 0.33 official serving: Linux-only, not natively available on Windows
- Creating a new conda env: the old conda cannot extract the new package format (see above)
