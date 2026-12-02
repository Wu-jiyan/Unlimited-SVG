# -*- coding: utf-8 -*-
"""u32 手工解码 e4m3 vs bf16 直接读: 带宽对比 + 正确性"""
import torch
import triton
import triton.language as tl
import time

dev = "cuda"

@triton.jit
def _e4m3_d1(b):
    s = (b >> 7) & 1
    e = (b >> 3) & 15
    m = b & 7
    norm = (s << 31) | ((e + 120) << 23) | (m << 20)
    sub = (s << 31) | (118 << 23) | (m << 20)
    bits = tl.where(e == 0, sub, norm)
    f = bits.to(tl.float32, bitcast=True)
    is_nan = (e == 15) & (m == 7)
    return tl.where(is_nan, 0.0, f)

@triton.jit
def _read_bf16(x_ptr, o_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(o_ptr + offs, x)

@triton.jit
def _read_u32fp8(x_ptr, o_ptr, N4, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(x_ptr + offs)
    f0 = _e4m3_d1(w & 255)
    f1 = _e4m3_d1((w >> 8) & 255)
    f2 = _e4m3_d1((w >> 16) & 255)
    f3 = _e4m3_d1((w >> 24) & 255)
    o4 = offs * 4
    tl.store(o_ptr + o4 + 0, f0)
    tl.store(o_ptr + o4 + 1, f1)
    tl.store(o_ptr + o4 + 2, f2)
    tl.store(o_ptr + o4 + 3, f3)

MB = 512
N = MB * 1024 * 1024 // 2          # bf16 元素数
x_bf = torch.randn(N, device=dev, dtype=torch.bfloat16)
o = torch.empty(N, device=dev, dtype=torch.float32)
BLOCK = 2048

grid = (triton.cdiv(N, BLOCK),)
_read_bf16[grid](x_bf, o, N, BLOCK=BLOCK)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    _read_bf16[grid](x_bf, o, N, BLOCK=BLOCK)
torch.cuda.synchronize()
print(f"read bf16: {N*2*10/(time.perf_counter()-t0)/1e9:.0f} GB/s")

# fp8: 量化到 e4m3 (torch) → uint8 → uint32 视图
x8 = x_bf.clamp(-448, 448).to(torch.float8_e4m3fn)
x_u32 = x8.view(torch.uint8).view(torch.uint32)
N4 = N // 4
grid4 = (triton.cdiv(N4, BLOCK),)
_read_u32fp8[grid4](x_u32, o, N4, BLOCK=BLOCK)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    _read_u32fp8[grid4](x_u32, o, N4, BLOCK=BLOCK)
torch.cuda.synchronize()
print(f"read fp8(u32解码): {N4*16*10/(time.perf_counter()-t0)/1e9:.0f} GB/s (fp8 字节流)")

# 正确性
ref = x_bf.float()
err = (o - ref).abs()
idx = int(err.argmax().item())
u8 = x8.view(torch.uint8)
print(f"worst idx={idx}: x={ref[idx].item():.6f} mine={o[idx].item():.6f} "
      f"torch_fp8={x8[idx].float().item():.6f} bits={u8[idx].item():08b}")
rel = (err / ref.abs().clamp_min(1e-3))
big = (rel > 0.2).sum().item()
print(f"rel>20% 的元素数: {big} / {N} (randn 小值处 e4m3 相对误差天然大)")
print(f"|x|>0.1 的元素 rel max: {(rel[ref.abs() > 0.1]).max().item():.4f}")
