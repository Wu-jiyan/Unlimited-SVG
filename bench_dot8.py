# -*- coding: utf-8 -*-
"""正经的 fp8×fp8 tl.dot 吞吐基准 (张量核心路径) vs bf16"""
import torch
import triton
import triton.language as tl
import time

dev = "cuda"

@triton.jit
def _dot_kernel(a_ptr, b_ptr, o_ptr, M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                AF8: tl.constexpr, BF8: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
        if AF8 and not BF8:
            acc = tl.dot(a.to(tl.bfloat16), b, acc)
        elif AF8 and BF8:
            acc = tl.dot(a, b, acc)
        else:
            acc = tl.dot(a, b, acc)
    tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :], acc)

def bench(M, N, K, af8, bf8, iters=200):
    if af8:
        a = (torch.randn(M, K, device=dev, dtype=torch.float32).clamp(-448, 448)).to(torch.float8_e4m3fn)
    else:
        a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    if bf8:
        b = (torch.randn(K, N, device=dev, dtype=torch.float32).clamp(-448, 448)).to(torch.float8_e4m3fn)
    else:
        b = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
    o = torch.empty(M, N, device=dev, dtype=torch.float32)
    BM, BN, BK = 16, 128, 128
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    args = (a, b, o, M, N, K, BM, BN, BK, af8, bf8)
    _dot_kernel[grid](*args)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _dot_kernel[grid](*args)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    bytes_moved = (M * K * a.element_size() + K * N * b.element_size()) * 1.0
    print(f"  a={'fp8' if af8 else 'bf16'} b={'fp8' if bf8 else 'bf16'}: {dt*1e6:.0f} us  "
          f"bytes/s={bytes_moved/dt/1e9:.0f} GB/s  ({2*M*N*K/dt/1e12:.1f} TFLOPS)")

print("== MoE 形状: (16,1280)x(1280,896) — M=16 padded ==")
bench(16, 896, 1280, False, False)
bench(16, 896, 1280, True, True)
print("== 注意力形状: (16,128)x(128,2560 slots) — 模拟 KV 块读取 ==")
bench(16, 2560, 128, False, False)
bench(16, 2560, 128, True, True)
