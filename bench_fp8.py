# -*- coding: utf-8 -*-
"""fp8 微基准: 定位慢的根源 — 载入带宽 vs tl.dot 张量核心"""
import torch
import triton
import triton.language as tl
import time

dev = "cuda"

@triton.jit
def _read_kernel(x_ptr, o_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(x_ptr + offs, mask=m).to(tl.float32)
    tl.store(o_ptr + offs, x, mask=m)

def bench_read(dtype, MB=512, iters=10):
    N = MB * 1024 * 1024
    x = torch.randn(N, device=dev, dtype=torch.float32)
    if dtype == "fp8":
        x8 = (x.clamp(-448, 448)).to(torch.float8_e4m3fn)
        x = x8
    x = x.contiguous()
    o = torch.empty(N, device=dev, dtype=torch.float32)
    BLOCK = 4096
    grid = (triton.cdiv(N, BLOCK),)
    _read_kernel[grid](x, o, N, BLOCK=BLOCK)  # warm
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _read_kernel[grid](x, o, N, BLOCK=BLOCK)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gbs = N * x.element_size() * iters / dt / 1e9
    print(f"  read {dtype}: {gbs:.0f} GB/s")
    return gbs

# ---- tl.dot: bf16 vs fp8 ----
@triton.jit
def _dot_kernel(a_ptr, b_ptr, o_ptr, M, N, K,
                sam, sak, sbn, sbk,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                ADTYPE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        am = offs_m < M
        an = offs_n < N
        ak = offs_k < K
        a = tl.load(a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak,
                    mask=am[:, None] & ak[None, :], other=0.0)
        b = tl.load(b_ptr + offs_k[:, None] * sbn + offs_n[None, :] * sbk,
                    mask=ak[:, None] & an[None, :], other=0.0)
        acc += tl.sum(a.to(tl.float32)[:, :, None] * tl.zeros((BM, BN, 0), tl.float32).sum(2)[None, None, :] * 0, axis=0) * 0  # placeholder
    tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=am[:, None] & an[None, :])

@triton.jit
def _dot_bf16(a_ptr, b_ptr, o_ptr, M, N, K,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :], acc)

@triton.jit
def _dot_fp8(a_ptr, b_ptr, o_ptr, M, N, K,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :]).to(tl.bfloat16)
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :], acc)

M, N, K = 128, 896, 1280
a_bf = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
b_bf = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
o = torch.empty(M, N, device=dev, dtype=torch.float32)
a_f8 = a_bf.clamp(-448, 448).to(torch.float8_e4m3fn)

def bench_dot(fn, grid, args, label, iters=50):
    fn[grid](*args)  # warm
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn[grid](*args)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    flops = 2 * M * N * K / dt / 1e12
    print(f"  {label}: {dt*1e6:.0f} us  ({flops:.1f} TFLOPS)")

print("== load bandwidth ==")
bench_read("bf16")
bench_read("fp8")
print("== tl.dot (128x896x1280) ==")
bench_dot(_dot_bf16, (1, 7), (a_bf, b_bf, o, M, N, K, 128, 128, 64), "bf16 dot")
bench_dot(_dot_fp8, (1, 7), (a_f8, b_bf, o, M, N, K, 128, 128, 64), "fp8(a) x bf16(b) dot")
