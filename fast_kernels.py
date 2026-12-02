# -*- coding: utf-8 -*-
"""手写 Triton 融合核: RMSNorm / RoPE(decode) / SiLU-Mul"""
import torch
import triton
import triton.language as tl

@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, out_ptr, eps, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < H
    x = tl.load(x_ptr + row * H + offs, mask=m, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H
    inv = 1.0 / tl.sqrt(var + eps)
    xn = (x * inv).to(tl.bfloat16).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    y = (w * xn).to(tl.bfloat16)
    tl.store(out_ptr + row * H + offs, y, mask=m)

def rmsnorm_triton(x, weight, eps=1e-6, out=None):
    # x: (..., H) bf16 → out
    H = x.shape[-1]
    if out is None:
        out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(H)
    _rmsnorm_kernel[(1,)](x, weight, out, eps, H=H, BLOCK=BLOCK)
    return out

@triton.jit
def _rope_decode_kernel(q_ptr, k_ptr, inv_freq_ptr, pos_ptr, oq_ptr, ok_ptr,
                        NH: tl.constexpr, HD: tl.constexpr, HALF: tl.constexpr):
    pid = tl.program_id(0)  # head index
    pos = tl.load(pos_ptr).to(tl.float32)
    offs = tl.arange(0, HALF)
    inv = tl.load(inv_freq_ptr + offs).to(tl.float32)
    ang = pos * inv
    cs = tl.cos(ang)
    sn = tl.sin(ang)
    base = pid * HD
    q1 = tl.load(q_ptr + base + offs).to(tl.float32)
    q2 = tl.load(q_ptr + base + HALF + offs).to(tl.float32)
    k1 = tl.load(k_ptr + base + offs).to(tl.float32)
    k2 = tl.load(k_ptr + base + HALF + offs).to(tl.float32)
    tl.store(oq_ptr + base + offs, (q1 * cs - q2 * sn).to(tl.bfloat16))
    tl.store(oq_ptr + base + HALF + offs, (q2 * cs + q1 * sn).to(tl.bfloat16))
    tl.store(ok_ptr + base + offs, (k1 * cs - k2 * sn).to(tl.bfloat16))
    tl.store(ok_ptr + base + HALF + offs, (k2 * cs + k1 * sn).to(tl.bfloat16))

def rope_decode_triton(q, k, inv_freq, pos_buf, oq=None, ok=None, nh=10, hd=128):
    # q/k: (1,NH,1,HD) 4-D / (NH,HD) 2-D / 扁平 (1280,); 可写预分配缓冲
    if q.dim() == 4:
        NH, HD = q.shape[1], q.shape[-1]
    elif q.dim() == 2:
        NH, HD = q.shape[-2], q.shape[-1]
    else:
        NH, HD = nh, hd
    if oq is None:
        oq = torch.empty_like(q)
    if ok is None:
        ok = torch.empty_like(k)
    _rope_decode_kernel[(NH,)](q, k, inv_freq, pos_buf, oq, ok,
                               NH=NH, HD=HD, HALF=HD // 2)
    return oq, ok

@triton.jit
def _silu_mul_kernel(g_ptr, u_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (g * tl.sigmoid(g) * u).to(tl.bfloat16), mask=m)

def silu_mul_triton(g, u):
    out = torch.empty_like(g)
    n = g.numel()
    BLOCK = 1024
    _silu_mul_kernel[(triton.cdiv(n, BLOCK),)](g, u, out, n, BLOCK=BLOCK)
    return out
