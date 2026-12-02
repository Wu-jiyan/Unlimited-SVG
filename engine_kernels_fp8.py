# -*- coding: utf-8 -*-
"""底层 Triton 核: flash-decoding 注意力(fp8 KV, u32 手工解码) + 融合 MoE(fp8 权重) + 融合路由
绕开 triton fp8 加载路径: fp8 数据以 uint32 读入(4 字节/次), 整数位运算解码 e4m3"""
import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3_d1(b):
    """e4m3 单字节 → f32 (位运算解码)"""
    s = (b >> 7) & 1
    e = (b >> 3) & 15
    m = b & 7
    norm = (s << 31) | ((e + 120) << 23) | (m << 20)
    sub = (s << 31) | (118 << 23) | (m << 20)
    bits = tl.where(e == 0, sub, norm)
    f = bits.to(tl.float32, bitcast=True)
    is_nan = (e == 15) & (m == 7)
    return tl.where(is_nan, 0.0, f)


# ---------------- flash-decoding 注意力 (decode, q_len=1, fp8 KV u32 解码) ----------------
@triton.jit
def _attn_split_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, pos_ptr, ks_ptr, vs_ptr,
    part_m_ptr, part_l_ptr, part_acc_ptr,
    HD: tl.constexpr, MAXL: tl.constexpr, S: tl.constexpr, BS: tl.constexpr,
):
    # BS = 本 split 处理的 slot 数; HD=128 → 每 slot 32 个 u32
    h = tl.program_id(0)
    sp = tl.program_id(1)
    s0 = sp * BS
    pos = tl.load(pos_ptr)
    SCALE: tl.constexpr = 0.08838834764831845  # 1/sqrt(128)
    # q: (4, 32) 转置布局载入 (dim = 4c + k), bf16 → fp8 bits → u32 打包
    offs_k = tl.arange(0, 4)
    offs_c = tl.arange(0, 32)
    qm = h * HD + offs_k[:, None] + 4 * offs_c[None, :]
    qt = tl.load(q_ptr + qm).to(tl.float32) * SCALE
    q8b = qt.to(tl.float8e4nv).to(tl.int8, bitcast=True)
    q4 = tl.reshape(q8b, (4, 32))
    qa, qb = tl.split(q4)
    q0b, q2b = tl.split(qa)
    q1b, q3b = tl.split(qb)
    qp0 = _e4m3_d1(q0b.to(tl.uint8, bitcast=True).to(tl.uint32))
    qp1 = _e4m3_d1(q1b.to(tl.uint8, bitcast=True).to(tl.uint32))
    qp2 = _e4m3_d1(q2b.to(tl.uint8, bitcast=True).to(tl.uint32))
    qp3 = _e4m3_d1(q3b.to(tl.uint8, bitcast=True).to(tl.uint32))
    sk = tl.load(ks_ptr + h).to(tl.float32)
    sv = tl.load(vs_ptr + h).to(tl.float32)
    # KV: u32 tile (BS, 32), [slot, dc] 打包 dims 4dc+k
    offs_s = s0 + tl.arange(0, BS)
    m_kv = offs_s <= pos
    kp = k_cache_ptr + h * (MAXL * 32) + offs_s[:, None] * 32 + offs_c[None, :]
    kt32 = tl.load(kp, mask=m_kv[:, None], other=0)
    k0t = _e4m3_d1(kt32 & 255)
    k1t = _e4m3_d1((kt32 >> 8) & 255)
    k2t = _e4m3_d1((kt32 >> 16) & 255)
    k3t = _e4m3_d1((kt32 >> 24) & 255)
    scores = (tl.sum(k0t * qp0[None, :], axis=1)
              + tl.sum(k1t * qp1[None, :], axis=1)
              + tl.sum(k2t * qp2[None, :], axis=1)
              + tl.sum(k3t * qp3[None, :], axis=1)) * sk
    scores = tl.where(m_kv, scores, float("-inf"))
    m_blk = tl.max(scores, axis=0)
    p = tl.where(m_kv, tl.exp(scores - m_blk), 0.0)
    vp = v_cache_ptr + h * (MAXL * 32) + offs_s[:, None] * 32 + offs_c[None, :]
    vt32 = tl.load(vp, mask=m_kv[:, None], other=0)
    v0t = _e4m3_d1(vt32 & 255)
    v1t = _e4m3_d1((vt32 >> 8) & 255)
    v2t = _e4m3_d1((vt32 >> 16) & 255)
    v3t = _e4m3_d1((vt32 >> 24) & 255)
    a0 = tl.sum(p[:, None] * v0t, axis=0)
    a1 = tl.sum(p[:, None] * v1t, axis=0)
    a2 = tl.sum(p[:, None] * v2t, axis=0)
    a3 = tl.sum(p[:, None] * v3t, axis=0)
    # 交织回 dim 顺序: dim = 4*dc + k
    ar4 = tl.arange(0, 4)
    acc4 = tl.where(ar4[None, :] == 0, a0[:, None],
                    tl.where(ar4[None, :] == 1, a1[:, None],
                             tl.where(ar4[None, :] == 2, a2[:, None], a3[:, None])))
    acc = tl.reshape(acc4, (HD,))
    l_blk = tl.sum(p, axis=0)
    tl.store(part_m_ptr + h * S + sp, m_blk)
    tl.store(part_l_ptr + h * S + sp, l_blk)
    tl.store(part_acc_ptr + h * S * HD + sp * HD + tl.arange(0, HD), acc)


@triton.jit
def _attn_combine_kernel(part_m_ptr, part_l_ptr, part_acc_ptr, o_ptr,
                         HD: tl.constexpr, S: tl.constexpr):
    h = tl.program_id(0)
    offs_s = tl.arange(0, S)
    ms = tl.load(part_m_ptr + h * S + offs_s)
    ls = tl.load(part_l_ptr + h * S + offs_s)
    m_glob = tl.max(ms, axis=0)
    ws = tl.exp(ms - m_glob)
    ls_w = ls * ws
    denom = tl.sum(ls_w, axis=0)
    accs = tl.load(part_acc_ptr + h * S * HD + offs_s[:, None] * HD + tl.arange(0, HD)[None, :],
                   mask=(ls_w > 0)[:, None], other=0.0)
    num = tl.sum(accs * ws[:, None], axis=0)
    out = num / tl.maximum(denom, 1e-20)
    tl.store(o_ptr + h * HD + tl.arange(0, HD), out.to(tl.bfloat16))


# ---------------- KV 量化写入 (bf16 k/v → fp8 缓存, 每 head 静态 scale) ----------------
@triton.jit
def _kv_quant_update_kernel(k_ptr, v_ptr, ks_ptr, vs_ptr, ck_ptr, cv_ptr, cp_ptr,
                            NH: tl.constexpr, HD: tl.constexpr, MAXL: tl.constexpr):
    h = tl.program_id(0)
    pos = tl.load(cp_ptr)
    sk = tl.load(ks_ptr + h).to(tl.float32)
    sv = tl.load(vs_ptr + h).to(tl.float32)
    offs = tl.arange(0, HD)
    kv = tl.load(k_ptr + h * HD + offs).to(tl.float32) / sk
    vv = tl.load(v_ptr + h * HD + offs).to(tl.float32) / sv
    kv = tl.minimum(tl.maximum(kv, -448.0), 448.0)
    vv = tl.minimum(tl.maximum(vv, -448.0), 448.0)
    base = h * MAXL * HD + pos * HD + offs
    tl.store(ck_ptr + base, kv.to(ck_ptr.dtype.element_ty))
    tl.store(cv_ptr + base, vv.to(cv_ptr.dtype.element_ty))


# ---------------- 融合路由: fp32 GEMV + softmax + 迭代 greedy top-k ----------------
@triton.jit
def _moe_router_kernel(x_ptr, gate_w_ptr, ids_ptr, wgt_fp32_ptr,
                       H: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr,
                       BH: tl.constexpr):
    offs_e = tl.arange(0, E)
    acc = tl.zeros((E,), tl.float32)
    for h0 in range(0, H, BH):
        offs_h = h0 + tl.arange(0, BH)
        xv = tl.load(x_ptr + offs_h).to(tl.float32)
        w = tl.load(gate_w_ptr + offs_e[:, None] * H + offs_h[None, :]).to(tl.float32)
        acc += tl.sum(w * xv[None, :], axis=1)
    mx = tl.max(acc, axis=0)
    ex = tl.exp(acc - mx)
    scores = ex / tl.sum(ex, axis=0)
    for k in range(TOPK):
        wv = tl.max(scores, axis=0)
        idx = tl.argmax(scores, axis=0)
        tl.store(ids_ptr + k, idx.to(tl.int32))
        tl.store(wgt_fp32_ptr + k, wv)
        scores = tl.where(offs_e == idx, float("-inf"), scores)


# ---------------- 融合 MoE kernel1: gate+up+silu+mul → mid (fp8 u32 解码) ----------------
# grid: (TOPK*n_ib + NSH*n_ib,)  n_ib = I//BI
@triton.jit
def _moe_gate_up_kernel(x_ptr, gate_w_ptr, up_w_ptr, ids_ptr,
                        swg_ptr, swu_ptr, mid_ptr,
                        gs_ptr, us_ptr, sgs_ptr, sus_ptr,
                        H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr,
                        NSH: tl.constexpr, BI: tl.constexpr, BH4: tl.constexpr):
    pid = tl.program_id(0)
    n_ib = I // BI
    routed_n = TOPK * n_ib
    is_shared = pid >= routed_n
    offs_i = (pid % n_ib) * BI + tl.arange(0, BI)
    if is_shared:
        j = (pid - routed_n) // n_ib
        offs_h4 = tl.arange(0, BH4)
        offs_h = offs_h4 * 4
        acc_g = tl.zeros((BI,), tl.float32)
        acc_u = tl.zeros((BI,), tl.float32)
        for h0 in range(0, H // 4, BH4):
            oh = h0 + offs_h4
            x0 = tl.load(x_ptr + 4 * oh + 0).to(tl.float32)
            x1 = tl.load(x_ptr + 4 * oh + 1).to(tl.float32)
            x2 = tl.load(x_ptr + 4 * oh + 2).to(tl.float32)
            x3 = tl.load(x_ptr + 4 * oh + 3).to(tl.float32)
            gp = swg_ptr + j * (I * (H // 4)) + offs_i[:, None] * (H // 4) + oh[None, :]
            w32 = tl.load(gp)
            acc_g += (tl.sum(_e4m3_d1(w32 & 255) * x0[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32 >> 8) & 255) * x1[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32 >> 16) & 255) * x2[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32 >> 24) & 255) * x3[None, :], axis=1))
            up = swu_ptr + j * (I * (H // 4)) + offs_i[:, None] * (H // 4) + oh[None, :]
            w32u = tl.load(up)
            acc_u += (tl.sum(_e4m3_d1(w32u & 255) * x0[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32u >> 8) & 255) * x1[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32u >> 16) & 255) * x2[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32u >> 24) & 255) * x3[None, :], axis=1))
        sg = tl.load(sgs_ptr + j * I + offs_i).to(tl.float32)
        su = tl.load(sus_ptr + j * I + offs_i).to(tl.float32)
        g = (acc_g * sg).to(tl.bfloat16).to(tl.float32)
        u = (acc_u * su).to(tl.bfloat16).to(tl.float32)
        mid = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
        tl.store(mid_ptr + (TOPK + j) * I + offs_i, mid)
    else:
        slot = pid // n_ib
        ib = pid % n_ib
        e = tl.load(ids_ptr + slot)
        offs_h4 = tl.arange(0, BH4)
        offs_h = offs_h4 * 4
        acc_g = tl.zeros((BI,), tl.float32)
        acc_u = tl.zeros((BI,), tl.float32)
        for h0 in range(0, H // 4, BH4):
            oh = h0 + offs_h4
            x0 = tl.load(x_ptr + 4 * oh + 0).to(tl.float32)
            x1 = tl.load(x_ptr + 4 * oh + 1).to(tl.float32)
            x2 = tl.load(x_ptr + 4 * oh + 2).to(tl.float32)
            x3 = tl.load(x_ptr + 4 * oh + 3).to(tl.float32)
            gp = gate_w_ptr + e * (I * (H // 4)) + offs_i[:, None] * (H // 4) + oh[None, :]
            w32 = tl.load(gp)
            acc_g += (tl.sum(_e4m3_d1(w32 & 255) * x0[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32 >> 8) & 255) * x1[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32 >> 16) & 255) * x2[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32 >> 24) & 255) * x3[None, :], axis=1))
            up = up_w_ptr + e * (I * (H // 4)) + offs_i[:, None] * (H // 4) + oh[None, :]
            w32u = tl.load(up)
            acc_u += (tl.sum(_e4m3_d1(w32u & 255) * x0[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32u >> 8) & 255) * x1[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32u >> 16) & 255) * x2[None, :], axis=1)
                      + tl.sum(_e4m3_d1((w32u >> 24) & 255) * x3[None, :], axis=1))
        sg = tl.load(gs_ptr + e * I + offs_i).to(tl.float32)
        su = tl.load(us_ptr + e * I + offs_i).to(tl.float32)
        g = (acc_g * sg).to(tl.bfloat16).to(tl.float32)
        u = (acc_u * su).to(tl.bfloat16).to(tl.float32)
        mid = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
        tl.store(mid_ptr + slot * I + offs_i, mid)


# ---------------- 融合 MoE kernel2: down 投影 (fp8 u32 解码, 含共享专家) ----------------
@triton.jit
def _moe_down_kernel(mid_ptr, down_w_ptr, ids_ptr, swd_ptr, slot_out_ptr,
                     ds_ptr, sdws_ptr,
                     H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr,
                     NSH: tl.constexpr, BH: tl.constexpr, BI4: tl.constexpr):
    pid = tl.program_id(0)
    n_hb = H // BH
    routed_n = TOPK * n_hb
    is_shared = pid >= routed_n
    offs_h = (pid % n_hb) * BH + tl.arange(0, BH)
    if is_shared:
        j = (pid - routed_n) // n_hb
        acc = tl.zeros((BH,), tl.float32)
        for i0 in range(0, I // 4, BI4):
            oi4 = i0 + tl.arange(0, BI4)
            m0 = tl.load(mid_ptr + (TOPK + j) * I + 4 * oi4 + 0).to(tl.float32)
            m1 = tl.load(mid_ptr + (TOPK + j) * I + 4 * oi4 + 1).to(tl.float32)
            m2 = tl.load(mid_ptr + (TOPK + j) * I + 4 * oi4 + 2).to(tl.float32)
            m3 = tl.load(mid_ptr + (TOPK + j) * I + 4 * oi4 + 3).to(tl.float32)
            dp = swd_ptr + j * (H * (I // 4)) + offs_h[:, None] * (I // 4) + oi4[None, :]
            w32 = tl.load(dp)
            acc += (tl.sum(_e4m3_d1(w32 & 255) * m0[None, :], axis=1)
                    + tl.sum(_e4m3_d1((w32 >> 8) & 255) * m1[None, :], axis=1)
                    + tl.sum(_e4m3_d1((w32 >> 16) & 255) * m2[None, :], axis=1)
                    + tl.sum(_e4m3_d1((w32 >> 24) & 255) * m3[None, :], axis=1))
        sd = tl.load(sdws_ptr + j * H + offs_h).to(tl.float32)
        tl.store(slot_out_ptr + (TOPK + j) * H + offs_h, (acc * sd).to(tl.bfloat16))
    else:
        slot = pid // n_hb
        e = tl.load(ids_ptr + slot)
        acc = tl.zeros((BH,), tl.float32)
        for i0 in range(0, I // 4, BI4):
            oi4 = i0 + tl.arange(0, BI4)
            m0 = tl.load(mid_ptr + slot * I + 4 * oi4 + 0).to(tl.float32)
            m1 = tl.load(mid_ptr + slot * I + 4 * oi4 + 1).to(tl.float32)
            m2 = tl.load(mid_ptr + slot * I + 4 * oi4 + 2).to(tl.float32)
            m3 = tl.load(mid_ptr + slot * I + 4 * oi4 + 3).to(tl.float32)
            dp = down_w_ptr + e * (H * (I // 4)) + offs_h[:, None] * (I // 4) + oi4[None, :]
            w32 = tl.load(dp)
            acc += (tl.sum(_e4m3_d1(w32 & 255) * m0[None, :], axis=1)
                    + tl.sum(_e4m3_d1((w32 >> 8) & 255) * m1[None, :], axis=1)
                    + tl.sum(_e4m3_d1((w32 >> 16) & 255) * m2[None, :], axis=1)
                    + tl.sum(_e4m3_d1((w32 >> 24) & 255) * m3[None, :], axis=1))
        sd = tl.load(ds_ptr + e * H + offs_h).to(tl.float32)
        tl.store(slot_out_ptr + slot * H + offs_h, (acc * sd).to(tl.bfloat16))


# ---------------- 融合 MoE kernel3: 加权求和 (TOPK+NSHARE 槽, 共享权重=1) ----------------
@triton.jit
def _moe_wsum_kernel(slot_out_ptr, wgt_fp32_ptr, out_ptr, H: tl.constexpr,
                     TOPK: tl.constexpr, NSH: tl.constexpr, BH: tl.constexpr):
    pid = tl.program_id(0)
    offs_h = pid * BH + tl.arange(0, BH)
    acc = tl.zeros((BH,), tl.float32)
    for p in range(TOPK):
        w = tl.load(wgt_fp32_ptr + p)
        v = tl.load(slot_out_ptr + p * H + offs_h).to(tl.float32)
        acc += w * v
    for j in range(NSH):
        v = tl.load(slot_out_ptr + (TOPK + j) * H + offs_h).to(tl.float32)
        acc += v
    tl.store(out_ptr + offs_h, acc.to(tl.bfloat16))


# ---------------- add + rmsnorm 融合 ----------------
@triton.jit
def _add_rmsnorm_kernel(a_ptr, b_ptr, w_ptr, out_ptr, out_res_ptr,
                        eps, H: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < H
    a = tl.load(a_ptr + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)
    s = a + b
    tl.store(out_res_ptr + offs, s.to(tl.bfloat16), mask=m)
    var = tl.sum(s * s, axis=0) / H
    inv = 1.0 / tl.sqrt(var + eps)
    xn = (s * inv).to(tl.bfloat16).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (w * xn).to(tl.bfloat16), mask=m)
