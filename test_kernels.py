# -*- coding: utf-8 -*-
"""引擎核正确性验证: 与参考实现逐一对拍"""
import torch
import triton
from fast_kernels import rmsnorm_triton, rope_decode_triton
import engine_kernels as ek

torch.manual_seed(7)
dev = "cuda"
NH, HD, MAXL, S, BKV = 10, 128, 8192, 16, 512
H, I, E, TOPK, NSH = 1280, 896, 64, 6, 2

# ---- 1. flash-decoding 注意力 vs SDPA(全量+mask) ----
pos = 1500
q = torch.randn(NH, HD, device=dev, dtype=torch.bfloat16)
kc = torch.randn(NH, MAXL, HD, device=dev, dtype=torch.bfloat16)
vc = torch.randn(NH, MAXL, device=dev, dtype=torch.bfloat16) if False else torch.randn(NH, MAXL, HD, device=dev, dtype=torch.bfloat16)
pm = torch.zeros(NH, S, device=dev, dtype=torch.float32)
pl = torch.zeros(NH, S, device=dev, dtype=torch.float32)
pa = torch.zeros(NH, S, HD, device=dev, dtype=torch.float32)
pos_t = torch.tensor([pos], device=dev, dtype=torch.long)
ek._attn_split_kernel[(NH, S)](q, kc, vc, pos_t, pm, pl, pa, HD=HD, MAXL=MAXL, S=S, BKV=BKV)
out = torch.empty(NH, HD, device=dev, dtype=torch.bfloat16)
ek._attn_combine_kernel[(NH,)](pm, pl, pa, out, HD=HD, S=S)
# 参考: 精确 fp32 einsum (sdpa 的 bf16 后端数值噪声大, 不作参考)
qf = q.float()
kf = kc.float()[:, :pos + 1]
vf = vc.float()[:, :pos + 1]
sc = torch.einsum('nd,npd->np', qf, kf) * 0.08838834764831845
w = torch.softmax(sc, dim=-1)
ref = torch.einsum('np,npd->nd', w, vf)
diff = (out.float() - ref).abs().max().item()
print(f"[attn] max diff vs fp32-ref: {diff:.4f} {'OK' if diff < 0.15 else 'FAIL'}")

# ---- 2. 融合路由 vs eager gate 链 ----
x = torch.randn(H, device=dev, dtype=torch.bfloat16)
gate_w = torch.randn(E, H, device=dev, dtype=torch.bfloat16)
gate32 = gate_w.float().contiguous()
ids = torch.zeros(TOPK, device=dev, dtype=torch.int32)
w32 = torch.zeros(TOPK, device=dev, dtype=torch.float32)
ek._moe_router_kernel[(1,)](x, gate32, ids, w32, H=H, E=E, TOPK=TOPK, BH=256)
logits = (gate_w.float() @ x.float())
scores = torch.softmax(logits, dim=-1)
ref_vals, ref_idx = torch.topk(scores, TOPK)
ok_ids = all(int(ids[k]) == int(ref_idx[k]) for k in range(TOPK))
wdiff = max(abs(float(w32[k]) - float(ref_vals[k])) for k in range(TOPK))
print(f"[router] ids match: {ok_ids}, weight diff: {wdiff:.5f} {'OK' if ok_ids and wdiff < 1e-4 else 'FAIL'}")

# ---- 3. 融合 MoE vs batched bmm 参考 ----
gw = torch.randn(E, I, H, device=dev, dtype=torch.bfloat16)
uw = torch.randn(E, I, H, device=dev, dtype=torch.bfloat16)
dw = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16)
sgw = torch.randn(NSH, I, H, device=dev, dtype=torch.bfloat16)
suw = torch.randn(NSH, I, H, device=dev, dtype=torch.bfloat16)
sdw = torch.randn(NSH, H, I, device=dev, dtype=torch.bfloat16)
mid = torch.zeros(TOPK + NSH, I, device=dev, dtype=torch.bfloat16)
slot_out = torch.zeros(TOPK + NSH, H, device=dev, dtype=torch.bfloat16)
moe_out = torch.zeros(H, device=dev, dtype=torch.bfloat16)
ek._moe_gate_up_kernel[(TOPK * 7 + NSH * 7,)](x, gw, uw, ids, sgw, suw, mid,
                                              H=H, I=I, TOPK=TOPK, NSH=NSH, BI=128, BH=256)
ek._moe_down_kernel[(TOPK * 10 + NSH * 10,)](mid, dw, ids, sdw, slot_out,
                                             H=H, I=I, TOPK=TOPK, NSH=NSH, BH=128, BI=128)
ek._moe_wsum_kernel[(5,)](slot_out, w32, moe_out, H=H, TOPK=TOPK, NSH=NSH, BH=256)
# 参考 (linear 输出先 bf16 舍入再 SiLU, 与原模型/内核语义一致)
acc = torch.zeros(H, device=dev, dtype=torch.float32)
for p in range(TOPK):
    e = int(ids[p])
    g = (gw[e].float() @ x.float()).to(torch.bfloat16).float()
    u = (uw[e].float() @ x.float()).to(torch.bfloat16).float()
    midr = (g * torch.sigmoid(g) * u).to(torch.bfloat16)
    o = dw[e].float() @ midr.float()
    acc += float(w32[p]) * o
for j in range(NSH):
    g = (sgw[j].float() @ x.float()).to(torch.bfloat16).float()
    u = (suw[j].float() @ x.float()).to(torch.bfloat16).float()
    midr = (g * torch.sigmoid(g) * u).to(torch.bfloat16)
    o = sdw[j].float() @ midr.float()
    acc += o
mdiff = (moe_out.float() - acc).abs().max().item()
rel = mdiff / max(acc.abs().max().item(), 1e-9)
print(f"[moe] max diff={mdiff:.4f} rel={rel:.5f} {'OK' if rel < 0.01 else 'FAIL'}")

# ---- 4. add+norm 融合 vs torch ----
a = torch.randn(H, device=dev, dtype=torch.bfloat16)
b = torch.randn(H, device=dev, dtype=torch.bfloat16)
w = torch.randn(H, device=dev, dtype=torch.bfloat16)
ores = torch.zeros(H, device=dev, dtype=torch.bfloat16)
onrm = torch.zeros(H, device=dev, dtype=torch.bfloat16)
ek._add_rmsnorm_kernel[(1,)](a, b, w, onrm, ores, 1e-6, H=H, BLOCK=2048)
s = a.float() + b.float()
rms = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6)
refn = (w.float() * (s * rms).to(torch.bfloat16).float()).to(torch.bfloat16).float()
d1 = (ores.float() - s).abs().max().item()
d2 = (onrm.float() - refn).abs().max().item()
print(f"[addnorm] res diff: {d1:.4f} norm diff: {d2:.4f} {'OK' if d2 < 0.05 else 'FAIL'}")

# ---- 5. rope 验证 ----
pos_buf = torch.tensor([[300]], device=dev, dtype=torch.long)
inv_freq = 1.0 / (10000 ** (torch.arange(0, 128, 2, device=dev, dtype=torch.float32) / 128))
q2 = torch.randn(NH, HD, device=dev, dtype=torch.bfloat16)
k2 = torch.randn(NH, HD, device=dev, dtype=torch.bfloat16)
oq, okk = rope_decode_triton(q2, k2, inv_freq, pos_buf)
# 参考
pf = torch.arange(0, HD, 2, device=dev, dtype=torch.float32) / HD
ang = 300.0 * inv_freq
cs, sn = ang.cos(), ang.sin()
q1h, q2h = q2.float()[:, :64], q2.float()[:, 64:]
rq = torch.cat([q1h * cs - q2h * sn, q2h * cs + q1h * sn], dim=-1)
rd = (oq.float() - rq).abs().max().item()
print(f"[rope] max diff: {rd:.4f} {'OK' if rd < 0.05 else 'FAIL'}")
print("ALL DONE")
