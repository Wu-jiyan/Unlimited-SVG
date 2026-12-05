# -*- coding: utf-8 -*-
"""Unlimited SVG 转绘工作台后端: stdlib HTTP + SSE, 零第三方依赖"""
import json, re, time, uuid, shutil, threading, subprocess, os, sys, types
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from xml.etree import ElementTree
from transformers.generation.streamers import BaseStreamer
from transformers.cache_utils import StaticCache, DynamicCache
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.llama.modeling_llama import LlamaSdpaAttention, apply_rotary_pos_emb
from fast_kernels import rmsnorm_triton, rope_decode_triton, silu_mul_triton
import engine_kernels as ek

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Unlimited-SVG"
DIST = ROOT / "ui" / "dist"
UPLOADS = ROOT / "uploads"
RESULTS = ROOT / "results"
PORT = 8765
for d in (UPLOADS, RESULTS):
    d.mkdir(exist_ok=True)

ST = {
    "status": "idle", "error": "", "cancelled": False, "stage": "",
    "tokens": 0, "tps_now": 0, "tps_avg": 0,
    "preprocess_sec": 0, "encode_sec": 0, "decode_sec": 0, "total_sec": 0,
    "svg_closed": False, "path_count": 0, "text_count": 0,
    "tail": "", "model_loaded": False, "input_ready": False, "input_stamp": 0,
    "note": "", "job_id": "",
}
LOCK = threading.Lock()
GPU = {"util": 0, "memUsed": 0, "memTotal": 24564}
JOB_DIR = None
PARTIAL = {"text": "", "closed": False}   # 解码中的部分 SVG 文本(实时预览用)

def set_state(**kw):
    with LOCK:
        ST.update(kw)

# ---------------- GPU 轮询 ----------------
def gpu_poll():
    while True:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10).stdout.strip()
            util, mu, mt = [int(x.strip()) for x in out.split("\n")[0].split(",")]
            GPU.update(util=util, memUsed=mu, memTotal=mt)
        except Exception:
            pass
        time.sleep(3.0)

threading.Thread(target=gpu_poll, daemon=True).start()

# ---------------- 模型与推理 ----------------
MODEL = {"model": None, "tokenizer": None, "orig_generate": None}
ENGINE = {"engine": None, "ok": False}
MAX_LEN = 16384

class GraphEngine:
    """CUDA Graph 定制解码引擎: StaticCache + SDPA + 批量 MoE, 一次捕获逐步 replay"""
    def __init__(self, model, tokenizer, prep, max_len=MAX_LEN):
        self.model = model
        self.tk = tokenizer
        self.prep = prep
        self.max_len = max_len
        nl = len(model.model.layers)
        # bf16 KV 缓存
        self.kc = torch.zeros(nl, 10, max_len, 128, dtype=torch.bfloat16, device="cuda")
        self.vc = torch.zeros(nl, 10, max_len, 128, dtype=torch.bfloat16, device="cuda")
        self.k_s = torch.ones(nl, 10, device="cuda")
        self.v_s = torch.ones(nl, 10, device="cuda")
        self.tok_buf = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.pos_buf = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.cp_buf = torch.zeros(1, dtype=torch.long, device="cuda")
        self.stream_buf = torch.zeros(1280, dtype=torch.bfloat16, device="cuda")
        self.x_buf = torch.zeros(1280, dtype=torch.bfloat16, device="cuda")
        self.attn_out = torch.zeros(1280, dtype=torch.bfloat16, device="cuda")
        self.res_buf = torch.zeros(1280, dtype=torch.bfloat16, device="cuda")
        self.moe_out = torch.zeros(1280, dtype=torch.bfloat16, device="cuda")
        self.oq_buf = torch.zeros(1280, dtype=torch.bfloat16, device="cuda")
        self.ok_buf = torch.zeros(1280, dtype=torch.bfloat16, device="cuda")
        self.mid_buf = torch.zeros(8, 896, dtype=torch.bfloat16, device="cuda")
        self.slot_out = torch.zeros(8, 1280, dtype=torch.bfloat16, device="cuda")
        self.p_m = torch.zeros(10, 64, dtype=torch.float32, device="cuda")
        self.p_l = torch.zeros(10, 64, dtype=torch.float32, device="cuda")
        self.p_acc = torch.zeros(10, 64, 128, dtype=torch.float32, device="cuda")
        self.r_ids = torch.zeros(6, dtype=torch.int32, device="cuda")
        self.r_w32 = torch.zeros(6, dtype=torch.float32, device="cuda")
        self.eos_buf = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.ring_buf = torch.zeros(32768, dtype=torch.long, device="cuda")
        ar = torch.arange(max_len, device="cuda")
        self.mask_buf = torch.where(ar <= self.cp_buf[0], 0.0,
                                    torch.finfo(torch.bfloat16).min).view(1, 1, 1, max_len).to(torch.bfloat16)
        self.bf16_min = torch.finfo(torch.bfloat16).min
        self.graph = None
        self.ok = False
        self.eos_id = tokenizer.eos_token_id
        self.temp = 0.0                       # 0 = 贪婪; >0 图内温度采样(官方建议照片类 0.5~0.8)
        self.rand_buf = torch.rand(max_len, device="cuda")   # 每 job 预生成的随机数序列
        # 采样时必须屏蔽的特殊 token (保留 EOS 以便正常终止)
        _special = [i for i in tokenizer.all_special_ids if i != tokenizer.eos_token_id]
        self.bad_ids = torch.tensor(_special, dtype=torch.long, device="cuda")
        self.bad_mask = torch.zeros(129280, dtype=torch.bool, device="cuda")
        self.bad_mask[self.bad_ids] = True   # 静态掩码: 图捕获兼容 (动态 index_put 不可捕获)
        for layer in model.model.layers:
            layer.self_attn.forward = self._make_attn_fwd(layer.self_attn, self.cp_buf, self.mask_buf)

    def _make_attn_fwd(self, attn, cp_buf, mask_buf):
        # prefill (q_len>1) 走原 sdpa/eager; decode 走内核管线; 引擎失败时此 fwd 也可独立完成解码 (回退)
        orig = type(attn).forward
        def fwd(self_attn, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False, **kw):
            if hidden_states.shape[1] != 1:
                return orig(self_attn, hidden_states, attention_mask=attention_mask,
                            position_ids=position_ids, past_key_value=past_key_value,
                            output_attentions=output_attentions, use_cache=use_cache)
            bsz, q_len, _ = hidden_states.shape
            q = self_attn.q_proj(hidden_states).view(bsz, q_len, self_attn.num_heads, self_attn.head_dim).transpose(1, 2)
            k = self_attn.k_proj(hidden_states).view(bsz, q_len, self_attn.num_key_value_heads, self_attn.head_dim).transpose(1, 2)
            v = self_attn.v_proj(hidden_states).view(bsz, q_len, self_attn.num_key_value_heads, self_attn.head_dim).transpose(1, 2)
            q, k = rope_decode_triton(q, k, self_attn.rotary_emb.inv_freq, position_ids)
            k, v = past_key_value.update(k, v, self_attn.layer_idx, {"cache_position": cp_buf})
            kv_len = k.shape[2]
            m = torch.zeros((1, 1, 1, kv_len), dtype=hidden_states.dtype, device=hidden_states.device)
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=m, dropout_p=0.0, is_causal=False)
            out = out.transpose(1, 2).reshape(bsz, q_len, -1)
            return self_attn.o_proj(out), None, past_key_value
        return types.MethodType(fwd, attn)

    def _step(self):
        prep = self.prep
        F = torch.nn.functional
        h = self.model.model.embed_tokens(self.tok_buf).view(1280)
        x = rmsnorm_triton(h, prep[0]["n1"]).view(1280)
        for i in range(12):
            d = prep[i]
            qkv = F.linear(x, d["qkv"])                       # (3840,)
            q = qkv[0:1280]; k = qkv[1280:2560]; v = qkv[2560:3840]
            rope_decode_triton(q, k, d["inv_freq"], self.pos_buf, self.oq_buf, self.ok_buf,
                               nh=10, hd=128)
            ek._kv_quant_update_kernel[(10,)](
                self.ok_buf, v, self.k_s[i], self.v_s[i], self.kc[i], self.vc[i],
                self.cp_buf, NH=10, HD=128, MAXL=self.max_len)
            ek._attn_split_kernel[(10, 64)](
                self.oq_buf, self.kc[i], self.vc[i], self.pos_buf,
                self.k_s[i], self.v_s[i], self.p_m, self.p_l, self.p_acc,
                HD=128, MAXL=self.max_len, S=64, BKV=256)
            ek._attn_combine_kernel[(10,)](
                self.p_m, self.p_l, self.p_acc, self.attn_out, HD=128, S=64)
            o = F.linear(self.attn_out, d["o"])               # (1280,)
            if i == 0:
                ek._add_rmsnorm_kernel[(1,)](h, o, d["n2"], self.x_buf, self.res_buf,
                                             1e-6, H=1280, BLOCK=2048)
            else:
                ek._add_rmsnorm_kernel[(1,)](self.stream_buf, o, d["n2"], self.x_buf,
                                             self.res_buf, 1e-6, H=1280, BLOCK=2048)
            x2 = self.x_buf
            if d["moe"]:
                ek._moe_router_kernel[(1,)](x2, d["gate32"], self.r_ids, self.r_w32,
                                            H=1280, E=64, TOPK=6, BH=256)
                ek._moe_gate_up_kernel[(6 * 7 + 2 * 7,)](
                    x2, d["gw8f"], d["uw8f"], self.r_ids, d["swg8f"], d["swu8f"], self.mid_buf,
                    d["gws"], d["uws"], d["swgs"], d["swus"],
                    H=1280, I=896, TOPK=6, NSH=2, BI=128, BH=256)
                ek._moe_down_kernel[(6 * 10 + 2 * 10,)](
                    self.mid_buf, d["dw8f"], self.r_ids, d["swd8f"], self.slot_out,
                    d["dws"], d["swds"],
                    H=1280, I=896, TOPK=6, NSH=2, BH=128, BI=128)
                ek._moe_wsum_kernel[(5,)](self.slot_out, self.r_w32, self.moe_out,
                                          H=1280, TOPK=6, NSH=2, BH=256)
                mlp_out = self.moe_out
            else:
                g = F.linear(x2, d["gate_p"])
                u = F.linear(x2, d["up_p"])
                mlp_out = F.linear(F.silu(g) * u, d["down_p"]).view(1280)
            nxt_w = prep[i + 1]["n1"] if i < 11 else prep[0]["final_n"]
            ek._add_rmsnorm_kernel[(1,)](self.res_buf, mlp_out, nxt_w,
                                         self.x_buf, self.stream_buf, 1e-6, H=1280, BLOCK=2048)
            x = self.x_buf
        logits = self.model.lm_head(x.view(1, 1, 1280))
        if self.temp > 0:
            # 图内温度采样: 屏蔽特殊 token → softmax→cumsum→按预生成随机数取分位
            l1 = logits[0].view(-1).float().masked_fill(self.bad_mask, float("-inf"))
            r = self.rand_buf[self.pos_buf].view(1)
            cum = torch.cumsum(torch.softmax(l1 / self.temp, dim=-1), dim=-1)
            self._tok = torch.searchsorted(cum, r, right=False).clamp_max(cum.shape[0] - 1)
        else:
            self._tok = torch.argmax(logits[0], dim=-1)
        self.eos_buf += (self._tok == self.eos_id).to(torch.int32)
        # 图内推进位置/令牌: 下一次 replay 直接就绪 (循环侧零额外提交)
        self.pos_buf += 1
        self.cp_buf.copy_(self.pos_buf[0])
        self.tok_buf.copy_(self._tok.view(1, 1))
        return logits[0]

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=s, capture_error_mode="thread_local"):
            self._out = self._step()
        self.ok = True

    def generate(self, input_ids, images, images_seq_mask, images_spatial_crop,
                 max_new_tokens=30000, on_progress=None, cancel_fn=None, temp=0.0):
        L = input_ids.shape[1]
        self.temp = float(temp)
        if self.temp > 0:
            self.rand_buf.copy_(torch.rand_like(self.rand_buf))   # 每 job 新的随机序列
        dyn = DynamicCache()
        with torch.inference_mode():
            out = self.model.forward(
                input_ids=input_ids,
                attention_mask=torch.ones(1, L, dtype=torch.long, device="cuda"),
                images=images, images_seq_mask=images_seq_mask,
                images_spatial_crop=images_spatial_crop, past_key_values=dyn,
                use_cache=True, return_dict=False)
            first = out[0][0, -1].argmax().view(1, 1)
            for i in range(len(dyn.key_cache)):
                # 直接 bf16 拷贝 (无缩放/截断): 消除 fp8 时代残留的数值失真
                self.kc[i][:, :L, :] = dyn.key_cache[i][0].to(self.kc.dtype)
                self.vc[i][:, :L, :] = dyn.value_cache[i][0].to(self.vc.dtype)
            del dyn, out   # 预填充瞬态(KV 0.5GB + logits 0.27GB)提前释放, 让 empty_cache 能归还
            st = torch.cuda.memory_stats()
            print(f"[mem] after prefill: alloc={st.get('allocated_bytes.all.current', 0) >> 20}MB "
                  f"reserved={st.get('reserved_bytes.all.current', 0) >> 20}MB", flush=True)
            # 每个 job 重新捕获: 视觉塔的大分配会把旧图池的物理页挤到系统内存,
            # 复用旧图会导致 replay 逐步缺页 (430ms/步); 重捕获后池页常驻, 稳定 470+ tok/s
            if self.graph is not None:
                self.graph = None
            self.capture()
            self.tok_buf.copy_(first)
            self.pos_buf.fill_(L); self.cp_buf.fill_(L)
            # 注意: 路由专家 bf16 权重必须保留——预填充 (batch=1060) 每次都要走原 experts 循环,
            # 释放会导致后续 job 的预填充崩溃 (实测 size mismatch vec(0))
            torch.cuda.empty_cache()
            st = torch.cuda.memory_stats()
            print(f"[mem] after empty_cache: alloc={st.get('allocated_bytes.all.current', 0) >> 20}MB "
                  f"reserved={st.get('reserved_bytes.all.current', 0) >> 20}MB "
                  f"peak={st.get('reserved_bytes.all.peak', 0) >> 20}MB", flush=True)
            t_first = time.time()
            eos_id = self.tk.eos_token_id
            cancelled = False
            self.eos_buf.zero_()
            max_steps = min(max_new_tokens, self.max_len - L)
            for step in range(max_steps):
                self.graph.replay()
                self.ring_buf.narrow(0, step, 1).copy_(self._tok)
                if (step + 1) % 32 == 0:
                    set_state(tokens=step + 1)
                    if cancel_fn and cancel_fn():
                        cancelled = True
                        break
                if (step + 1) % 192 == 0 or step == max_steps - 1:
                    if self.eos_buf.item():
                        break
                    if on_progress:
                        ids_cpu = torch.cat([first.cpu().flatten(), self.ring_buf[:step + 1].cpu().flatten()])
                        text = self.tk.decode(ids_cpu, skip_special_tokens=False)
                        on_progress(step + 1, text, time.time() - t_first)
            n = step + 1
            ids_cpu = self.ring_buf[:n].cpu().flatten()
            eos_mask = ids_cpu == eos_id
            if bool(eos_mask.any()):
                ids_cpu = ids_cpu[:int(eos_mask.nonzero()[0].item())]
            ids_cpu = torch.cat([first.cpu().flatten(), ids_cpu])
            text = self.tk.decode(ids_cpu, skip_special_tokens=False)
            stop = "<\uff5cend\u2581of\u2581sentence\uff5c>"
            if text.endswith(stop): text = text[:-len(stop)]
            return text.strip(), time.time() - t_first, len(ids_cpu), ids_cpu, cancelled

def load_model():
    if MODEL["model"] is not None:
        return
    from transformers import AutoModel, AutoTokenizer
    from safetensors import safe_open
    from safetensors.torch import load_file
    set_state(stage="model")
    model_path = str(MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # bf16 meta-load: 修复 fp32 参数问题 (原 options 路径会把 bf16 权重上转到 fp32)
    options = {"low_cpu_mem_usage": True}
    weights = list(Path(model_path).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"state_dict": load_file(weights[0])}
    # sdpa 支持: 语言模型实际是 LlamaAttention, 远端模块注入 mha_sdpa 映射
    cls = get_class_from_dynamic_module("modeling_unlimitedsvg.UnlimitedSVGForCausalLM", model_path)
    mha_mod = None
    for k, v in list(sys.modules.items()):
        if k.endswith("modeling_deepseekv2"):
            mha_mod = v
            break
    mha_mod.ATTENTION_CLASSES["mha_sdpa"] = LlamaSdpaAttention
    cls._supports_sdpa = True
    _orig_prepare4d = mha_mod._prepare_4d_causal_attention_mask
    def _prepare4d_patch(attention_mask, input_shape, *a, **kw):
        if input_shape[-1] == 1:
            return None
        return _orig_prepare4d(attention_mask, input_shape, *a, **kw)
    mha_mod._prepare_4d_causal_attention_mask = _prepare4d_patch
    model = cls.from_pretrained(
        model_path, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
    ).eval().cuda()
    MODEL["model"] = model
    MODEL["tokenizer"] = tokenizer
    MODEL["orig_generate"] = model.generate
    # 视觉塔 fp32 → bf16 (fp32 权重占了 3.2GB, 是语言模型的全量; bf16 为 CLIP/SAM 标准部署精度)
    model.model.sam_model.to(torch.bfloat16)
    model.model.vision_model.to(torch.bfloat16)
    model.model.projector.to(torch.bfloat16)
    st = torch.cuda.memory_stats()
    print(f"[mem] after model.cuda(): alloc={st.get('allocated_bytes.all.current', 0) >> 20}MB "
          f"reserved={st.get('reserved_bytes.all.current', 0) >> 20}MB", flush=True)
    # 注: 不再预堆叠 bf16 专家权重 (省 2.4GB 显存); 回退路径走原 experts 循环
    set_state(model_loaded=True, stage="")
    # 层权重预处理: QKV 拼接 / 专家权重 fp8 量化(行缩放) / 路由 fp32
    def _q8_row(w):
        # w: (..., R, C) → fp8 (按 R 行缩放) + scale (..., R)
        s = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8).float() / 448.0
        q8 = (w.float() / s).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
        return q8, s.squeeze(-1).contiguous()

    mmod = model.model
    prep = []
    for layer in mmod.layers:
        d = {}
        attn = layer.self_attn
        d["qkv"] = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight],
                             dim=0).contiguous()
        d["o"] = attn.o_proj.weight
        d["n1"] = layer.input_layernorm.weight
        d["n2"] = layer.post_attention_layernorm.weight
        d["inv_freq"] = attn.rotary_emb.inv_freq
        mlp = layer.mlp
        if mlp.__class__.__name__ == "DeepseekV2MoE":
            d["moe"] = True
            d["gate32"] = mlp.gate.weight.float().contiguous()
            E = len(mlp.experts)
            d["gw8f"] = torch.stack([e.gate_proj.weight for e in mlp.experts]).contiguous()
            d["uw8f"] = torch.stack([e.up_proj.weight for e in mlp.experts]).contiguous()
            d["dw8f"] = torch.stack([e.down_proj.weight for e in mlp.experts]).contiguous()
            d["gws"] = torch.ones(E, 896, device="cuda")
            d["uws"] = torch.ones(E, 896, device="cuda")
            d["dws"] = torch.ones(E, 1280, device="cuda")
            se = mlp.shared_experts      # 单个 1792 宽 MLP → 拆 2 个 896 虚拟专家
            d["swg8f"] = se.gate_proj.weight.view(2, 896, 1280).contiguous()
            d["swu8f"] = se.up_proj.weight.view(2, 896, 1280).contiguous()
            d["swd8f"] = se.down_proj.weight.view(1280, 2, 896).permute(1, 0, 2).contiguous()
            d["swgs"] = torch.ones(2, 896, device="cuda")
            d["swus"] = torch.ones(2, 896, device="cuda")
            d["swds"] = torch.ones(2, 1280, device="cuda")
        else:
            d["moe"] = False
            d["gate_p"], d["up_p"], d["down_p"] = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        prep.append(d)
    prep[0]["final_n"] = mmod.norm.weight
    st = torch.cuda.memory_stats()
    print(f"[mem] after prep: alloc={st.get('allocated_bytes.all.current', 0) >> 20}MB "
          f"reserved={st.get('reserved_bytes.all.current', 0) >> 20}MB", flush=True)
    # CUDA Graph 解码引擎
    try:
        eng = GraphEngine(model, tokenizer, prep)
        eng.capture()
        ENGINE["engine"] = eng
        ENGINE["ok"] = True
        print("CUDA Graph engine ready", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        ENGINE["engine"] = None
        ENGINE["ok"] = False
        print("CUDA Graph engine unavailable, using eager fallback", flush=True)

class CountStreamer(BaseStreamer):
    """轻量流式: 仅逐 token 计数, 每 16 token 批量解码一次(解码开销降低 ~60%)"""
    def __init__(self, tokenizer, every=16):
        self.tk = tokenizer
        self.count = 0
        self.ids = []
        self.text = ""
        self.t_first = None
        self.every = every

    def put(self, value):
        self.count += value.numel()
        self.ids.append(value.reshape(-1))
        now = time.time()
        if self.t_first is None:
            self.t_first = now
            set_state(encode_sec=round(now - ST.get("_gen_t0", now), 2), stage="decode", decode_t0=now)
        if self.count % self.every == 0:
            text = self.tk.decode(torch.cat(self.ids, dim=0), skip_special_tokens=False)
            with LOCK:
                ST["tail"] = text[-1200:]
                ST["svg_closed"] = "</svg>" in text
                ST["path_count"] = len(re.findall(r"<path[\s>]", text))
                ST["text_count"] = len(re.findall(r"<text[\s>]", text))
        with LOCK:
            ST["tokens"] = self.count

    def end(self):
        text = self.tk.decode(torch.cat(self.ids, dim=0), skip_special_tokens=False)
        with LOCK:
            ST["tail"] = text[-1200:]
            ST["svg_closed"] = "</svg>" in text
            ST["path_count"] = len(re.findall(r"<path[\s>]", text))
            ST["text_count"] = len(re.findall(r"<text[\s>]", text))
        with LOCK:
            ST["tokens"] = self.count

class CancelCriteria:
    def __call__(self, input_ids, scores, **kw):
        return bool(ST.get("cancel"))

def _repair_tags(svg):
    """标签栈修复: 丢弃不匹配的闭合标签, 末尾补齐未闭合标签"""
    out, stack, pos = [], [], 0
    for m in re.finditer(r"<[^>]+>", svg):
        out.append(svg[pos:m.start()])
        tag = m.group(0)
        pos = m.end()
        nm = re.match(r"</?\s*([\w:.-]+)", tag)
        name = nm.group(1) if nm else None
        if tag.startswith("</"):
            if name and stack and stack[-1] == name:
                stack.pop()
                out.append(tag)
            elif name and name in stack:
                while stack and stack[-1] != name:
                    stack.pop()
                stack.pop()
                out.append(tag)
            # 否则丢弃孤儿闭合标签
        elif tag.rstrip().endswith("/>") or tag.startswith("<?"):
            out.append(tag)
        else:
            if name:
                stack.append(name)
            out.append(tag)
    out.append(svg[pos:])
    for name in reversed(stack):
        out.append("</%s>" % name)
    return "".join(out)


def _dedupe_attrs(svg):
    """清洗模型偶发的 invalid XML: 属性内混入 <!-- 时截断闭合, 剥离注释碎块与特殊 token 残留"""
    svg = re.sub(r'=\s*"([^"]*)<!--[^>]*>', '="\\1"/>', svg)   # 属性值里混进 <!-- → 补引号闭合标签
    svg = re.sub(r"<!--\s*[^>]*>", " ", svg)      # 其余 <!-- 碎片
    svg = re.sub(r"<\|[^|]*\|>", "", svg)          # 特殊 token 残留
    def fix_tag(m):
        tag = m.group(0)
        name_end = re.match(r"<[a-zA-Z][\w:.-]*", tag)
        head = name_end.group(0)
        seen, out = set(), [head]
        for am in re.finditer(r'([\w:.-]+)\s*=\s*("[^"]*"|\'[^\']*\')', tag[len(head):]):
            nm = am.group(1)
            if nm not in seen:
                seen.add(nm)
                out.append(am.group(0))
        return " ".join(out) + ("/>" if tag.rstrip().endswith("/>") else ">")
    return re.sub(r"<[a-zA-Z][^>]*>", fix_tag, svg)


def _salvage_parse(svg):
    """逐标签裁剪直到可解析: 删除解析报错行的标签, 末尾用标签栈补齐, 保留合法内容"""
    lines = svg.split("\n")
    cur = svg
    for _ in range(max(32, len(lines))):
        try:
            ElementTree.fromstring(cur)
            return cur, True
        except Exception as e:
            mm = re.search(r"line (\d+)", str(e))
            if not mm:
                break
            n = int(mm.group(1))
            if n < 1 or n > len(lines):
                break
            if n - 1 == 0:
                break                     # 保留 <svg> 开标签行
            del lines[n - 1]
            cur = "\n".join(lines)
    fixed = _repair_tags(cur)             # 补齐未闭合标签
    try:
        ElementTree.fromstring(fixed)
        return fixed, True
    except Exception:
        return cur, False


_PATH_D_OK = re.compile(r"^[MmLlHhVvCcSsQqTtAaZz0-9.,\s\-eE+]*$")


def _clean_paths(svg):
    """剔除 d 路径语法非法的 <path> 标签 (模型偶发输出不可渲染的路径)"""
    def chk(m):
        tag = m.group(0)
        d = re.search(r'd="([^"]*)"', tag)
        if d and not _PATH_D_OK.match(d.group(1)):
            return ""
        return tag
    return re.sub(r"<path\b[^>]*>", chk, svg)


def _merge_tiles(texts, grid=2, tile=1024, total=2048):
    """分片 SVG 合成: 每片坐标平移到所属象限, id 加前缀防串"""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">'
             % (total, total, total, total)]
    for k, ts in enumerate(texts):
        if not ts:
            continue
        body = re.sub(r"^\s*<svg[^>]*>", "", ts)
        body = re.sub(r"</svg>\s*$", "", body)
        body = re.sub(r"</?svg\b[^>]*>", "", body)   # 剥掉片内嵌套的 svg 标签 (防合并后闭合错位)
        pfx = "t%d_" % k
        body = re.sub(r'id="([^"]+)"', lambda m: 'id="%s%s"' % (pfx, m.group(1)), body)
        body = re.sub(r'url\(#([^)]+)\)', lambda m: 'url(#%s%s)' % (pfx, m.group(1)), body)
        body = re.sub(r'href="#([^"]+)"', lambda m: 'href="#%s%s"' % (pfx, m.group(1)), body)
        i, j = divmod(k, grid)        # i=行(y), j=列(x)
        parts.append('<g transform="translate(%d,%d)">%s</g>' % (j * tile, i * tile, body))
    parts.append("</svg>")
    return "".join(parts)


def run_job(job_id, src_path, temp=0.0, mode="whole"):
    global JOB_DIR
    job_dir = UPLOADS / job_id
    job_dir.mkdir(exist_ok=True)
    JOB_DIR = job_dir
    try:
        import torch
        from PIL import Image, ImageOps
        t0 = time.time()
        set_state(status="running", stage="model", error="", cancelled=False,
                  tokens=0, tps_now=0, tps_avg=0, decode_sec=0, encode_sec=0,
                  preprocess_sec=0, model_load_sec=0, total_sec=0, svg_closed=False,
                  path_count=0, text_count=0, tail="", job_id=job_id, cancel=False, note="",
                  input_ready=False, decode_t0=0, _decode_end=0, _tps_t0=0,
                  _tps_last=0, _engine_cancelled=False)

        load_model()
        t_load = time.time()
        set_state(model_load_sec=round(t_load - t0, 2))
        model, tokenizer = MODEL["model"], MODEL["tokenizer"]

        def flatten_alpha(image):
            if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
                return image.convert("RGB")
            rgba = image.convert("RGBA")
            white = Image.new("RGB", rgba.size, (255, 255, 255))
            white.paste(rgba, mask=rgba.getchannel("A"))
            return white

        prepared = job_dir / "input.png"
        with Image.open(src_path) as image:
            ImageOps.pad(
                flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
                method=Image.Resampling.BICUBIC, color=(127, 127, 127),
            ).save(prepared)
        t_pre = time.time()
        set_state(preprocess_sec=round(t_pre - t_load, 2), input_ready=True, input_stamp=int(t0),
                  _pre_end=t_pre)

        if mode == "official" and MODEL["model"] is not None:
            # 质量优先: 官方 eager 路径 (sdpa/eager 原生注意力, 数值与官方一致, 较慢)
            model = MODEL["model"]
            PARTIAL["text"] = ""; PARTIAL["closed"] = False

            def _off_progress(n, text, dt):
                with LOCK:
                    ST["tokens"] = n
                    ST["tail"] = text[-1200:]
                    ST["svg_closed"] = "</svg>" in text
                    ST["path_count"] = len(re.findall(r"<path[\s>]", text))
                    PARTIAL["text"] = text
                    PARTIAL["closed"] = "</svg>" in text
                    if not ST.get("encode_sec"):
                        ST["encode_sec"] = round(time.time() - ST.get("_pre_end", time.time()), 2)
                        ST["stage"] = "decode"

            streamer = CountStreamer(tokenizer)

            def official_generate(*args, **kwargs):
                kwargs.pop("temperature", None)
                kwargs.update(max_new_tokens=30000, do_sample=False, no_repeat_ngram_size=0,
                              repetition_penalty=1, streamer=streamer,
                              stopping_criteria=[CancelCriteria()])
                set_state(stage="encode")
                return MODEL["orig_generate"](*args, **kwargs)

            model.generate = official_generate
            try:
                with torch.inference_mode():
                    raw = model.infer(
                        tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                        output_path=str(job_dir), base_size=2048, image_size=2048,
                        crop_mode=False, eval_mode=True,
                    )
            finally:
                model.generate = MODEL["orig_generate"]
            set_state(stage="post", _decode_end=time.time())
        elif mode == "tiles" and ENGINE["ok"]:
            # 分片模式: 2×2 象限逐片生成, 再拼合 (每片生成更短, 退化风险更低, 细节相对更足)
            eng = ENGINE["engine"]
            model = MODEL["model"]
            PARTIAL["text"] = ""; PARTIAL["closed"] = False
            tile_texts = []
            for tk in range(4):
                x, y = (tk % 2) * 1024, (tk // 2) * 1024
                t_img = job_dir / ("tile_%d.png" % tk)
                with Image.open(prepared) as pim:
                    pim.crop((x, y, x + 1024, y + 1024)).save(t_img)
                set_state(stage="encode", tile=tk + 1, tiles=4,
                          encode_sec=round(time.time() - t_pre, 2), tokens=0,
                          svg_closed=False, path_count=0)
                def _tile_progress(n, text, dt, _tk=tk):
                    with LOCK:
                        ST["tokens"] = n
                        ST["tail"] = ("分片 %d/4: " % (_tk + 1)) + text[-1000:]
                        ST["svg_closed"] = "</svg>" in text
                        ST["path_count"] = len(re.findall(r"<path[\s>]", text))
                        PARTIAL["text"] = text
                        PARTIAL["closed"] = "</svg>" in text
                        if n > 6000 and "</svg>" not in text:
                            ST["cancel"] = True   # 该分片退化, 提前止损触发重试
                def _tile_gen(*args, **kwargs):
                    input_ids = kwargs.get("input_ids") or args[0]
                    text, dec_s, ntok, gen_ids, cancelled = eng.generate(
                        input_ids, kwargs.get("images"), kwargs.get("images_seq_mask"),
                        kwargs.get("images_spatial_crop"),
                        on_progress=_tile_progress, cancel_fn=lambda: bool(ST.get("cancel")),
                        temp=temp)
                    return torch.cat([input_ids, gen_ids.view(1, -1).to(input_ids.device)], dim=1)
                best, best_score = "", -1
                for attempt in range(5 if temp > 0 else 1):
                    set_state(cancel=False)
                    model.generate = _tile_gen
                    try:
                        with torch.inference_mode():
                            raw_k = model.infer(
                                tokenizer, prompt="<image> SVG:", image_file=str(t_img),
                                output_path=str(job_dir), base_size=2048, image_size=2048,
                                crop_mode=False, eval_mode=True)
                    finally:
                        model.generate = MODEL["orig_generate"]
                    mm = re.search(r"<svg\b.*?</svg>", raw_k or "", re.DOTALL)
                    if mm is None:
                        cut = (raw_k or "").rfind(">")
                        raw_k = (raw_k or "")[:cut + 1] + "\n</svg>" if cut > 0 else ""
                        mm = re.search(r"<svg\b.*?</svg>", raw_k, re.DOTALL)
                    if mm:
                        cand, ok = _salvage_parse(_clean_paths(_repair_tags(_dedupe_attrs(mm.group()))))
                        npth = len(re.findall(r"<path[\s>]", cand))
                        nfill = len(re.findall(r'<path[^>]*fill="(?!none)[^"]*"', cand))
                        if ok and npth >= 8 and nfill >= 4:
                            best, best_score = cand, npth + nfill * 2
                            break              # 该分片健康(有路径且有填充色块), 通过
                        if ok and npth + nfill * 2 > best_score:
                            best, best_score = cand, npth + nfill * 2   # 保底: 保留最健康的一次
                tile_texts.append(best)
            raw = _merge_tiles(tile_texts)
            set_state(stage="post", _decode_end=time.time(), cancel=False)
        elif ENGINE["ok"]:
            # CUDA Graph 引擎路径
            eng = ENGINE["engine"]
            PARTIAL["text"] = ""; PARTIAL["closed"] = False
            def on_progress(n, text, dt):
                on_progress._t0_done = getattr(on_progress, "_t0_done", False)
                with LOCK:
                    ST["tokens"] = n
                    ST["tail"] = text[-1200:]
                    ST["svg_closed"] = "</svg>" in text
                    ST["path_count"] = len(re.findall(r"<path[\s>]", text))
                    ST["text_count"] = len(re.findall(r"<text[\s>]", text))
                    PARTIAL["text"] = text
                    PARTIAL["closed"] = "</svg>" in text
                    if not on_progress._t0_done:
                        ST["decode_t0"] = time.time() - dt
                        ST["stage"] = "decode"
                        on_progress._t0_done = True
                    if not ST.get("encode_sec"):
                        ST["encode_sec"] = round(time.time() - ST.get("_pre_end", time.time()), 2)

            def patched_generate(*args, **kwargs):
                input_ids = kwargs.get("input_ids") or args[0]
                text, dec_s, ntok, gen_ids, cancelled = eng.generate(
                    input_ids, kwargs.get("images"), kwargs.get("images_seq_mask"),
                    kwargs.get("images_spatial_crop"),
                    on_progress=on_progress, cancel_fn=lambda: bool(ST.get("cancel")),
                    temp=temp)
                set_state(_decode_end=time.time(), _engine_cancelled=cancelled,
                          stage="post")
                return torch.cat([input_ids, gen_ids.view(1, -1).to(input_ids.device)], dim=1)
            model.generate = patched_generate
            try:
                raw = model.infer(
                    tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                    output_path=str(job_dir), base_size=2048, image_size=2048,
                    crop_mode=False, eval_mode=True,
                )
            finally:
                model.generate = MODEL["orig_generate"]
            # 退化检测: 特殊 token 循环(如 "2,2,2" / <|begin|> 重复) → 自动切官方路径重试
            _m0 = re.search(r"<svg\b.*?</svg>", raw or "", re.DOTALL)
            _svg_paths = len(re.findall(r"<path[\s>]", _m0.group())) if _m0 else 0
            degenerate = (len(re.findall(r"<[\uff5c|][^>]*[\uff5c|]>", raw or "")) > 3
                          or (raw or "").count("</s>") > 3
                          or (raw or "").count("<s>") > 3
                          or (len(raw or "") > 2000 and _svg_paths < 3))
            if degenerate:
                set_state(status="running", stage="encode", note="引擎输出退化, 已切换官方路径重试(较慢, 约 5 分钟), 请耐心等待")
                print("[engine] degenerate output detected, retrying via official eager path", flush=True)
                streamer = CountStreamer(tokenizer)

                def retry_generate(*args, **kwargs):
                    kwargs.pop("temperature", None)
                    kwargs.update(max_new_tokens=30000, do_sample=False, no_repeat_ngram_size=0,
                                  repetition_penalty=1, streamer=streamer,
                                  stopping_criteria=[CancelCriteria()])
                    set_state(stage="encode")
                    return MODEL["orig_generate"](*args, **kwargs)

                model.generate = retry_generate
                try:
                    with torch.inference_mode():
                        raw = model.infer(
                            tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                            output_path=str(job_dir), base_size=2048, image_size=2048,
                            crop_mode=False, eval_mode=True,
                        )
                finally:
                    model.generate = MODEL["orig_generate"]
        else:
            # eager 回退路径 (原 generate + 轻量流式)
            streamer = CountStreamer(tokenizer)
            orig_generate = MODEL["orig_generate"]

            def patched_generate(*args, **kwargs):
                kwargs.pop("temperature", None)
                kwargs.update(max_new_tokens=30000, do_sample=False, no_repeat_ngram_size=0,
                              repetition_penalty=1, streamer=streamer,
                              stopping_criteria=[CancelCriteria()])
                set_state(stage="encode", _gen_t0=time.time())
                return orig_generate(*args, **kwargs)

            model.generate = patched_generate
            try:
                with torch.inference_mode():
                    raw = model.infer(
                        tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                        output_path=str(job_dir), base_size=2048, image_size=2048,
                        crop_mode=False, eval_mode=True,
                    )
            finally:
                model.generate = orig_generate

        t1 = time.time()
        set_state(stage="post", _decode_end=t1)
        raw = re.sub(r"<\|[^|]*\|>", "", raw or "")   # 清洗模型偶发泄漏的特殊 token
        m = re.search(r"<svg\b.*?</svg>", raw or "", re.DOTALL)
        truncated = False
        if m is None and raw and "<svg" in raw:
            # 生成达到 token 上限被截断: 截到最后一个完整元素, 补 </svg> 闭合
            cut = raw.rfind(">")
            if cut > 0:
                raw = raw[: cut + 1] + "\n</svg>"
                truncated = True
        m = re.search(r"<svg\b.*?</svg>", raw or "", re.DOTALL)
        if m is None:
            (RESULTS / "current.txt").write_text(raw or "", encoding="utf-8")
            raise RuntimeError("SVG 不完整,已保存原始输出 current.txt")
        svg = m.group()
        parse_warn = None
        try:
            ElementTree.fromstring(svg)
        except Exception as pe:
            # 模型偶发输出轻微不合法: 清洗 + 逐行裁掉坏标签, 保证浏览器完整渲染
            fixed, _ok = _salvage_parse(_repair_tags(_dedupe_attrs(svg)))
            try:
                ElementTree.fromstring(fixed)
                svg = fixed
            except Exception:
                parse_warn = str(pe)
                (RESULTS / "current.txt").write_text(raw or "", encoding="utf-8")
        out = RESULTS / "current.svg"
        out.write_text(svg, encoding="utf-8")
        set_state(svg_closed=True,
                  path_count=len(re.findall(r"<path[\s>]", svg)),
                  text_count=len(re.findall(r"<text[\s>]", svg)),
                  truncated=truncated, parse_warning=parse_warn)
        cancelled = bool(ST.get("cancel")) or bool(ST.get("_engine_cancelled"))
        set_state(stage="done", total_sec=round(time.time() - t0, 2),
                  status="cancelled" if cancelled else "done")
    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            torch.cuda.empty_cache()   # OOM/失败后归还保留显存, 否则进程会握着 20+GB 不放
        except Exception:
            pass
        set_state(status="error", error=str(e), stage="error", total_sec=round(time.time() - t0, 2))

def snapshot():
    with LOCK:
        d = dict(ST)
    d.update(gpu_util=GPU["util"], vram_used=GPU["memUsed"], vram_total=GPU["memTotal"])
    # 速度计算
    now = time.time()
    tokens = d["tokens"]
    if d["status"] in ("running", "post") and d.get("decode_t0"):
        dt = now - ST.get("_tps_t0", 0)
        if dt >= 0.6:
            v = round(max(0, tokens - ST.get("_tps_last", 0)) / dt, 1)
            with LOCK:
                ST["tps_now"] = v
                ST["_tps_t0"] = now; ST["_tps_last"] = tokens
        d["tps_now"] = ST.get("tps_now", 0)
        dt_all = now - ST.get("decode_t0", now)
        d["tps_avg"] = round(tokens / max(dt_all, 0.001), 1)
        d["decode_sec"] = round(now - ST.get("decode_t0", now), 2)
    elif d["status"] in ("done", "cancelled"):
        dt_all = ST.get("_decode_end", 0) - ST.get("decode_t0", 0)
        if dt_all > 0:
            d["tps_avg"] = round(d["tokens"] / dt_all, 1)
            d["decode_sec"] = round(dt_all, 2)
    return d

# 记录解码结束时间
_orig_run_job = run_job
# ---------------- HTTP ----------------
CT = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
      ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png",
      ".jpg": "image/jpeg", ".ico": "image/x-icon", ".json": "application/json"}

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _file(self, path):
        p = Path(path)
        if not p.is_file():
            self._json({"error": "not found"}, 404)
            return
        ext = p.suffix.lower()
        body = p.read_bytes()
        self._send(200, body, CT.get(ext, "application/octet-stream"))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/events":
            self.connection.settimeout(5)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    data = json.dumps(snapshot(), ensure_ascii=False).encode("utf-8")
                    self.wfile.write(b"data: " + data + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.3)
            except Exception:
                pass
            return
        if path == "/api/model":
            return self._json({"name": "baidu/Unlimited-SVG", "dtype": "bf16",
                               "base": 2048, "vision_tokens": 1024,
                               "max_new_tokens": 30000, "loaded": ST["model_loaded"]})
        if path == "/api/partial":
            return self._json({"text": PARTIAL.get("text") or "", "closed": PARTIAL.get("closed", False)})
        if path == "/api/input":
            p = UPLOADS / (ST.get("job_id") or "x") / "input.png"
            return self._file(p)
        if path == "/api/result":
            return self._file(RESULTS / "current.svg")
        if path == "/api/result-text":
            return self._file(RESULTS / "current.svg")
        if path == "/api/result-meta":
            p = RESULTS / "current.svg"
            if not p.is_file():
                return self._json({"ready": False})
            svg = p.read_text(encoding="utf-8")
            return self._json({"ready": True, "kb": round(len(svg.encode()) / 1024, 1),
                               "path_count": len(re.findall(r"<path[\s>]", svg)),
                               "g_count": len(re.findall(r"<g[\s>]", svg)),
                               "text_count": len(re.findall(r"<text[\s>]", svg)),
                               "svg": svg})
        if path == "/" or not Path(DIST / path.lstrip("/")).is_file():
            return self._file(DIST / "index.html")
        return self._file(DIST / path.lstrip("/"))

    def do_POST(self):
        global JOB_DIR
        path = self.path.split("?")[0]
        if path == "/api/cancel":
            set_state(cancel=True)
            return self._json({"ok": True})
        if path == "/api/upload":
            if ST["status"] in ("running", "post"):
                return self._json({"ok": False, "error": "已有任务在运行,请等待或取消"}, 409)
            if MODEL["model"] is None and ST.get("_loading"):
                return self._json({"ok": False, "error": "模型正在加载"}, 409)
            ctype = self.headers.get("Content-Type", "")
            m = re.search(r"boundary=([^;]+)", ctype)
            if not m:
                return self._json({"ok": False, "error": "bad multipart"}, 400)
            boundary = m.group(1).encode()
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            name = "image.png"
            content = None
            job_temp = 0.0
            job_mode = "whole"
            for part in body.split(b"--" + boundary):
                head, _, payload = part.partition(b"\r\n\r\n")
                if b"filename=" in head:
                    continue
                nm = re.search(rb'name="([^"]+)"', head)
                if not nm:
                    continue
                val = payload.strip().split(b"\r\n")[0].decode("utf-8", "ignore")
                if nm.group(1) == b"temp":
                    try:
                        job_temp = float(val)
                    except Exception:
                        job_temp = 0.0
                elif nm.group(1) == b"mode" and val in ("whole", "tiles", "official"):
                    job_mode = val
            for part in body.split(b"--" + boundary):
                if b"filename=" in part and b"\r\n\r\n" in part:
                    head, _, payload = part.partition(b"\r\n\r\n")
                    fn = re.search(rb'filename="([^"]+)"', head)
                    if fn:
                        name = fn.group(1).decode("utf-8", "ignore") or "image.png"
                    content = payload.rstrip(b"\r\n")
                    break
            if content is None:
                return self._json({"ok": False, "error": "未找到文件"}, 400)
            job_id = uuid.uuid4().hex[:12]
            src = UPLOADS / f"src_{job_id}_{name}"
            src.write_bytes(content)
            JOB_DIR = UPLOADS / job_id
            threading.Thread(target=run_job, args=(job_id, src, job_temp, job_mode), daemon=True).start()
            return self._json({"ok": True, "job": job_id, "temp": job_temp, "mode": job_mode})
        self._json({"error": "not found"}, 404)

if __name__ == "__main__":
    print(f"Unlimited SVG 工作台后端: http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
