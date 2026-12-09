"""Run Qwen4-35B-A3B (FP8 checkpoint) on a small GPU by streaming one decoder layer at a time.

Why: transformers dequantizes FP8 to bf16 on GPUs below compute capability 8.9 (61 GiB of experts, too big for
12 GB VRAM + 60 GB RAM). Here the experts stay FP8 on disk/page cache and each decoder layer is dequantized to bf16
on the GPU just before it runs and freed right after. Exposes a normal Qwen4MoeForCausalLM, so kvs_eval's hooks work.

  m = load_streaming(path)       # resident: embeddings, lm_head, mixer, ngram table (FP8, CPU); layers materialize on use
"""
import json
import math
import os

import torch
from safetensors import safe_open

CK = "model.language_model."


class Ckpt:
    def __init__(self, path):
        self.path = path
        self.idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.h = {}

    def get(self, key):
        f = self.idx[key]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(self.path, f), framework="pt", device="cpu")
        return self.h[f].get_tensor(key)


def deq(w, sc, dev, dtype=torch.bfloat16):
    w = w.to(dev).float()
    sc = sc.to(dev)
    o, i = w.shape
    b = 128
    return (w.view(o // b, b, i // b, b) * sc[:, None, :, None]).reshape(o, i).to(dtype)


class FP8Gather(torch.nn.Module):
    """Stands in for the 19 GiB n-gram nn.Embedding: FP8 shards kept in CPU RAM, rows gathered on demand."""

    def __init__(self, ck, prefix, shards, rows, dim, dtype=torch.bfloat16):
        super().__init__()
        self.rows, self.dim, self.dtype = rows, dim, dtype
        self.scale = float(ck.get(prefix + ".weight_scale").float().reshape(-1)[0])  # per-tensor FP8 scale
        self.shards = [ck.get(f"{prefix}.shard_{i}.weight").view(torch.uint8) for i in range(shards)]
        self.weight = torch.empty(0)  # only so `.weight.device` reads cpu

    def forward(self, ids):
        flat = ids.reshape(-1)
        out = torch.empty(flat.shape[0], self.dim, dtype=self.dtype)
        sh = flat // self.rows
        for s in torch.unique(sh).tolist():
            m = sh == s
            r = (flat[m] - s * self.rows)
            out[m] = (self.shards[s][r].view(torch.float8_e4m3fn).float() * self.scale).to(self.dtype)
        return out.reshape(*ids.shape, self.dim)


def load_streaming(path, device="cuda", dtype=torch.bfloat16, ngram=True):
    from transformers import AutoConfig, AutoModelForCausalLM
    ck = Ckpt(path)
    tc = AutoConfig.from_pretrained(path).text_config
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(tc, dtype=dtype)
    torch.set_default_dtype(old)
    m.eval()
    dev = torch.device(device)

    def fetch(key):
        t = ck.get(key)
        if t.dtype == torch.float8_e4m3fn:
            return deq(t, ck.get(key.replace(".weight", ".weight_scale_inv")), dev, dtype)
        return t.to(dev, dtype) if t.is_floating_point() else t.to(dev)

    # resident parts
    inner = m.model
    if dtype != torch.bfloat16:  # checkpoint is bf16: keep the two big tables in bf16 (lossless), widen the embedding output
        inner.embed_tokens.to(torch.bfloat16)
        m.lm_head.to(torch.bfloat16)
    inner.embed_tokens.to_empty(device="cpu")  # 1 GiB table stays in RAM; ids go over, vectors come back
    inner.embed_tokens.weight.data.copy_(ck.get(f"{CK}embed_tokens.weight"))
    inner.embed_tokens.register_forward_pre_hook(lambda mod, a: (a[0].cpu(),))
    inner.embed_tokens.register_forward_hook(lambda mod, a, out: out.to(dev, dtype))
    mixer = inner.hyper_connection_mixer
    mixer.to_empty(device=dev)
    for n, p in mixer.named_parameters():
        p.data.copy_(fetch(f"{CK}hyper_connection_mixer.{n}"))  # copy_ casts to the parameter dtype
    m.lm_head.to_empty(device=dev)
    m.lm_head.weight.data.copy_(fetch("lm_head.weight"))
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
    inner.rotary_emb = mq.Qwen4MoeTextRotaryEmbedding(config=tc).to(dev)

    for L, layer in enumerate(inner.layers):
        if layer.ple is not None and ngram:
            emb = layer.ple.ple_embedding
            pre = f"{CK}layers.{L}.ple.ple_embedding.ngram_embedding"
            rows = ck.get(f"{pre}.shard_0.weight").shape[0]
            emb.ngram_embedding = FP8Gather(ck, pre, 128, rows, emb.ngram_embedding.embedding_dim, dtype)

        def pre_hook(mod, args, kwargs, L=L):
            mod.to_empty(device=dev)
            base = f"{CK}layers.{L}."
            ex = mod.mlp.experts
            for n, p in mod.named_parameters():
                if ".experts." in "." + n or "ngram_embedding" in n:
                    continue
                p.data.copy_(fetch(base + n))
            I = ex.intermediate_dim
            for e in range(ex.num_experts):
                pe = f"{base}mlp.experts.{e}."
                ex.gate_up_proj.data[e, :I] = fetch(pe + "gate_proj.weight")
                ex.gate_up_proj.data[e, I:] = fetch(pe + "up_proj.weight")
                ex.down_proj.data[e] = fetch(pe + "down_proj.weight")
            if mod.ple is not None:
                pl = mod.ple.ple_embedding
                pl.layer_multipliers = ck.get(f"{base}ple.ple_embedding.layer_multipliers").to(dev)
                pl.ngram_heads_vocab_sizes = torch.tensor(pl.head_vocab_sizes, dtype=torch.long, device=dev)
                pl.ngram_heads_offsets = torch.tensor(pl.head_offsets, dtype=torch.long, device=dev)
            return None

        def post_hook(mod, args, kwargs, out):
            mod.to("meta")
            return None

        ex0 = layer.mlp.experts

        def chunked(h, idx, w, _f=ex0.forward, n=4096):  # long inputs: bound the [tokens, top_k, hidden] intermediate
            return torch.cat([_f(h[i:i + n], idx[i:i + n], w[i:i + n]) for i in range(0, h.shape[0], n)])

        ex0.forward = chunked
        layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
        layer.register_forward_hook(post_hook, with_kwargs=True)
    return m


def _overlap(a, b):
    """Mean share of the reference token selection b that selection a also contains (-1 entries are padding)."""
    T = int(max(a.max(), b.max())) + 1
    m = []
    for x in (a, b):
        x = x.long()
        z = torch.zeros(*x.shape[:-1], T + 1, dtype=torch.bool, device=x.device)
        z.scatter_(-1, torch.where(x < 0, T, x), True)
        m.append(z[..., :T])
    return float((m[0] & m[1]).sum() / m[1].sum().clamp_min(1))


class FreezeSelection:
    """Make Qwen4's sparse-attention indexer reuse the token selection of the reference pass.

    mode "record": run normally and remember each layer's selection. mode "replay": return the remembered one.
    Without this, any change to K/V shifts hidden states slightly, flips borderline tokens in the top-2048 selection
    and the resulting KL is dominated by those flips instead of by the cache format.
    """

    def __init__(self, model, routing=False, selection=True, idx_fn=None):
        """selection=False keeps the indexer live; idx_fn then fake-quantizes its compressed key cache in replay mode."""
        self.mode, self.store, self.rstore = "off", {}, {}
        self.selection, self.idx_fn, self.overlap = selection, idx_fn, []
        from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
        for L, layer in enumerate(model.model.layers):
            if routing:
                gate = layer.mlp.gate
                gorig = gate.forward

                def gfwd(h, _o=gorig, _g=gate, _L=L):
                    if self.mode == "replay":
                        flat = h.reshape(-1, _g.hidden_dim)
                        logits = torch.nn.functional.linear(flat, _g.weight)
                        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
                        idx = self.rstore[_L]
                        vals = probs.gather(-1, idx)
                        if _g.norm_topk_prob:
                            vals = vals / vals.sum(dim=-1, keepdim=True)
                        return logits, vals.to(logits.dtype), idx
                    out = _o(h)
                    if self.mode == "record":
                        self.rstore[_L] = out[2]
                    return out

                gate.forward = gfwd
            if getattr(layer, "self_attn", None) is None:
                continue
            idx = layer.self_attn.indexer
            orig = idx.forward

            def fwd(*a, _o=orig, _i=idx, **k):
                if self.mode == "replay" and self.selection:
                    return self.store[_i.layer_idx]
                base = mq.apply_rotary_pos_emb
                if self.mode == "replay" and self.idx_fn is not None:
                    # the compressed key is the only [B, groups, 1, D] tensor rotated inside the indexer
                    mq.apply_rotary_pos_emb = lambda x, *aa, **kk: (
                        lambda y: self.idx_fn(y) if y.dim() == 4 and y.shape[2] == 1 else y)(base(x, *aa, **kk))
                try:
                    out = _o(*a, **k)
                finally:
                    mq.apply_rotary_pos_emb = base
                if self.mode == "record":
                    self.store[_i.layer_idx] = out
                elif self.mode == "replay":
                    self.overlap.append(_overlap(out, self.store[_i.layer_idx]))
                return out

            idx.forward = fwd

    def set(self, mode):
        self.mode = mode
