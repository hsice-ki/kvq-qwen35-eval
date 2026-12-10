"""Free-running greedy generation under cache formats vs bf16.

For each prompt (random 512-token slice of --text) generate --new tokens greedily with the
cache formats applied to every stored K/V (incremental decode, HF generate), and compare to
the unquantized generation: share of prompts identical for the first 64/128/new tokens and the
mean position of the first different token.

  python kvs_gen.py --model M --text moby.txt --configs "none+nvfp4/fp8,none+..." --report gen.md
Do not use the s4* (sink) formats here: they assume one full-sequence forward.
"""
import argparse
import random
import time

import torch

import kvs_eval as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--prompts", type=int, default=30)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--new", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", default="gen.md")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = E.load_model(a.model, torch.bfloat16, "cuda")
    ids = tok(open(a.text, encoding="utf-8", errors="ignore").read(), add_special_tokens=False).input_ids
    import kvq_eval
    fmts = {"none": lambda x: x}
    fmts.update(kvq_eval.FORMATS)
    kv = E.KVShare(model, fmts)
    cfgs = [E.parse_config(c.strip(), kv.n) for c in a.configs.split(",")]
    rng = random.Random(a.seed)
    starts = [rng.randint(0, len(ids) - a.prompt_len - 1) for _ in range(a.prompts)]

    def gen(cfg, s):
        kv.set(cfg)
        x = torch.tensor([ids[s:s + a.prompt_len]], device="cuda")
        with torch.no_grad():
            out = model.generate(x, max_new_tokens=a.new, min_new_tokens=a.new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return out[0, a.prompt_len:].tolist()

    t0 = time.time()
    ref = [gen(E.parse_config("none", kv.n), s) for s in starts]
    print(f"reference done ({time.time() - t0:.0f}s)", flush=True)
    marks = [m for m in (64, 128, a.new) if m <= a.new]
    rows = []
    for cfg in cfgs:
        first, same = [], {m: 0 for m in marks}
        for s, r in zip(starts, ref):
            g = gen(cfg, s)
            d = next((i for i, (x, y) in enumerate(zip(r, g)) if x != y), a.new)
            first.append(d)
            for m in marks:
                same[m] += int(d >= m)
        rows.append((cfg["label"], same, sum(first) / len(first)))
        print(rows[-1], f"({time.time() - t0:.0f}s)", flush=True)
    out = ["| config | " + " | ".join(f"identical {m}" for m in marks) + " | mean first divergence |",
           "|---|" + "---|" * (len(marks) + 1)]
    for lab, same, f in rows:
        out.append(f"| {lab} | " + " | ".join(f"{same[m]}/{a.prompts}" for m in marks) + f" | {f:.0f} |")
    open(a.report, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
