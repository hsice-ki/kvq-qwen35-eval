"""Passkey retrieval under cache formats (teacher-forced).

A random 5-digit key is hidden in moby filler at a given depth; the prompt ends with
"What is the pass key? The pass key is " and the key digits are fed in. A trial is
recalled if the argmax at every digit position equals that digit.

  python kvs_passkey.py --model M --text moby.txt --lengths 4096,8192,16384 --trials 20 \
      --configs "none,none+nvfp4/fp8" --report passkey.md
"""
import argparse
import random
import sys
import time

import torch

import kvs_eval as E


def build(tok, filler_ids, length, depth, key, once=False, decoys=0):
    pre = tok("The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ",
              add_special_tokens=False).input_ids
    txt = f" The pass key is {key}. " if once else f" The pass key is {key}. Remember it. {key} is the pass key. "
    needle = tok(txt, add_special_tokens=False).input_ids
    ask = tok(" What is the pass key? The pass key is ", add_special_tokens=False).input_ids
    digits = tok(str(key), add_special_tokens=False).input_ids
    if len(digits) != len(str(key)):
        return None
    dec = [tok(f" The decoy code is {random.Random(key + i).randint(10**7, 10**8 - 1)}. ", add_special_tokens=False).input_ids
           for i in range(decoys)]
    room = length - len(pre) - len(needle) - len(ask) - len(digits) - sum(map(len, dec))
    body = filler_ids[:room]
    for i, d_ in enumerate(dec):  # decoys at fixed fractions of the body, away from the needle depth only by chance
        p = int(room * (i + 1) / (decoys + 1))
        body = body[:p] + d_ + body[p:]
    room = len(body)
    cut = int(room * depth)
    ids = pre + body[:cut] + needle + body[cut:] + ask + digits
    return ids, len(ids) - len(digits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--lengths", default="4096,8192,16384")
    ap.add_argument("--depths", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--head-bf16", action="store_true")
    ap.add_argument("--report", default="passkey.md")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1, help="trials per forward (right-padded); each streamed Qwen4 forward costs the same weight load")
    ap.add_argument("--decoys", type=int, default=0, help="number of 'decoy code' sentences inserted in the filler")
    ap.add_argument("--hard", action="store_true", help="state the key once, use 8 digits")
    ap.add_argument("--lora", help="LoRA adapters from kvq_qat.py (applied to every config, including none)")
    ap.add_argument("--recent", type=int, default=0, help="keep the last N tokens' K/V in bf16 (kvq_qat.Window)")
    ap.add_argument("--sink", type=int, default=0, help="keep the first N tokens' K/V in bf16")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = E.load_model(args.model, torch.bfloat16, "cuda")
    if args.lora:
        import kvq_qat
        kvq_qat.load_lora(model, args.lora)
    W = model.get_output_embeddings().weight.detach()
    if not args.head_bf16:
        W = W.float()
    text_ids = tok(open(args.text, encoding="utf-8", errors="ignore").read(), add_special_tokens=False).input_ids

    fmts = {"none": lambda x: x}
    import kvq_eval
    fmts.update(kvq_eval.FORMATS)
    kv = E.KVShare(model, fmts)
    if args.recent or args.sink:
        import kvq_qat
        kvq_qat.Window(model, kv, fmts, args.recent, args.sink)
    cfgs = [E.parse_config(c.strip(), kv.n) for c in args.configs.split(",")]
    lengths = [int(x) for x in args.lengths.split(",")]
    depths = [float(x) for x in args.depths.split(",")]

    rng = random.Random(args.seed)
    res = {}  # (config label, length) -> [hits, total]
    t0 = time.time()
    for L in lengths:
        for d in depths:
            trials = []
            for t in range(args.trials):
                key = rng.randint(10**7, 10**8 - 1) if args.hard else rng.randint(10000, 99999)
                off = rng.randint(0, len(text_ids) - L - 1)
                b = build(tok, text_ids[off:off + L], L, d, key, args.hard, args.decoys)
                if b is not None:
                    trials.append(b)
            for cfg in cfgs:
                kv.set(cfg)
                for i in range(0, len(trials), args.batch):
                    grp = trials[i:i + args.batch]
                    n = max(len(ids) for ids, _ in grp)
                    x = torch.zeros(len(grp), n, dtype=torch.long, device="cuda")
                    for r, (ids, _) in enumerate(grp):
                        x[r, :len(ids)] = torch.tensor(ids)
                    hb = E.final_hidden(model, x, batch=True)
                    for r, (ids, n_prompt) in enumerate(grp):
                        pred = (hb[r, n_prompt - 1:len(ids) - 1].to(W.dtype) @ W.T).argmax(-1).tolist()
                        res_ = res.setdefault((cfg["label"], L, d), [0, 0])
                        res_[0] += int(pred == ids[n_prompt:])
                        res_[1] += 1
        print(f"length {L} done ({time.time() - t0:.0f}s)", flush=True)

    labels = [c["label"] for c in cfgs]
    out = ["| config | length | " + " | ".join(f"depth {d}" for d in depths) + " | all |", "|---|---|" + "---|" * (len(depths) + 1)]
    for lab in labels:
        for L in lengths:
            cells = [res.get((lab, L, d), [0, 0]) for d in depths]
            out.append(f"| {lab} | {L} | " + " | ".join(f"{a}/{b}" for a, b in cells) +
                       f" | {sum(a for a, _ in cells)}/{sum(b for _, b in cells)} |")
    open(args.report, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
