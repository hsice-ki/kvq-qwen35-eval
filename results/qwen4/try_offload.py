import torch, time, os, sys
from transformers import AutoModelForCausalLM
p=os.path.expanduser("~/Desktop/models/Qwen4-35B-A3B-FP8")
t=time.time()
m=AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, device_map="auto",
    max_memory={0:"10GiB",1:"6GiB","cpu":"38GiB"})
print("loaded",time.time()-t, flush=True)
print({k:v for k,v in list(m.hf_device_map.items())[:6]}, len(m.hf_device_map))
print(type(m).__name__, next(m.parameters()).dtype)
