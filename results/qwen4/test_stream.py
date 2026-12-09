import sys, time, torch, os
sys.path.insert(0, os.path.expanduser("~/Desktop/kvq"))
import q4_stream, kvs_eval as E
from transformers import AutoTokenizer
p=os.path.expanduser("~/Desktop/models/Qwen4-35B-A3B-FP8")
t0=time.time(); m=q4_stream.load_streaming(p,"cuda"); print("load",round(time.time()-t0),"s", flush=True)
tok=AutoTokenizer.from_pretrained(p)
ids=tok(open("moby.txt").read()[:60000],return_tensors="pt").input_ids[:,:int(sys.argv[1])].cuda()
t0=time.time()
with torch.no_grad():
    h=E.final_hidden(m,ids)
torch.cuda.synchronize(); print("forward",ids.shape[1],"tokens",round(time.time()-t0,1),"s; peak GiB",torch.cuda.max_memory_allocated()/2**30, flush=True)
W=m.lm_head.weight if not hasattr(m.lm_head,"h") else None
W=m.get_output_embeddings().weight
lg=(h[:-1].to(W.dtype)@W.T).float()
nll=torch.nn.functional.cross_entropy(lg,ids[0,1:]); print("ppl",float(nll.exp()), "top1-self",float((lg.argmax(-1)==ids[0,1:]).float().mean()))
