import subprocess,re,os,sys,json
BITS={"fp8":8,"nvfp4":4.5,"q4_0":4.5,"mxfp4":4.25}
K="nvfp4:fp8:q4_0:fp8:fp8:q4_0".split(":"); V="nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8".split(":")
def cfg(K,V): return "none+"+":".join(K)+"/"+":".join(V)
def run(cfgs,tag):
    out=subprocess.run(["./venv/bin/python","kvs_eval.py","--model",os.path.expanduser("~/Desktop/models/Qwen3.5-0.8B-HF"),"--text","code_tail.txt","--seq-len","8192","--windows","2","--configs",",".join(cfgs),"--report",f"ls_run/{tag}.md"],capture_output=True,text=True).stdout
    r={}
    for l in out.splitlines():
        m=re.match(r"(none\+\S+)\s+([\d.]+)%\s+([\d.]+)\s+\S+\s+\S+\s+([\d.]+)%",l)
        if m: r[m[1]]=(float(m[2]),float(m[3]),float(m[4]))
    return r
hist=[]
for it in range(8):
    cur=cfg(K,V); cands={}
    for comp,arr in (("K",K),("V",V)):
        for i,f in enumerate(arr):
            for g in ("nvfp4","q4_0","mxfp4"):
                if BITS[g]<BITS[f]:
                    a=list(arr); a[i]=g
                    cands[cfg(a,V) if comp=="K" else cfg(K,a)]=(comp,i,g)
    r=run(list(cands)+[cur],f"it{it}")
    base=r[cur]
    sv=lambda c:BITS[(K if cands[c][0]=="K" else V)[cands[c][1]]]-BITS[cands[c][2]]
    best=min(cands,key=lambda c:(base[2]-r[c][2]+1e-3)/sv(c))
    print(it,"cur",base,"best",cands[best],r[best],flush=True)
    hist.append((best,r[best]))
    comp,i,g=cands[best]
    (K if comp=="K" else V)[i]=g
    if r[best][2]<96.9: break
json.dump(hist,open("ls_run/hist.json","w"))
