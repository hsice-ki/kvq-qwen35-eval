import re,sys,json
name,n=sys.argv[1],int(sys.argv[2]); budgets=[float(x) for x in sys.argv[3:]]
S={}
for l in open(f"sens_{name}.log",errors="ignore"):
    m=re.match(r"none\+(\S+)\s+([\d.]+)%\s+([\d.]+)",l)
    if not m or "/" not in m[1]: continue
    k,v=m[1].split("/")
    for comp,arr in (("K",k),("V",v)):
        a=arr.split(":")
        if len(a)!=n: continue
        nz=[(i,x) for i,x in enumerate(a) if x!="none"]
        if len(nz)==1 and (comp=="K")==(set(v.split(":"))=={"none"}) : S[(comp,nz[0][0],nz[0][1])]=float(m[3])
BITS={"none":16,"fp8":8,"nvfp4":4.5,"q4_0":4.5,"mxfp4":4.25}
comps=[(c,l) for c in "KV" for l in range(n)]
print("single-component KL x1000 (fp8 nvfp4 q4_0 mxfp4)")
for c in "KV":
    for l in range(n): print(c,l," ".join(f"{1000*S[(c,l,f)]:7.2f}" for f in ("fp8","nvfp4","q4_0","mxfp4")))
import os
U=float(os.environ.get("KU","1e-5"))
def alloc(B):
    cap=int(B/U); dp={0:(0.0,[])}
    for c,l in comps:
        nd={}
        for used,(bits,ch) in dp.items():
            for f in BITS:
                kl=0 if f=="none" else S[(c,l,f)]
                u=used+int(round(kl/U))
                if u>cap: continue
                nb=bits+BITS[f]
                if u not in nd or nb<nd[u][0]: nd[u]=(nb,ch+[f])
        dp=nd
    return min(dp.values(),key=lambda x:x[0])
out=[]
for B in budgets:
    bits,ch=alloc(B); K=":".join(ch[:n]); V=":".join(ch[n:])
    print(f"B={B} size {bits/(2*n*16)*100:.1f}% K={K} V={V}",file=sys.stderr); out.append(f"none+{K}/{V}")
open(f"alloc_{name}_cfgs.txt","w").write(",".join(out))
