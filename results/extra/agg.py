import re,glob,statistics as S,sys
rows={}
for f in sorted(glob.glob("*_9.log")):
    for l in open(f):
        m=re.match(r"(none\+\S+)\s+([\d.]+)%\s+([\d.]+)\s+\S+\s+\S+\s+([\d.]+)%",l)
        if m: rows.setdefault((m[1],m[2]),[]).append((f[:-4],float(m[3]),float(m[4])))
print("| config | KV | chunks | mean top-1 | min | std | chunks <97 | mean KL |\n|---|---|---|---|---|---|---|---|")
for (c,s),v in sorted(rows.items(),key=lambda x:-float(x[0][1])):
    t=[x[2] for x in v]
    print(f"| {c} | {s}% | {len(v)} | {S.mean(t):.2f} | {min(t):.2f} | {S.pstdev(t):.2f} | {sum(x<97 for x in t)} | {S.mean(x[1] for x in v):.5f} |")
if len(sys.argv)>1:
    for (c,s),v in rows.items():
        if s==sys.argv[1]: print(c[:30],[ (n,x) for n,_,x in v])
