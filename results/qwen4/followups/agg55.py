import re,glob,statistics as S,collections
chunks=sorted({re.search(r"r55/(.*)_(base|q4_0|nvfp4|mxfp4)\.log",f)[1] for f in glob.glob("r55/*.log")})
fm=["base","q4_0","nvfp4","mxfp4"]
R=collections.defaultdict(dict)
for c in chunks:
    for f in fm:
        rows=[];ov=[]
        for l in open(f"r55/{c}_{f}.log",errors="ignore"):
            m=re.match(r"(none\S*)\s+([\d.]+)%\s+([\d.]+)\s+\S+\s+\S+\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)",l)
            if m: rows.append((m[2],float(m[3]),float(m[4]),float(m[5]),float(m[6])))
            m=re.search(r"overlap vs reference \[.*\]: ([\d.]+)",l)
            if m: ov.append(float(m[1]))
        if len(rows)==3: R[f][c]=[(r,o) for r,o in zip(rows,ov+[None]*3)]
names=["main none","main 30.1%","main 27.7%"]
print(f"chunks: {len(chunks)}")
print("| indexer keys | main cache | mean top-1 | min | std | mean KL | mean PPL ratio | mean overlap | paired top-1 vs full-precision indexer (mean, worst) |\n|---|---|---|---|---|---|---|---|---|")
for f in fm:
    for i,n in enumerate(names):
        t=[R[f][c][i][0][2] for c in R[f]];kl=[R[f][c][i][0][1] for c in R[f]]
        pr=[R[f][c][i][0][4]/R[f][c][i][0][3] for c in R[f]]
        ov=[R[f][c][i][1] for c in R[f] if R[f][c][i][1] is not None]
        d=[R[f][c][i][0][2]-R["base"][c][i][0][2] for c in R[f]]
        print(f"| {'full precision' if f=='base' else f} | {n} | {S.mean(t):.2f} | {min(t):.2f} | {S.pstdev(t):.2f} | {S.mean(kl):.5f} | {S.mean(pr):.4f} | {S.mean(ov):.4f} | {S.mean(d):+.3f}, {min(d):+.2f} |" if ov else f"| full precision | {n} | {S.mean(t):.2f} | {min(t):.2f} | {S.pstdev(t):.2f} | {S.mean(kl):.5f} | {S.mean(pr):.4f} | - | - |")
