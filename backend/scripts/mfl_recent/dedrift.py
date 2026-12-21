import sys, pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
D=sys.argv[1]; tags=sys.argv[2:]
P={t:pd.read_csv(f"{D}/pred-{t}.csv") for t in tags}
k=["player_id","season"]; m=P[tags[0]][k]
for t in tags[1:]: m=m.merge(P[t][k])
def dd(g):
    tr=np.log(g.end_value/g.start_value); pr=np.log(g.pred_value/g.start_value)
    tr=tr-tr.median(); pr=pr-pr.median()
    return 1-np.abs(pr-tr).mean()/np.abs(tr).mean(), np.corrcoef(pr,tr)[0,1]
print("drift-removed log skill (corr), full rows | matched rows")
for s in sorted(P[tags[0]].season.unique()):
    row=[]
    for t in tags:
        g=P[t][P[t].season==s]; a=dd(g); b=dd(g.merge(m[m.season==s]))
        row.append(f"{t}: {a[0]:.3f} ({a[1]:.2f}) | {b[0]:.3f} ({b[1]:.2f})")
    print(s, "   ".join(row))
