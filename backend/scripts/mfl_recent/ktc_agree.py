import sys, pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
from predictor_v5.labels import KtcLabels
D=sys.argv[1]; tags=sys.argv[2:]
k=KtcLabels().load()[["player_id","season","start_value","end_value"]]
k["player_id"]=k.player_id.astype(str)
k["kt"]=np.log(k.end_value/k.start_value); k["kt"]-=k.groupby("season").kt.transform("median")
res={}
for t in tags:
    d=pd.read_csv(f"{D}/labels-{t}.csv"); d=d[(d.start_trades_window>=5)&(d.end_trades_window>=5)].copy()
    d["player_id"]=d.player_id.astype(str)
    d["bt"]=np.log(d.end_value/d.start_value); d["bt"]-=d.groupby("season").bt.transform("median")
    res[t]=d.merge(k[["player_id","season","kt"]],on=["player_id","season"])
both=res[tags[0]][["player_id","season"]]
for t in tags[1:]: both=both.merge(res[t][["player_id","season"]])
print("corr of de-drifted Backchannel move with KTC move: all rows | matched")
for s in range(2020,2026):
    out=[]
    for t,d in res.items():
        g=d[d.season==s]; gm=g.merge(both[both.season==s])
        out.append(f"{t} n={len(g)} {g.bt.corr(g.kt):.2f} | {gm.bt.corr(gm.kt):.2f}")
    print(s,"   ".join(out))
