import sys, pandas as pd, warnings; warnings.filterwarnings("ignore")
D, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
def sk(df): return 1 - (df.pred_value-df.end_value).abs().mean() / (df.start_value-df.end_value).abs().mean()
pa, pb = pd.read_csv(f"{D}/pred-{a}.csv"), pd.read_csv(f"{D}/pred-{b}.csv")
k=["player_id","season"]; m=pa[k].merge(pb[k])
print(f"{'season':6} | {a} n skill | {b} n skill | matched n: {a} skill / {b} skill")
for s in sorted(set(pa.season)|set(pb.season)):
    A,B=pa[pa.season==s],pb[pb.season==s]; M=m[m.season==s]
    Am,Bm=A.merge(M),B.merge(M)
    print(f"{s:6} | {len(A):4} {sk(A):.3f} | {len(B):4} {sk(B):.3f} | {len(M):4}: {sk(Am):.3f} / {sk(Bm):.3f}")
for t in (a,b):
    d=pd.read_csv(f"{D}/labels-{t}.csv"); g=d.groupby("season")
    print(t, "rows5:", dict(g.apply(lambda x:int(((x.start_trades_window>=5)&(x.end_trades_window>=5)).sum()))), "median start trades:", dict(g.start_trades_window.median()))
