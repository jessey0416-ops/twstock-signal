import numpy as np, lightgbm as lgb, itertools
from scipy.stats import spearmanr
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
d["excess"]=d["fwd40"]-d["mkt40"]
# 驗證段選參數: 訓<2025-07, 驗2025H2; 正式訓<2026測2026
sub=d[d["date"]<"2025-07-01"]; va=d[(d["date"]>="2025-07-01")&(d["date"]<"2026-01-01")].copy()
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
def target(x):
    y=x["excess"].clip(-0.5,0.5); return (y-y.mean())/y.std()
def metrics(df,p):
    df=df.copy(); df["p"]=p
    da=((p>0)==(df["excess"]>0)).mean()
    v=df.dropna(subset=["excess"])
    wmse=np.average((v["p"]*0.2-v["excess"])**2,weights=v["excess"].abs())
    ic=df.groupby("date").apply(lambda g:spearmanr(g["p"],g["excess"]).statistic,include_groups=False).mean()
    top=df[df["p"]>=df.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
    return round(da,4),round(wmse,5),round(ic,4),round(top["fwd40"].mean(),4)
best=None
for obj,depth,lr,leaf in itertools.product(["regression","huber"],[3,4,6],[0.02,0.05],[15,31,63]):
    m=lgb.LGBMRegressor(objective=obj,n_estimators=500,max_depth=depth,num_leaves=leaf,
        learning_rate=lr,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,
        random_state=42,n_jobs=-1,verbose=-1)
    m.fit(sub[FEATS],target(sub)); p=m.predict(va[FEATS])
    ic=va.assign(p=p).groupby("date").apply(lambda g:spearmanr(g["p"],g["excess"]).statistic,include_groups=False).mean()
    print(obj,depth,lr,leaf,"valRankIC",round(ic,4),flush=True)
    if best is None or ic>best[0]: best=(ic,obj,depth,lr,leaf)
print("best",best,flush=True)
_,obj,depth,lr,leaf=best
m=lgb.LGBMRegressor(objective=obj,n_estimators=500,max_depth=depth,num_leaves=leaf,
    learning_rate=lr,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,
    random_state=42,n_jobs=-1,verbose=-1)
m.fit(tr[FEATS],target(tr)); p=m.predict(te[FEATS])
print("正式 DA,WeightedMSE,RankIC,top10fwd40",metrics(te,p))
