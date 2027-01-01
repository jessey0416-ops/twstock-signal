import numpy as np, lightgbm as lgb
from scipy.stats import spearmanr
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
d["excess"]=d["fwd40"]-d["mkt40"]
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
y=tr["excess"].clip(-0.5,0.5); mu,sd=y.mean(),y.std()
m=lgb.LGBMRegressor(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
m.fit(tr[FEATS],(y-mu)/sd); p=m.predict(te[FEATS])*sd+mu; te["p"]=p
da=((p>0)==(te["excess"]>0)).mean()
v=te.dropna(subset=["excess"]); wmse=np.average((v["p"]-v["excess"])**2,weights=v["excess"].abs())
ic=te.groupby("date").apply(lambda g:spearmanr(g["p"],g["excess"]).statistic,include_groups=False).mean()
top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
print("DA",round(da,4),"WeightedMSE",round(wmse,5),"RankIC",round(ic,4),
      "top10fwd40",round(top["fwd40"].mean(),4))
