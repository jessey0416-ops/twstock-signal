import numpy as np, lightgbm as lgb, pandas as pd
from sklearn.metrics import confusion_matrix
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
d["label"]=(d["fwd40"]>=0.20).astype(int)
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,
    subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
m.fit(tr[FEATS],tr["label"]); te["p"]=m.predict_proba(te[FEATS])[:,1]
te["pred"]=(te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))).astype(int)
print("confusion TN FP FN TP",confusion_matrix(te["label"],te["pred"]).ravel())
for col,bins in [("close",[0,20,50,100,500,1e9]),("volatility_20",[0,0.01,0.02,0.03,1])]:
    te["g"]=pd.cut(te[col],bins)
    print(col); print(te.groupby("g",observed=True).apply(
        lambda g:pd.Series({"n":len(g),"hit_top":g[g.pred==1]["label"].mean(),
        "pos_rate":g["label"].mean()}),include_groups=False))
# 校準分箱
te["bin"]=pd.qcut(te["p"],10,duplicates="drop")
print(te.groupby("bin",observed=True).agg(p_mean=("p","mean"),pos=("label","mean"),n=("label","size")))
