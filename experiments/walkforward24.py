import numpy as np, lightgbm as lgb, pandas as pd
from sklearn.metrics import roc_auc_score
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
labels={"win_mkt":(d["fwd40"]>d["mkt40"]).astype(int),
"20d10":(d["fwd20"]>=0.10).astype(int),"40d20":(d["fwd40"]>=0.20).astype(int),
"60d20":(d["fwd60"]>=0.20).astype(int)}
# 季 walk-forward: 2025Q3起每季訓之前測該季
for name,y in labels.items():
    aucs=[]
    for q in ["2025-07-01","2025-10-01","2026-01-01","2026-04-01","2026-07-01","2026-10-01"]:
        end=(pd.Timestamp(q)+pd.offsets.QuarterBegin(1)).strftime("%Y-%m-%d")
        tr=d[d["date"]<q]; te=d[(d["date"]>=q)&(d["date"]<end)]
        if len(te)<1000: continue
        m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,
            subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
        m.fit(tr[FEATS],y.loc[tr.index])
        a=roc_auc_score(y.loc[te.index],m.predict_proba(te[FEATS])[:,1]); aucs.append(round(a,4))
        print(name,q,round(a,4),len(te),flush=True)
    print(name,"mean",round(np.mean(aucs),4),flush=True)
