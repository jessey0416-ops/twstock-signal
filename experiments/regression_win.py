import numpy as np, lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
d["excess"]=d["fwd40"]-d["mkt40"]; d["label"]=(d["excess"]>0).astype(int)
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
for name,model in [("分類",lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)),
                   ("迴歸",lgb.LGBMRegressor(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1))]:
    y=tr["label"] if name=="分類" else (tr["excess"].clip(-0.5,0.5)-tr["excess"].clip(-0.5,0.5).mean())/tr["excess"].clip(-0.5,0.5).std()
    model.fit(tr[FEATS],y)
    p=model.predict_proba(te[FEATS])[:,1] if name=="分類" else model.predict(te[FEATS])
    te["p"]=p
    top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
    ic=te.groupby("date").apply(lambda g:spearmanr(g["p"],g["excess"]).statistic,include_groups=False).mean()
    print(name,"AUC",round(roc_auc_score(te["label"],p),4),"RankIC",round(ic,4),
          "top10hit",round(top["label"].mean(),4),"top10fwd40",round(top["fwd40"].mean(),4),flush=True)
