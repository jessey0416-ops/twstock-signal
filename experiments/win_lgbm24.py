import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
# 與formal24共同母體: 再篩pos2>=19
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
d["label"]=(d["fwd40"]>d["mkt40"]).astype(int)
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
m.fit(tr[FEATS],tr["label"]); p=m.predict_proba(te[FEATS])[:,1]; te["p"]=p
top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
print("train",len(tr),"test",len(te))
print("LGBM win_mkt AUC",round(roc_auc_score(te["label"],p),4),
      "top10hit",round(top["label"].mean(),4),"top10fwd",round(top["fwd40"].mean(),4))
