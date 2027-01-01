import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from features_all import load, FEATS35
d = load("fwd40"); d["label"]=(d["fwd40"]>d["mkt40"]).astype(int)
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
print("rows",len(d),"train",len(tr),"test",len(te),"label",round(d["label"].mean(),4))
preds=[]
for seed in [42,1,2,3,4,5,6,7]:
    m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,
        subsample_freq=1,colsample_bytree=0.8,random_state=seed,n_jobs=-1,verbose=-1)
    m.fit(tr[FEATS35],tr["label"]); preds.append(m.predict_proba(te[FEATS35])[:,1])
    if len(preds) in [1,2,4,8]:
        p=np.mean(preds,axis=0); te["p"]=p
        top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
        print("seeds",len(preds),"AUC",round(roc_auc_score(te["label"],p),4),
              "top10hit",round(top["label"].mean(),4),"top10fwd40",round(top["fwd40"].mean(),4),flush=True)
