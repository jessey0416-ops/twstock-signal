import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pytorch_tabnet.tab_model import TabNetClassifier
from features_all import load, FEATS35
d=load("fwd40"); d["label"]=(d["fwd40"]>=0.20).astype(int)
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
def prep(x):
    return x[FEATS35].replace([np.inf,-np.inf],np.nan)
med=prep(tr).median()
sc=StandardScaler().fit(prep(tr).fillna(med).clip(-1e6,1e6))
Xtr=sc.transform(prep(tr).fillna(med).clip(-1e6,1e6)).astype("float32")
Xte=sc.transform(prep(te).fillna(med).clip(-1e6,1e6)).astype("float32")
ytr=tr["label"].values
print("rows",len(d),"train",len(tr),"test",len(te),flush=True)
for steps in [3,5,8]:
    m=TabNetClassifier(n_steps=steps,seed=42,device_name="cuda",verbose=0)
    m.fit(Xtr,ytr,max_epochs=30,batch_size=4096,virtual_batch_size=512,patience=5)
    p=m.predict_proba(Xte)[:,1]; te["p"]=p
    top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
    print("steps",steps,"AUC",round(roc_auc_score(te["label"],p),4),
          "top10hit",round(top["label"].mean(),4),"top10fwd40",round(top["fwd40"].mean(),4),flush=True)
