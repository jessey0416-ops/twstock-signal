import numpy as np, itertools
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pytorch_tabnet.tab_model import TabNetClassifier
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
d["label"]=(d["fwd40"]>=0.20).astype(int)
sub=d[d["date"]<"2025-07-01"]; va=d[(d["date"]>="2025-07-01")&(d["date"]<"2026-01-01")]
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"]
def prep(x,med=None,sc=None):
    X=x[FEATS].replace([np.inf,-np.inf],np.nan)
    if med is None: med=X.median()
    X=X.fillna(med).clip(-1e6,1e6)
    if sc is None: sc=StandardScaler().fit(X)
    return sc.transform(X).astype("float32"),med,sc
Xsub,med,sc=prep(sub); Xva,_,_=prep(va,med,sc)
best=None
for steps,nd,lr in itertools.product([3,5],[8,16],[0.01,0.02]):
    m=TabNetClassifier(n_steps=steps,n_d=nd,n_a=nd,seed=42,device_name="cuda",verbose=0,
                       optimizer_params=dict(lr=lr))
    m.fit(Xsub,sub["label"].values,max_epochs=30,batch_size=4096,virtual_batch_size=512,patience=5)
    a=roc_auc_score(va["label"],m.predict_proba(Xva)[:,1])
    print(steps,nd,lr,"val",round(a,4),flush=True)
    if best is None or a>best[0]: best=(a,steps,nd,lr)
print("best",best,flush=True)
_,steps,nd,lr=best
Xtr,med,sc=prep(tr); Xte,_,_=prep(te,med,sc)
m=TabNetClassifier(n_steps=steps,n_d=nd,n_a=nd,seed=42,device_name="cuda",verbose=0,
                   optimizer_params=dict(lr=lr))
m.fit(Xtr,tr["label"].values,max_epochs=30,batch_size=4096,virtual_batch_size=512,patience=5)
print("test",round(roc_auc_score(te["label"],m.predict_proba(Xte)[:,1]),4))
