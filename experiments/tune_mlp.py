import numpy as np, torch, torch.nn as nn, itertools
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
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
dev="cuda"
def train(X,y,Xv,h,drop,lr,epochs):
    torch.manual_seed(42)
    net=nn.Sequential(nn.Linear(len(FEATS),h),nn.ReLU(),nn.Dropout(drop),
                      nn.Linear(h,h//2),nn.ReLU(),nn.Linear(h//2,1)).to(dev)
    opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=1e-4)
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(9.0,device=dev))
    Xt=torch.tensor(X,device=dev); yt=torch.tensor(y.astype("float32"),device=dev)
    for ep in range(epochs):
        perm=torch.randperm(len(Xt),device=dev)
        for i in range(0,len(Xt),4096):
            idx=perm[i:i+4096]; opt.zero_grad()
            loss=lossf(net(Xt[idx]).squeeze(1),yt[idx]); loss.backward(); opt.step()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Xv,device=dev)).squeeze(1)).cpu().numpy()
Xsub,med,sc=prep(sub); Xva,_,_=prep(va,med,sc)
best=None
for h,drop,lr,ep in itertools.product([64,128],[0.1,0.3],[5e-4,1e-3],[10,20]):
    p=train(Xsub,sub["label"].values,Xva,h,drop,lr,ep)
    a=roc_auc_score(va["label"],p); print(h,drop,lr,ep,"val",round(a,4),flush=True)
    if best is None or a>best[0]: best=(a,h,drop,lr,ep)
print("best",best,flush=True)
_,h,drop,lr,ep=best
Xtr,med,sc=prep(tr); Xte,_,_=prep(te,med,sc)
p=train(Xtr,tr["label"].values,Xte,h,drop,lr,ep)
print("test",round(roc_auc_score(te["label"],p),4))
