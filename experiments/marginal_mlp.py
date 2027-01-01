import numpy as np, torch, torch.nn as nn
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from features_all import load, FEATS35
d=load("fwd40"); d["label"]=(d["fwd40"]>=0.20).astype(int)
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
def prep(x): return x[FEATS35].replace([np.inf,-np.inf],np.nan)
med=prep(tr).median(); sc=StandardScaler().fit(prep(tr).fillna(med).clip(-1e6,1e6))
Xtr=sc.transform(prep(tr).fillna(med).clip(-1e6,1e6)).astype("float32")
Xte=sc.transform(prep(te).fillna(med).clip(-1e6,1e6)).astype("float32")
ytr=tr["label"].values.astype("float32")
m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
m.fit(tr[FEATS35],tr["label"]); p_lgb=m.predict_proba(te[FEATS35])[:,1]
print("lgb AUC",round(roc_auc_score(te["label"],p_lgb),4),flush=True)
dev="cuda"
Xt=torch.tensor(Xtr,device=dev); yt=torch.tensor(ytr,device=dev); Xv=torch.tensor(Xte,device=dev)
preds=[]
for seed in [42,1,2,3,4,5,6,7]:
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(35,128),nn.ReLU(),nn.Dropout(0.2),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)).to(dev)
    opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(9.0,device=dev))
    for ep in range(10):
        perm=torch.randperm(len(Xt),device=dev)
        for i in range(0,len(Xt),4096):
            idx=perm[i:i+4096]; opt.zero_grad()
            loss=lossf(net(Xt[idx]).squeeze(1),yt[idx]); loss.backward(); opt.step()
    with torch.no_grad(): p=torch.sigmoid(net(Xv).squeeze(1)).cpu().numpy()
    preds.append(p)
    if len(preds) in [1,2,4,8]:
        pm=np.mean(preds,axis=0); pb=0.5*p_lgb+0.5*pm; te["p"]=pb
        top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
        print("mlp",len(preds),"AUC_mlp",round(roc_auc_score(te["label"],pm),4),
              "AUC_blend",round(roc_auc_score(te["label"],pb),4),
              "top10hit",round(top["label"].mean(),4),"top10fwd40",round(top["fwd40"].mean(),4),flush=True)
