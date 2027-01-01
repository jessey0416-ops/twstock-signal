import numpy as np, torch, torch.nn as nn, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pytorch_tabnet.tab_model import TabNetClassifier
from features_all import load, FEATS35, df as DF
# 共同母體: fwd60齊 + 序列20齊(pos>=19)
d=load("fwd60").sort_values(["stock_no","date"]).reset_index(drop=True)
pos=d.groupby("stock_no").cumcount()
d=d[pos>=19].copy()
print("common rows",len(d),flush=True)
SEQ=["ret_1","vol_ratio","margin_chg5","ma20_bias","volatility_20"]
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS35=[c for c in FEATS35 if c not in REV+INST]
def prep(x,cols): return x[cols].replace([np.inf,-np.inf],np.nan)
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
med=prep(tr,FEATS35).median(); sc=StandardScaler().fit(prep(tr,FEATS35).fillna(med).clip(-1e6,1e6))

meds=prep(tr,SEQ).median(); scs=StandardScaler().fit(prep(tr,SEQ).fillna(meds).clip(-1e6,1e6))
Xs=scs.transform(prep(d,SEQ).fillna(meds).clip(-1e6,1e6)).astype("float32")
# d已篩pos>=19, 序列需原始連續: 用d內每檔位置重算, 前19列在d中不存在故序列取d內前20列(日期可能不連續,註明)
d=d.reset_index(drop=True)
pos2=d.groupby("stock_no").cumcount().values
tr_idx=np.where((d["date"]<"2026-01-01").values & (pos2>=19))[0]
te_idx=np.where((d["date"]>="2026-01-01").values & (pos2>=19))[0]
te=d.iloc[te_idx].copy()
Xtr=sc.transform(prep(d.iloc[tr_idx],FEATS35).fillna(med).clip(-1e6,1e6)).astype("float32")
Xte=sc.transform(prep(d.iloc[te_idx],FEATS35).fillna(med).clip(-1e6,1e6)).astype("float32")
labels={"win_mkt":(d["fwd40"]>d["mkt40"]).astype(int),
        "20d10":(d["fwd20"]>=0.10).astype(int),
        "40d20":(d["fwd40"]>=0.20).astype(int),
        "60d20":(d["fwd60"]>=0.20).astype(int)}
fwdcol={"win_mkt":"fwd40","20d10":"fwd20","40d20":"fwd40","60d20":"fwd60"}
dev="cuda"
def report(name,lab,p):
    te["p"]=p; te["label"]=labels[lab].iloc[te_idx].values
    top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
    print(name,lab,"AUC",round(roc_auc_score(te["label"],p),4),
          "top10hit",round(top["label"].mean(),4),
          "top10fwd",round(top[fwdcol[lab]].mean(),4),flush=True)
def mlp_preds(Xtr,ytr,Xte,seeds=[42,1,2,3]):
    Xt=torch.tensor(Xtr,device=dev); yt=torch.tensor(ytr.astype("float32"),device=dev)
    Xv=torch.tensor(Xte,device=dev); preds=[]
    pw=float((ytr==0).sum()/max((ytr==1).sum(),1))
    for seed in seeds:
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(Xtr.shape[1],128),nn.ReLU(),nn.Dropout(0.2),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)).to(dev)
        opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw,device=dev))
        for ep in range(10):
            perm=torch.randperm(len(Xt),device=dev)
            for i in range(0,len(Xt),4096):
                idx=perm[i:i+4096]; opt.zero_grad()
                loss=lossf(net(Xt[idx]).squeeze(1),yt[idx]); loss.backward(); opt.step()
        with torch.no_grad(): preds.append(torch.sigmoid(net(Xv).squeeze(1)).cpu().numpy())
    return np.mean(preds,axis=0)
class TNet(nn.Module):
    def __init__(s):
        super().__init__(); s.inp=nn.Linear(len(SEQ),64)
        enc=nn.TransformerEncoderLayer(64,4,128,dropout=0.1,batch_first=True)
        s.enc=nn.TransformerEncoder(enc,2); s.out=nn.Linear(64,1)
    def forward(s,x): return s.out(s.enc(s.inp(x))[:,-1]).squeeze(1)
def batch(idx):
    offs=np.arange(19,-1,-1)
    return torch.tensor(Xs[idx[:,None]-offs[None,:]],device=dev)
for lab,y in labels.items():
    ytr=y.iloc[tr_idx].values; yte=y.iloc[te_idx].values
    print("===",lab,"label_rate",round(y.mean(),4),"train",len(tr_idx),"test",len(te_idx),flush=True)
    # LightGBM
    m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,
                         colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
    m.fit(d.iloc[tr_idx][FEATS35],ytr); p_lgb=m.predict_proba(d.iloc[te_idx][FEATS35])[:,1]
    report("LGBM",lab,p_lgb)
    # TabNet steps5
    tn=TabNetClassifier(n_steps=5,seed=42,device_name="cuda",verbose=0)
    tn.fit(Xtr,ytr,max_epochs=30,batch_size=4096,virtual_batch_size=512,patience=5)
    report("TabNet",lab,tn.predict_proba(Xte)[:,1])
    # MLP x4 + blend weight by validation(2025H2, 子模型)
    va_mask=(d["date"]>="2025-07-01").values & (d["date"]<"2026-01-01").values
    sub_idx=np.where((d["date"]<"2025-07-01").values & (pos2>=19))[0]
    va_idx=np.where(va_mask & (pos2>=19))[0]
    ms=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,
                          colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
    ms.fit(d.iloc[sub_idx][FEATS35],y.iloc[sub_idx].values)
    pv_lgb=ms.predict_proba(d.iloc[va_idx][FEATS35])[:,1]
    Xsub=sc.transform(prep(d.iloc[sub_idx],FEATS35).fillna(med).clip(-1e6,1e6)).astype("float32")
    Xva=sc.transform(prep(d.iloc[va_idx],FEATS35).fillna(med).clip(-1e6,1e6)).astype("float32")
    pv_mlp=mlp_preds(Xsub,y.iloc[sub_idx].values,Xva)
    best_w,best_a=0.5,-1
    for w in [0.5,0.6,0.7,0.8,0.9]:
        a=roc_auc_score(y.iloc[va_idx].values,w*pv_lgb+(1-w)*pv_mlp)
        if a>best_a: best_a,best_w=a,w
    print("blend weight LGBM",best_w,"valAUC",round(best_a,4),flush=True)
    p_mlp=mlp_preds(Xtr,ytr,Xte)
    report("MLPblend",lab,best_w*p_lgb+(1-best_w)*p_mlp)
    # Transformer seq20 full train
    torch.manual_seed(42); net=TNet().to(dev)
    opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    pw=float((ytr==0).sum()/max((ytr==1).sum(),1))
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw,device=dev))
    yall=torch.tensor(y.values.astype("float32"),device=dev)
    rng=np.random.default_rng(42); tri=tr_idx.copy()
    for ep in range(3):
        rng.shuffle(tri)
        for i in range(0,len(tri),1024):
            idx=tri[i:i+1024]; opt.zero_grad()
            loss=lossf(net(batch(idx)),yall[idx]); loss.backward(); opt.step()
    preds=[]
    with torch.no_grad():
        for i in range(0,len(te_idx),4096):
            preds.append(torch.sigmoid(net(batch(te_idx[i:i+4096]))).cpu().numpy())
    report("Transformer",lab,np.concatenate(preds))
