import numpy as np, torch, torch.nn as nn, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pytorch_tabnet.tab_model import TabNetClassifier
from features_all import load, FEATS35
GROUPS={
 "價量":["ret_1","ret_5","ret_20","ret_60","ma5_bias","ma20_bias","ma60_bias","vol_ratio","volatility_20","volatility_60","dist_high60","range_pos60"],
 "技術":["rsi14","obv_slope","gap","vol_z"],
 "法人":["foreign_ratio","foreign_ratio5","trust_ratio","trust_ratio5","dealer_ratio","dealer_ratio5","total_ratio","total_ratio5"],
 "融資":["margin_chg5","short_chg5"],
 "排名":["ret_5_rank","ret_20_rank","dealer_ratio5_rank","trust_ratio5_rank","foreign_ratio5_rank","volatility_20_rank"],
 "營收":["rev_yoy","rev_mom","rev_cum_yoy"]}
d=load("fwd60").sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].reset_index(drop=True)
d["label"]=(d["fwd40"]>d["mkt40"]).astype(int)
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
print("rows",len(d),"train",len(tr),"test",len(te),flush=True)
def prep(x,cols): return x[cols].replace([np.inf,-np.inf],np.nan)
def scaled(feats):
    med=prep(tr,feats).median(); sc=StandardScaler().fit(prep(tr,feats).fillna(med).clip(-1e6,1e6))
    return (sc.transform(prep(tr,feats).fillna(med).clip(-1e6,1e6)).astype("float32"),
            sc.transform(prep(te,feats).fillna(med).clip(-1e6,1e6)).astype("float32"))
def auc(p): return round(roc_auc_score(te["label"],p),4)
dev="cuda"
def mlp(Xtr,Xte):
    Xt=torch.tensor(Xtr,device=dev); yt=torch.tensor(tr["label"].values.astype("float32"),device=dev)
    Xv=torch.tensor(Xte,device=dev); preds=[]
    for seed in [42,1,2,3]:
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(Xtr.shape[1],128),nn.ReLU(),nn.Dropout(0.2),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)).to(dev)
        opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.6,device=dev))
        for ep in range(10):
            perm=torch.randperm(len(Xt),device=dev)
            for i in range(0,len(Xt),4096):
                idx=perm[i:i+4096]; opt.zero_grad()
                loss=lossf(net(Xt[idx]).squeeze(1),yt[idx]); loss.backward(); opt.step()
        with torch.no_grad(): preds.append(torch.sigmoid(net(Xv).squeeze(1)).cpu().numpy())
    return np.mean(preds,axis=0)
configs=[("全部35",FEATS35)]+[("去掉"+g,[c for c in FEATS35 if c not in cols]) for g,cols in GROUPS.items()]
for name,feats in configs:
    m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
    m.fit(tr[feats],tr["label"]); p1=m.predict_proba(te[feats])[:,1]
    Xtr,Xte=scaled(feats)
    tn=TabNetClassifier(n_steps=5,seed=42,device_name="cuda",verbose=0)
    tn.fit(Xtr,tr["label"].values,max_epochs=30,batch_size=4096,virtual_batch_size=512,patience=5)
    p2=tn.predict_proba(Xte)[:,1]
    p3=mlp(Xtr,Xte)
    print(name,len(feats),"LGBM",auc(p1),"TabNet",auc(p2),"MLP",auc(p3),flush=True)
# Transformer: 序列特徵分組消融
SEQ=["ret_1","vol_ratio","foreign_ratio","trust_ratio","dealer_ratio","margin_chg5","ma20_bias","volatility_20"]
SEQ_GROUPS={"全部8":SEQ,"去掉法人":[c for c in SEQ if "ratio" not in c or c=="vol_ratio"],
            "去掉價量":[c for c in SEQ if c not in ["ret_1","vol_ratio","ma20_bias","volatility_20"]],
            "去掉融資":[c for c in SEQ if c!="margin_chg5"]}
pos=d.groupby("stock_no").cumcount().values
tr_idx=np.where((d["date"]<"2026-01-01").values & (pos>=19))[0]
te_idx=np.where((d["date"]>="2026-01-01").values & (pos>=19))[0]
class TNet(nn.Module):
    def __init__(s,n):
        super().__init__(); s.inp=nn.Linear(n,64)
        enc=nn.TransformerEncoderLayer(64,4,128,dropout=0.1,batch_first=True)
        s.enc=nn.TransformerEncoder(enc,2); s.out=nn.Linear(64,1)
    def forward(s,x): return s.out(s.enc(s.inp(x))[:,-1]).squeeze(1)
for name,cols in SEQ_GROUPS.items():
    med=prep(tr,cols).median(); sc=StandardScaler().fit(prep(tr,cols).fillna(med).clip(-1e6,1e6))
    Xs=sc.transform(prep(d,cols).fillna(med).clip(-1e6,1e6)).astype("float32")
    def batch(idx):
        offs=np.arange(19,-1,-1)
        return torch.tensor(Xs[idx[:,None]-offs[None,:]],device=dev)
    torch.manual_seed(42); net=TNet(len(cols)).to(dev)
    opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.6,device=dev))
    yall=torch.tensor(d["label"].values.astype("float32"),device=dev)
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
    p=np.concatenate(preds)
    print("Transformer",name,len(cols),"AUC",round(roc_auc_score(d.iloc[te_idx]["label"],p),4),flush=True)
