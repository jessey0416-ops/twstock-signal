import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from features_all import load
SEQ=["ret_1","vol_ratio","foreign_ratio","trust_ratio","dealer_ratio","margin_chg5","ma20_bias","volatility_20"]
d=load("fwd40"); d["label"]=(d["fwd40"]>=0.20).astype(int)
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
def prep(x): return x[SEQ].replace([np.inf,-np.inf],np.nan)
tr_mask=(d["date"]<"2026-01-01").values
med=prep(d[tr_mask]).median(); sc=StandardScaler().fit(prep(d[tr_mask]).fillna(med).clip(-1e6,1e6))
X=sc.transform(prep(d).fillna(med).clip(-1e6,1e6)).astype("float32")
# 每檔起始位置
starts={}; 
for no,g in d.groupby("stock_no"): starts[no]=(g.index.min(),g.index.max())
pos=np.zeros(len(d),dtype=int)
for no,(a,b) in starts.items(): pos[a:b+1]=np.arange(b-a+1)
dev="cuda"
def make_idx(mask,L):
    idx=np.where(mask & (pos>=L-1))[0]
    return idx
def batch(idx,L):
    offs=np.arange(L-1,-1,-1)
    return torch.tensor(X[idx[:,None]-offs[None,:]],device=dev)
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.inp=nn.Linear(len(SEQ),64)
        enc=nn.TransformerEncoderLayer(64,4,128,dropout=0.1,batch_first=True)
        s.enc=nn.TransformerEncoder(enc,2); s.out=nn.Linear(64,1)
    def forward(s,x): return s.out(s.enc(s.inp(x))[:,-1]).squeeze(1)
for L in [20,40,60]:
    torch.manual_seed(42)
    tri=make_idx(tr_mask,L); tei=make_idx(~tr_mask,L)
    rng=np.random.default_rng(42); tri=rng.choice(tri,size=min(200000,len(tri)),replace=False)
    net=Net().to(dev); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(9.0,device=dev))
    y=torch.tensor(d["label"].values.astype("float32"),device=dev)
    for ep in range(5):
        rng.shuffle(tri)
        for i in range(0,len(tri),1024):
            idx=tri[i:i+1024]; opt.zero_grad()
            loss=lossf(net(batch(idx,L)),y[idx]); loss.backward(); opt.step()
    preds=[]
    with torch.no_grad():
        for i in range(0,len(tei),4096): preds.append(torch.sigmoid(net(batch(tei[i:i+4096],L))).cpu().numpy())
    p=np.concatenate(preds); te=d.iloc[tei].copy(); te["p"]=p
    top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
    print("seq",L,"train_sample",len(tri),"test",len(tei),"AUC",round(roc_auc_score(te["label"],p),4),
          "top10hit",round(top["label"].mean(),4),"top10fwd40",round(top["fwd40"].mean(),4),flush=True)
