import numpy as np, torch, torch.nn as nn, itertools
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from features_all import load
SEQ=["ret_1","vol_ratio","margin_chg5","ma20_bias","volatility_20"]
d=load("fwd60"); d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d["label"]=(d["fwd40"]>=0.20).astype(int)
def prep(x): return x[SEQ].replace([np.inf,-np.inf],np.nan)
tr_mask=(d["date"]<"2026-01-01").values
med=prep(d[tr_mask]).median(); sc=StandardScaler().fit(prep(d[tr_mask]).fillna(med).clip(-1e6,1e6))
X=sc.transform(prep(d).fillna(med).clip(-1e6,1e6)).astype("float32")
pos=np.zeros(len(d),dtype=int)
for no,g in d.groupby("stock_no"): pos[g.index.min():g.index.max()+1]=np.arange(len(g))
dev="cuda"; L=20
def batch(idx):
    offs=np.arange(L-1,-1,-1)
    return torch.tensor(X[idx[:,None]-offs[None,:]],device=dev)
class Net(nn.Module):
    def __init__(s,dim,layers,heads):
        super().__init__(); s.inp=nn.Linear(len(SEQ),dim)
        enc=nn.TransformerEncoderLayer(dim,heads,dim*2,dropout=0.1,batch_first=True)
        s.enc=nn.TransformerEncoder(enc,layers); s.out=nn.Linear(dim,1)
    def forward(s,x): return s.out(s.enc(s.inp(x))[:,-1]).squeeze(1)
y=torch.tensor(d["label"].values.astype("float32"),device=dev)
def run(train_mask,eval_mask,dim,layers,heads,lr):
    torch.manual_seed(42)
    tri=np.where(train_mask&(pos>=L-1))[0]; evi=np.where(eval_mask&(pos>=L-1))[0]
    rng=np.random.default_rng(42); tri=rng.choice(tri,size=min(200000,len(tri)),replace=False)
    net=Net(dim,layers,heads).to(dev); opt=torch.optim.Adam(net.parameters(),lr=lr)
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(9.0,device=dev))
    for ep in range(5):
        rng.shuffle(tri)
        for i in range(0,len(tri),1024):
            idx=tri[i:i+1024]; opt.zero_grad()
            loss=lossf(net(batch(idx)),y[idx]); loss.backward(); opt.step()
    preds=[]
    with torch.no_grad():
        for i in range(0,len(evi),4096): preds.append(torch.sigmoid(net(batch(evi[i:i+4096]))).cpu().numpy())
    return roc_auc_score(d["label"].values[evi],np.concatenate(preds))
sub=(d["date"]<"2025-07-01").values
va=((d["date"]>="2025-07-01")&(d["date"]<"2026-01-01")).values
best=None
for dim,layers,heads,lr in itertools.product([32,64],[1,2],[2,4],[5e-4,1e-3]):
    if dim%heads: continue
    a=run(sub,va,dim,layers,heads,lr); print(dim,layers,heads,lr,"val",round(a,4),flush=True)
    if best is None or a>best[0]: best=(a,dim,layers,heads,lr)
print("best",best,flush=True)
_,dim,layers,heads,lr=best
print("test",round(run(tr_mask,~tr_mask,dim,layers,heads,lr),4))
