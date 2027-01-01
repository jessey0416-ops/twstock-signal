import itertools, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
labels={"win_mkt":(d["fwd40"]>d["mkt40"]).astype(int),
"20d10":(d["fwd20"]>=0.10).astype(int),"40d20":(d["fwd40"]>=0.20).astype(int),
"60d20":(d["fwd60"]>=0.20).astype(int)}
sub=d[d["date"]<"2025-07-01"]; va=d[(d["date"]>="2025-07-01")&(d["date"]<"2026-01-01")]
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"]
for name,y in labels.items():
    best=None
    for depth,lr,leaf,n in itertools.product([3,4,6],[0.02,0.05],[15,31],[300,500]):
        m=lgb.LGBMClassifier(n_estimators=n,max_depth=depth,num_leaves=leaf,learning_rate=lr,
            subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
        m.fit(sub[FEATS],y.loc[sub.index])
        a=roc_auc_score(y.loc[va.index],m.predict_proba(va[FEATS])[:,1])
        if best is None or a>best[0]: best=(a,depth,lr,leaf,n)
    a,depth,lr,leaf,n=best
    m=lgb.LGBMClassifier(n_estimators=n,max_depth=depth,num_leaves=leaf,learning_rate=lr,
        subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
    m.fit(tr[FEATS],y.loc[tr.index])
    print(name,"best val",round(a,4),depth,lr,leaf,n,
          "test",round(roc_auc_score(y.loc[te.index],m.predict_proba(te[FEATS])[:,1]),4),flush=True)
