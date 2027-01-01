import lightgbm as lgb, numpy as np
from features_all import load, FEATS35
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d=d.sort_values(["stock_no","date"]).reset_index(drop=True)
d=d[d.groupby("stock_no").cumcount()>=19].copy()
labels={"win":(d["fwd40"]>d["mkt40"]).astype(int),
"20d":(d["fwd20"]>=0.10).astype(int),"40d":(d["fwd40"]>=0.20).astype(int),
"60d":(d["fwd60"]>=0.20).astype(int)}
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
for name,y in labels.items():
    m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,
        subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
    m.fit(tr[FEATS],y.loc[tr.index]); te[name]=m.predict_proba(te[FEATS])[:,1]
for hold,col in [(20,"20d"),(40,"40d"),(60,"60d")]:
    for filt in [None,0.5,0.7]:
        dates=sorted(te["date"].unique())[::hold]; rets=[]
        for dt in dates:
            day=te[te["date"]==dt]
            if filt: day=day[day["win"]>=day["win"].quantile(filt)]
            top=day.nlargest(10,col); rets.append(top[f"fwd{hold}"].mean()-0.0038)
        print(col,"win>=",filt,"total",round((np.prod([1+r for r in rets])-1)*100,2),"% rebal",len(rets))
