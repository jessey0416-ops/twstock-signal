import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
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
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"]
Xtr=np.where(np.isinf(tr[FEATS]),np.nan,tr[FEATS])
Xte=np.where(np.isinf(te[FEATS]),np.nan,te[FEATS])
for name,y in labels.items():
    m=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                    LogisticRegression(max_iter=1000,C=1.0))
    m.fit(Xtr,y.loc[tr.index]); p=m.predict_proba(Xte)[:,1]
    print(name,"LogReg AUC",round(roc_auc_score(y.loc[te.index],p),4),
          "PR-AUC",round(average_precision_score(y.loc[te.index],p),4),
          "LogLoss",round(log_loss(y.loc[te.index],p),4),flush=True)
