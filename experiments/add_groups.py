import pandas as pd, numpy as np, lightgbm as lgb
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score
from features_all import load, FEATS35
engine=create_engine("sqlite:///twstock.db")
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
BASE=[c for c in FEATS35 if c not in REV+INST]
d=load("fwd60"); d=d[d.groupby("stock_no").cumcount()>=19].copy()
d["label"]=(d["fwd40"]>=0.20).astype(int)
# 現金流3
cf=pd.concat([pd.read_sql("SELECT * FROM cashflow",engine,parse_dates=["available_date"]),
              pd.read_sql("SELECT * FROM cashflow_otc",engine,parse_dates=["available_date"])])
cf["cfo_pretax"]=(cf["cfo_ttm"]/cf["pretax_ttm"]).clip(-5,5)
cf["accrual"]=((cf["pretax_ttm"]-cf["cfo_ttm"])/cf["pretax_ttm"].abs()).clip(-5,5)
cf["capex_cfo"]=(-cf["capex_ttm"]/cf["cfo_ttm"]).clip(-5,5)
d=pd.merge_asof(d.sort_values("date"),cf[["stock_no","available_date","cfo_pretax","accrual","capex_cfo"]].sort_values("available_date"),
                left_on="date",right_on="available_date",by="stock_no",direction="backward")
# 借券
sbl=pd.concat([pd.read_sql("SELECT date,stock_no,sbl_sell,sbl_balance FROM sbl_stock",engine,parse_dates=["date"]),
               pd.read_sql("SELECT date,stock_no,sbl_sell,sbl_balance FROM sbl_otc",engine,parse_dates=["date"])])
d=d.merge(sbl,on=["date","stock_no"],how="left")
d=d.sort_values(["stock_no","date"])
d["sbl_ratio"]=d["sbl_sell"]/d["volume"].replace(0,np.nan)
d["sbl_chg5"]=d.groupby("stock_no")["sbl_balance"].transform(lambda s:s/s.shift(5).replace(0,np.nan)-1)
# 集保
td=pd.read_sql("SELECT date,stock_no,big_pct,retail_pct FROM tdcc_weekly",engine,parse_dates=["date"])
d=pd.merge_asof(d.sort_values("date"),td.sort_values("date"),on="date",by="stock_no",direction="backward")
# 股本市值
sh=pd.concat([pd.read_sql("SELECT stock_no,shares FROM shares_outstanding",engine),
              pd.read_sql("SELECT stock_no,shares FROM shares_otc",engine)])
d=d.merge(sh,on="stock_no",how="left")
d["log_mktcap"]=np.log(d["close"]*d["shares"])
tr=d[d["date"]<"2026-01-01"]; te=d[d["date"]>="2026-01-01"].copy()
print("base",len(BASE),"rows",len(d),flush=True)
def run(name,feats):
    m=lgb.LGBMClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1)
    m.fit(tr[feats],tr["label"]); p=m.predict_proba(te[feats])[:,1]; te["p"]=p
    top=te[te["p"]>=te.groupby("date")["p"].transform(lambda s:s.quantile(0.9))]
    print(name,len(feats),"AUC",round(roc_auc_score(te["label"],p),4),
          "top10hit",round(top["label"].mean(),4),"top10fwd40",round(top["fwd40"].mean(),4),flush=True)
run("基準24",BASE)
run("+現金流",BASE+["cfo_pretax","accrual","capex_cfo"])
run("+借券",BASE+["sbl_ratio","sbl_chg5"])
run("+集保",BASE+["big_pct","retail_pct"])
run("+市值",BASE+["log_mktcap"])
