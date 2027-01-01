import lightgbm as lgb, sqlite3
from features_all import df, FEATS35, INST
REV=["rev_yoy","rev_mom","rev_cum_yoy"]
INST2=[c for c in FEATS35 if "ratio" in c and "rank" not in c and c!="vol_ratio"]
FEATS=[c for c in FEATS35 if c not in REV+INST2]
d=df.dropna(subset=INST).copy()
d=d[~d["stock_no"].str.startswith("00")]
latest=d["date"].max(); cur=d[d["date"]==latest].copy()
for name in ["win","20d","40d","60d"]:
    m=lgb.Booster(model_file=f"new_{name}_model.txt")
    cur[f"new_{name}_score"]=m.predict(cur[FEATS])
out=cur[["stock_no","date","new_win_score","new_20d_score","new_40d_score","new_60d_score"]]
out.to_sql("scores_new",sqlite3.connect("twstock_demo.db"),if_exists="replace",index=False)
print(latest,len(out))
