import pandas as pd, numpy as np
from sqlalchemy import create_engine
engine = create_engine("sqlite:///twstock.db")
exec(open("train_all_target.py").read().split("feats =")[0].replace(
    'df["fwd_ret_10"] = df.groupby("stock_no")["close"].transform(lambda s: s.shift(-10) / s - 1)\ndf["label"] = (df["fwd_ret_10"] >= 0.10).astype(int)', ""))
rev = pd.concat([pd.read_sql("SELECT stock_no,available_date,yoy_pct,mom_pct,cum_yoy_pct FROM monthly_revenue", engine, parse_dates=["available_date"]),
                 pd.read_sql("SELECT stock_no,available_date,yoy_pct,mom_pct,cum_yoy_pct FROM monthly_revenue_otc", engine, parse_dates=["available_date"])])
rev = rev.rename(columns={"yoy_pct":"rev_yoy","mom_pct":"rev_mom","cum_yoy_pct":"rev_cum_yoy"})
for c in ["rev_yoy","rev_mom","rev_cum_yoy"]: rev[c]=rev[c].clip(-200,200)
df = pd.merge_asof(df.sort_values("date"), rev.sort_values("available_date"),
                   left_on="date", right_on="available_date", by="stock_no", direction="backward")
df[["rev_yoy","rev_mom","rev_cum_yoy"]] = df[["rev_yoy","rev_mom","rev_cum_yoy"]].fillna(0)
for n in [5,20,40,60]:
    df[f"fwd{n}"] = df.groupby("stock_no")["close"].transform(lambda s,n=n: s.shift(-n)/s-1)
df["mkt40"] = df.groupby("date")["fwd40"].transform("mean")
FEATS35 = ["ret_1","ret_5","ret_20","ret_60","ma5_bias","ma20_bias","ma60_bias","vol_ratio",
 "volatility_20","volatility_60","dist_high60","range_pos60","rsi14","obv_slope","gap","vol_z",
 "foreign_ratio","foreign_ratio5","trust_ratio","trust_ratio5","dealer_ratio","dealer_ratio5",
 "total_ratio","total_ratio5","margin_chg5","short_chg5","ret_5_rank","ret_20_rank",
 "dealer_ratio5_rank","trust_ratio5_rank","foreign_ratio5_rank","volatility_20_rank",
 "rev_yoy","rev_mom","rev_cum_yoy"]
INST = [c for c in FEATS35 if "ratio" in c and "rank" not in c]
def load(label_col):
    d = df.dropna(subset=INST+[label_col]).copy()
    return d[~d["stock_no"].str.startswith("00")]
