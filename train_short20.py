import pandas as pd, numpy as np
import lightgbm as lgb
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score

engine = create_engine("sqlite:///twstock.db")
px = pd.concat([pd.read_sql("SELECT date,stock_no,close,volume FROM daily_price", engine, parse_dates=["date"]),
                pd.read_sql("SELECT date,stock_no,close,volume FROM daily_price_otc", engine, parse_dates=["date"])])
inst = pd.concat([pd.read_sql("SELECT date,stock_no,foreign_net,trust_net,dealer_net,total_net FROM institutional_stock", engine, parse_dates=["date"]),
                  pd.read_sql("SELECT * FROM institutional_otc", engine, parse_dates=["date"])])
mg = pd.concat([pd.read_sql("SELECT date,stock_no,margin_balance,short_balance FROM margin_stock", engine, parse_dates=["date"]),
                pd.read_sql("SELECT * FROM margin_otc", engine, parse_dates=["date"])])
df = px.sort_values(["stock_no", "date"]).copy()
g = df.groupby("stock_no")
df["ret_1"] = g["close"].pct_change()
df["ret_5"] = g["close"].pct_change(5)
df["ret_20"] = g["close"].pct_change(20)
df["ma5_bias"] = df["close"] / g["close"].transform(lambda s: s.rolling(5).mean()) - 1
df["ma20_bias"] = df["close"] / g["close"].transform(lambda s: s.rolling(20).mean()) - 1
df["vol_ratio"] = df["volume"] / g["volume"].transform(lambda s: s.rolling(20).mean())
df["volatility_20"] = g["ret_1"].transform(lambda s: s.rolling(20).std())
df = df.merge(inst, on=["date", "stock_no"], how="left")
for c in ["foreign", "trust", "dealer", "total"]:
    df[f"{c}_ratio"] = df[f"{c}_net"] / df["volume"].replace(0, np.nan)
    df[f"{c}_ratio5"] = df.groupby("stock_no")[f"{c}_ratio"].transform(lambda s: s.rolling(5).sum())
df = df.merge(mg, on=["date", "stock_no"], how="left")
df["margin_chg5"] = df.groupby("stock_no")["margin_balance"].transform(lambda s: s / s.shift(5) - 1)
df["short_chg5"] = df.groupby("stock_no")["short_balance"].transform(
    lambda s: s / s.shift(5).replace(0, np.nan) - 1)
df[["margin_chg5", "short_chg5"]] = df[["margin_chg5", "short_chg5"]].fillna(0)
for c in ["ret_5", "ret_20", "dealer_ratio5", "trust_ratio5", "foreign_ratio5", "volatility_20"]:
    df[f"{c}_rank"] = df.groupby("date")[c].rank(pct=True)
df["fwd_ret_5"] = df.groupby("stock_no")["close"].transform(lambda s: s.shift(-5) / s - 1)
df["fwd_ret_20"] = df.groupby("stock_no")["close"].transform(lambda s: s.shift(-20) / s - 1)

feats = ["ret_1", "ret_5", "ret_20", "ma5_bias", "ma20_bias", "vol_ratio", "volatility_20",
         "foreign_ratio", "foreign_ratio5", "trust_ratio", "trust_ratio5",
         "dealer_ratio", "dealer_ratio5", "total_ratio", "total_ratio5",
         "margin_chg5", "short_chg5",
         "ret_5_rank", "ret_20_rank", "dealer_ratio5_rank", "trust_ratio5_rank",
         "foreign_ratio5_rank", "volatility_20_rank"]
inst_cols = [c for c in feats if "ratio" in c and "rank" not in c]
d = df.dropna(subset=inst_cols + ["fwd_ret_5","fwd_ret_20"]).copy()
d = d[~d["stock_no"].str.startswith("00")]
for lab in ["fwd_ret_5","fwd_ret_20"]:
    d["label"] = (d[lab] > 0).astype(int)
    tr = d[d["date"] < "2026-01-01"]; te = d[d["date"] >= "2026-01-01"].copy()
    m = lgb.LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    m.fit(tr[feats], tr["label"])
    te["p"] = m.predict_proba(te[feats])[:, 1]
    top = te[te["p"] >= te.groupby("date")["p"].transform(lambda s: s.quantile(0.9))]
    print(lab, "rows", len(d), "AUC", round(roc_auc_score(te["label"], te["p"]),4),
          "top10 fwd5", round(top["fwd_ret_5"].mean(),4),
          "top10 fwd20", round(top["fwd_ret_20"].mean(),4))
