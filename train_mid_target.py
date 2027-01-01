import pandas as pd, numpy as np
import lightgbm as lgb
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score

engine = create_engine("sqlite:///twstock.db")
px = pd.concat([pd.read_sql("SELECT date,stock_no,open,high,low,close,volume FROM daily_price", engine, parse_dates=["date"]),
                pd.read_sql("SELECT date,stock_no,open,high,low,close,volume FROM daily_price_otc", engine, parse_dates=["date"])])
inst = pd.concat([pd.read_sql("SELECT date,stock_no,foreign_net,trust_net,dealer_net,total_net FROM institutional_stock", engine, parse_dates=["date"]),
                  pd.read_sql("SELECT * FROM institutional_otc", engine, parse_dates=["date"])])
mg = pd.concat([pd.read_sql("SELECT date,stock_no,margin_balance,short_balance FROM margin_stock", engine, parse_dates=["date"]),
                pd.read_sql("SELECT * FROM margin_otc", engine, parse_dates=["date"])])
df = px.sort_values(["stock_no", "date"]).copy()
g = df.groupby("stock_no")
for n in [1, 5, 20, 60]:
    df[f"ret_{n}"] = g["close"].pct_change(n)
for n in [5, 20, 60]:
    df[f"ma{n}_bias"] = df["close"] / g["close"].transform(lambda s: s.rolling(n).mean()) - 1
    df[f"volatility_{n}"] = g["ret_1"].transform(lambda s: s.rolling(n).std()) if n != 5 else np.nan
df["vol_ratio"] = df["volume"] / g["volume"].transform(lambda s: s.rolling(20).mean())
df["dist_high60"] = df["close"] / g["high"].transform(lambda s: s.rolling(60).max()) - 1
lo60 = g["low"].transform(lambda s: s.rolling(60).min()); hi60 = g["high"].transform(lambda s: s.rolling(60).max())
df["range_pos60"] = (df["close"] - lo60) / (hi60 - lo60)
delta = g["close"].diff()
gain = delta.clip(lower=0); loss = -delta.clip(upper=0)
df["rsi14"] = 100 - 100 / (1 + gain.groupby(df["stock_no"]).transform(lambda s: s.rolling(14).mean()) /
                           loss.groupby(df["stock_no"]).transform(lambda s: s.rolling(14).mean()))
df["obv"] = (np.sign(df["ret_1"].fillna(0)) * df["volume"]).groupby(df["stock_no"]).cumsum()
df["obv_slope"] = df.groupby("stock_no")["obv"].transform(lambda s: s.rolling(20).mean().diff(5)) / \
                  g["volume"].transform(lambda s: s.rolling(20).mean())
df["gap"] = df["open"] / g["close"].shift(1) - 1
df["vol_z"] = (df["volume"] - g["volume"].transform(lambda s: s.rolling(20).mean())) / \
              g["volume"].transform(lambda s: s.rolling(20).std())
df = df.merge(inst, on=["date", "stock_no"], how="left")
for c in ["foreign", "trust", "dealer", "total"]:
    df[f"{c}_ratio"] = df[f"{c}_net"] / df["volume"].replace(0, np.nan)
    df[f"{c}_ratio5"] = df.groupby("stock_no")[f"{c}_ratio"].transform(lambda s: s.rolling(5).sum())
df = df.merge(mg, on=["date", "stock_no"], how="left")
df["margin_chg5"] = df.groupby("stock_no")["margin_balance"].transform(lambda s: s / s.shift(5) - 1)
df["short_chg5"] = df.groupby("stock_no")["short_balance"].transform(lambda s: s / s.shift(5).replace(0, np.nan) - 1)
df[["margin_chg5", "short_chg5"]] = df[["margin_chg5", "short_chg5"]].fillna(0)
for c in ["ret_5", "ret_20", "dealer_ratio5", "trust_ratio5", "foreign_ratio5", "volatility_20"]:
    df[f"{c}_rank"] = df.groupby("date")[c].rank(pct=True)
for n in [40,60]:
    df[f"fwd_ret_{n}"] = df.groupby("stock_no")["close"].transform(lambda s, n=n: s.shift(-n) / s - 1)
feats = ["ret_1", "ret_5", "ret_20", "ret_60", "ma5_bias", "ma20_bias", "ma60_bias",
         "vol_ratio", "volatility_20", "volatility_60", "dist_high60", "range_pos60",
         "rsi14", "obv_slope", "gap", "vol_z",
         "foreign_ratio", "foreign_ratio5", "trust_ratio", "trust_ratio5",
         "dealer_ratio", "dealer_ratio5", "total_ratio", "total_ratio5",
         "margin_chg5", "short_chg5",
         "ret_5_rank", "ret_20_rank", "dealer_ratio5_rank", "trust_ratio5_rank",
         "foreign_ratio5_rank", "volatility_20_rank"]
inst_cols = [c for c in feats if "ratio" in c and "rank" not in c]
d = df.dropna(subset=inst_cols + ["fwd_ret_40","fwd_ret_60"]).copy()
d = d[~d["stock_no"].str.startswith("00")]
for n in [40,60]:
    d["label"] = (d[f"fwd_ret_{n}"] >= 0.20).astype(int)
    tr = d[d["date"] < "2026-01-01"]; te = d[d["date"] >= "2026-01-01"].copy()
    m = lgb.LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    m.fit(tr[feats], tr["label"])
    te["p"] = m.predict_proba(te[feats])[:, 1]
    top = te[te["p"] >= te.groupby("date")["p"].transform(lambda s: s.quantile(0.9))]
    print(n, "rows", len(d), "label", round(d["label"].mean(),4),
          "AUC", round(roc_auc_score(te["label"], te["p"]),4),
          "top10 hit", round(top["label"].mean(),4),
          "top10 fwd", round(top[f"fwd_ret_{n}"].mean(),4))
