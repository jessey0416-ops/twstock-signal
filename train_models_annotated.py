# -*- coding: utf-8 -*-
"""
整理版 2026-12-27：短期資料準備（23特徵 df8）＋基準模型＋Q23 因子函數。
舊實驗段 E1–E94 移除，結果在實驗紀錄與想法佇列。
標籤：未來5日報酬>0；切分 2026-01-01；母體含ETF（E84 證明排除ETF較差）。
環境：Windows twstock-signal，互動視窗跑整支建 df8/best_cols/m。
"""
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier

SPLIT = "2026-01-01"

def make_lgbm():
    return LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42,
                          n_jobs=-1, verbose=-1)

engine = create_engine("sqlite:///twstock.db")
px = pd.read_sql("SELECT * FROM daily_price ORDER BY stock_no, date", engine)
px["date"] = pd.to_datetime(px["date"])
g = px.groupby("stock_no")["close"]
px["ret_1"] = g.pct_change(1)
px["ret_5"] = g.pct_change(5)
px["ret_20"] = g.pct_change(20)
px["ma5_bias"] = px["close"] / g.transform(lambda s: s.rolling(5).mean()) - 1
px["ma20_bias"] = px["close"] / g.transform(lambda s: s.rolling(20).mean()) - 1
px["vol_ratio"] = px["volume"] / px.groupby("stock_no")["volume"].transform(
    lambda s: s.rolling(20).mean())
px["volatility_20"] = px.groupby("stock_no")["ret_1"].transform(
    lambda s: s.rolling(20).std())
px["fwd_ret_5"] = g.shift(-5) / px["close"] - 1
px["label"] = (px["fwd_ret_5"] > 0).astype(int)
stock_cols = ["ret_1", "ret_5", "ret_20", "ma5_bias", "ma20_bias",
              "vol_ratio", "volatility_20"]
df = px.dropna(subset=stock_cols + ["fwd_ret_5"])
df = df[df["fwd_ret_5"].abs() <= 0.105 * 5]

inst = pd.read_sql("SELECT * FROM institutional_stock", engine)
inst["date"] = pd.to_datetime(inst["date"])
df3 = df.merge(inst, on=["date", "stock_no"], how="left")
for c in ["foreign", "trust", "dealer", "total"]:
    df3[f"{c}_ratio"] = df3[f"{c}_net"] / df3["volume"].replace(0, np.nan)
    df3[f"{c}_ratio5"] = df3.groupby("stock_no")[f"{c}_ratio"].transform(
        lambda s: s.rolling(5).sum())
inst_cols = [f"{c}_ratio" for c in ["foreign", "trust", "dealer", "total"]] + \
            [f"{c}_ratio5" for c in ["foreign", "trust", "dealer", "total"]]
df3 = df3.dropna(subset=inst_cols)

mg = pd.read_sql("SELECT * FROM margin_stock", engine)
mg["date"] = pd.to_datetime(mg["date"])
mg = mg.sort_values(["stock_no", "date"])
gm = mg.groupby("stock_no")
mg["margin_chg5"] = gm["margin_balance"].transform(lambda s: s / s.shift(5) - 1)
mg["short_chg5"] = gm["short_balance"].transform(
    lambda s: s / s.shift(5).replace(0, np.nan) - 1)
mg_cols = ["margin_chg5", "short_chg5"]
df5 = df3.merge(mg[["date", "stock_no"] + mg_cols],
                on=["date", "stock_no"], how="left")
df5[mg_cols] = df5[mg_cols].fillna(0)

rank_src = ["ret_5", "ret_20", "dealer_ratio5", "trust_ratio5",
            "foreign_ratio5", "volatility_20"]
rank_cols = [c + "_rank" for c in rank_src]
df8 = df5.copy()
for c in rank_src:
    df8[c + "_rank"] = df8.groupby("date")[c].rank(pct=True)
best_cols = stock_cols + inst_cols + mg_cols + rank_cols  # 23特徵
print("df8", df8.shape, df8["date"].max())

tr, te = df8[df8["date"] < SPLIT], df8[df8["date"] >= SPLIT]
m = make_lgbm()
m.fit(tr[best_cols], tr["label"])
print("base23 AUC", round(roc_auc_score(
    te["label"], m.predict_proba(te[best_cols])[:, 1]), 4),
    "train", len(tr), "test", len(te))

# Q23 因子（候選池，未定版；E89–E94）
def add_q23(d):
    d = d.sort_values(["stock_no", "date"]).copy()
    d["illiq21"] = (d["ret_1"].abs() / (d["close"] * d["volume"]))
    d["illiq21"] = d.groupby("stock_no")["illiq21"].transform(
        lambda s: s.rolling(21).mean())
    d["high52w"] = d["close"] / d.groupby("stock_no")["close"].transform(
        lambda s: s.rolling(252).max())
    d["mkt_ret"] = d.groupby("date")["ret_1"].transform("mean")
    def beta252(g):
        return -g["ret_1"].rolling(252).cov(g["mkt_ret"]) / \
                g["mkt_ret"].rolling(252).var()
    d["bab"] = d.groupby("stock_no", group_keys=False).apply(
        beta252, include_groups=False)
    d["retskew"] = -d.groupby("stock_no")["ret_1"].transform(
        lambda s: s.rolling(60).skew())
    for c in ["illiq21", "high52w", "bab", "retskew"]:
        d[c] = d.groupby("date")[c].transform(
            lambda s: (s - s.mean()) / s.std())
    return d
