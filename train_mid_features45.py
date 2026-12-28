# -*- coding: utf-8 -*-
"""
整理版 2026-12-27 v2：中期資料準備（dfm 排除ETF/低價股、併月營收）
＋E88 現金流三特徵 d（2025-05-16後）＋mid29 基準與匯出＋Q23 因子函數。
舊實驗段 E52–E94b 移除，結果在實驗紀錄與想法佇列。
標籤 y_mid：未來40日報酬 > 當日全市場平均；切分 2026-01-01；seed 42。
環境：Windows twstock-signal，互動視窗跑整支建 dfm/d/mid29。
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

pxm = px.sort_values(["stock_no", "date"]).copy()
pxm["fwd_40"] = pxm.groupby("stock_no")["close"].shift(-40) / pxm["close"] - 1
dfm = df8.merge(pxm[["stock_no", "date", "fwd_40"]],
                on=["stock_no", "date"], how="left")
rev = pd.read_sql("SELECT * FROM monthly_revenue", engine)
rev["available_date"] = pd.to_datetime(rev["available_date"])
rev = rev.sort_values("available_date").rename(
    columns={"yoy_pct": "rev_yoy", "mom_pct": "rev_mom",
             "cum_yoy_pct": "rev_cum_yoy"})
rev_cols = ["rev_yoy", "rev_mom", "rev_cum_yoy"]
for c in rev_cols:
    rev[c] = rev[c].clip(-200, 200)
dfm = pd.merge_asof(dfm.sort_values("date"),
                    rev[["available_date", "stock_no"] + rev_cols],
                    left_on="date", right_on="available_date",
                    by="stock_no", direction="backward")
dfm[rev_cols] = dfm[rev_cols].fillna(0)
mid26 = best_cols + rev_cols
dfm = dfm[dfm["stock_no"].str.fullmatch(r"\d{4}")]
dfm = dfm[~dfm["stock_no"].str.startswith("00")]
dfm = dfm[dfm["close"] >= 10]
print("dfm", dfm.shape, dfm["date"].max())

cf = pd.read_sql("SELECT stock_no, available_date, pretax_ttm, cfo_ttm, capex_ttm FROM cashflow", engine)
cf = cf.rename(columns={"available_date": "cf_date"})
cf["cf_date"] = pd.to_datetime(cf["cf_date"])
d = dfm.drop(columns=["available_date"]).copy()
d["date"] = pd.to_datetime(d["date"])
d = d.sort_values("date")
d = pd.merge_asof(d, cf.sort_values("cf_date"), left_on="date",
                  right_on="cf_date", by="stock_no", direction="backward")
d["cfo_pretax"] = (d["cfo_ttm"] / d["pretax_ttm"].replace(0, np.nan)).clip(-5, 5)
d["accrual"] = ((d["pretax_ttm"] - d["cfo_ttm"])
                / d["pretax_ttm"].abs().replace(0, np.nan)).clip(-5, 5)
d["capex_cfo"] = (-d["capex_ttm"] / d["cfo_ttm"].replace(0, np.nan)).clip(-5, 5)
d["y_mid"] = (d["fwd_40"] > d.groupby("date")["fwd_40"].transform("mean")).astype(float)
d.loc[d["fwd_40"].isna(), "y_mid"] = np.nan
mid29 = mid26 + ["cfo_pretax", "accrual", "capex_cfo"]
d = d[d["date"] >= "2025-05-16"].dropna(subset=["y_mid"])
print("d", d.shape, "y_mid mean", round(d["y_mid"].mean(), 4))

tr, te = d[d["date"] < SPLIT], d[d["date"] >= SPLIT]
m = make_lgbm()
m.fit(tr[mid29], tr["y_mid"])
print("mid29 AUC", round(roc_auc_score(
    te["y_mid"], m.predict_proba(te[mid29])[:, 1]), 4),
    "train", len(tr), "test", len(te))

# mid29 全資料重訓匯出（雲端驗證閘門用）
m29 = make_lgbm()
m29.fit(d[mid29], d["y_mid"])
m29.booster_.save_model("mid29_model.txt")
latest = d[d["date"] == d["date"].max()].copy()
latest["score"] = m29.predict_proba(latest[mid29])[:, 1]
latest[["date", "stock_no", "score"]].to_csv("mid29_scores.csv", index=False)
latest[["stock_no"] + mid29].to_csv("mid29_features.csv", index=False)
print("mid29 export", latest["date"].max(), len(latest))

# Q23 因子（候選池，未定版；E89b–E94b）在 dfm 全歷史算好併回 d
def add_q23_mid():
    h = dfm.sort_values(["stock_no", "date"]).copy()
    h["illiq21"] = (h["ret_1"].abs() / (h["close"] * h["volume"]))
    h["illiq21"] = h.groupby("stock_no")["illiq21"].transform(
        lambda s: s.rolling(21).mean())
    h["high52w"] = h["close"] / h.groupby("stock_no")["close"].transform(
        lambda s: s.rolling(252).max())
    h["mkt_ret"] = h.groupby("date")["ret_1"].transform("mean")
    def beta252(g):
        return -g["ret_1"].rolling(252).cov(g["mkt_ret"]) / \
                g["mkt_ret"].rolling(252).var()
    h["bab"] = h.groupby("stock_no", group_keys=False).apply(
        beta252, include_groups=False)
    h["retskew"] = -h.groupby("stock_no")["ret_1"].transform(
        lambda s: s.rolling(60).skew())
    for c in ["illiq21", "high52w", "bab", "retskew"]:
        h[c] = h.groupby("date")[c].transform(
            lambda s: (s - s.mean()) / s.std())
    base = d.drop(columns=[c for c in d.columns
                           if c.startswith(("illiq21", "high52w",
                                            "bab", "retskew"))])
    return base.merge(
        h[["stock_no", "date", "illiq21", "high52w", "bab", "retskew"]],
        on=["stock_no", "date"], how="left")

# 階段4 事實包 v1
def fact_pack(stock_no):
    row = dfm[dfm["stock_no"] == stock_no].sort_values("date").iloc[-1]
    return {"stock_no": stock_no, "date": str(row["date"].date()),
            "close": float(row["close"]),
            "ret_5": round(float(row["ret_5"]), 4),
            "ret_20": round(float(row["ret_20"]), 4),
            "foreign_ratio5": round(float(row["foreign_ratio5"]), 4),
            "trust_ratio5": round(float(row["trust_ratio5"]), 4),
            "rev_yoy": float(row["rev_yoy"])}
print(fact_pack("2330"))

# E102 更新頻率
def wf(freq):
    cuts = pd.date_range("2026-01-01", "2026-12-31", freq=freq)
    aucs, tops = [], []
    for i in range(len(cuts) - 1):
        tr = d[d["date"] < cuts[i]]
        te = d[(d["date"] >= cuts[i]) & (d["date"] < cuts[i+1])]
        if len(te) == 0: continue
        m = make_lgbm(); m.fit(tr[mid29], tr["y_mid"])
        p = m.predict_proba(te[mid29])[:, 1]
        aucs.append(roc_auc_score(te["y_mid"], p))
        te = te.assign(p=p)
        top = te[te.groupby("date")["p"].rank(pct=True) >= 0.9]
        tops.append(top["fwd_40"].mean())
    return round(np.mean(aucs), 4), round(np.mean(tops) * 100, 2)
print("yearly", wf("YS"))
print("quarterly", wf("QS"))
print("monthly", wf("MS"))

tr = d[d["date"] < "2026-01-01"]; te = d[d["date"] >= "2026-01-01"]
m = make_lgbm(); m.fit(tr[mid29], tr["y_mid"])
p = m.predict_proba(te[mid29])[:, 1]
print("yearly AUC", round(roc_auc_score(te["y_mid"], p), 4))
te = te.assign(p=p)
print("top10", round(te[te.groupby("date")["p"].rank(pct=True) >= 0.9]["fwd_40"].mean()*100, 2))

# E103 訓練窗
def wf_win(months):
    cuts = pd.date_range("2026-01-01", "2026-12-31", freq="QS")
    aucs, tops = [], []
    for i in range(len(cuts) - 1):
        start = cuts[i] - pd.DateOffset(months=months) if months else d["date"].min()
        tr = d[(d["date"] >= start) & (d["date"] < cuts[i])]
        te = d[(d["date"] >= cuts[i]) & (d["date"] < cuts[i+1])]
        if len(te) == 0 or len(tr) < 10000: continue
        m = make_lgbm(); m.fit(tr[mid29], tr["y_mid"])
        p = m.predict_proba(te[mid29])[:, 1]
        aucs.append(roc_auc_score(te["y_mid"], p))
        te = te.assign(p=p)
        tops.append(te[te.groupby("date")["p"].rank(pct=True) >= 0.9]["fwd_40"].mean())
    return round(np.mean(aucs), 4), round(np.mean(tops) * 100, 2)
print("expanding", wf_win(0))
print("6m", wf_win(6))
print("12m", wf_win(12))