# -*- coding: utf-8 -*-
"""
整理版 2026-12-23：舊實驗段（E52掃描/E53消融/E54回測/E55組消融/E56 drop-one）已移除，只保留資料準備與最新瘦身驗證；舊結果在實驗紀錄 E52–E56。
TWStockSignal 中期策略模型（2026-12-23 起）
標籤：未來 40 個交易日報酬 > 0；時間切分 2026-01-01，purge 40 天。
只含資料準備（價量/法人/融資/排名 23 特徵）與中期實驗，
短期實驗在 train_models_annotated.py，不重跑。
"""
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier

SPLIT = "2026-01-01"
RUN_ABLATION = False  # 資料準備段內的舊消融，不跑

def make_lgbm():
    return LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42,
                          n_jobs=-1, verbose=-1)

# ============================================================
# 1. 資料載入與價量特徵（階段 2 起點）
#    特徵只用當天以前資料；shift(-5) 只准用在標籤，防洩漏。
# ============================================================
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
# 標籤：未來 5 日報酬；極端值（除權息/ETF 分割假報酬）之後過濾
px["fwd_ret_5"] = g.shift(-5) / px["close"] - 1
px["label"] = (px["fwd_ret_5"] > 0).astype(int)

stock_cols = ["ret_1", "ret_5", "ret_20", "ma5_bias", "ma20_bias",
              "vol_ratio", "volatility_20"]
df = px.dropna(subset=stock_cols + ["fwd_ret_5"])
df = df[df["fwd_ret_5"].abs() <= 0.105 * 5]   # 排除假報酬列
train, test = df[df["date"] < SPLIT], df[df["date"] >= SPLIT]
print("train", len(train), "test", len(test))

# ============================================================
# 3. E5 三大法人個股買賣超特徵（新資訊來源，+0.0168）
#    原始股數不能直接當特徵：除以成交量正規化 + 5 日累計。
#    注意：T86 收盤後公布，回測進場要用隔日價格。
# ============================================================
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
print(len(df3))
if RUN_ABLATION:
    m = run_ablation(df3, [("stock", stock_cols),
                           ("stock+inst", stock_cols + inst_cols)])
    imp = pd.Series(m.feature_importances_, index=stock_cols + inst_cols)
    print((imp / imp.sum()).sort_values(ascending=False).to_string())
    # 特徵重要度只供參考，消融才是判準（E2 溫度特徵教訓）

# ============================================================
# 5. E7 融資融券個股特徵（新資訊來源，+0.0026 保留）
#    融券餘額多為 0 造成 NaN：填 0 不丟樣本（沒變化本身是資訊）。
#    原 margin_use 用全期間平均量含未來資料，已刪除勿用。
# ============================================================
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
print(len(df5))
if RUN_ABLATION:
    run_ablation(df5, [("stock+inst", stock_cols + inst_cols),
                       ("stock+inst+margin", stock_cols + inst_cols + mg_cols)])

# ============================================================
# 8. E10 橫截面排名特徵（相對強弱新視角，+0.0013 保留）
#    當日全市場百分位；最佳組合 23 特徵 AUC 0.5429 定版。
# ============================================================
rank_src = ["ret_5", "ret_20", "dealer_ratio5", "trust_ratio5",
            "foreign_ratio5", "volatility_20"]
rank_cols = [c + "_rank" for c in rank_src]
df8 = df5.copy()
for c in rank_src:
    df8[c + "_rank"] = df8.groupby("date")[c].rank(pct=True)
print(len(df8))
best_cols = stock_cols + inst_cols + mg_cols + rank_cols   # 23 特徵
if RUN_ABLATION:
    run_ablation(df8, [("base", base_cols), ("base+rank", best_cols)])

# 基準模型（後續回測/校準/MLflow 共用）
tr, te = df8[df8["date"] < SPLIT], df8[df8["date"] >= SPLIT]
m = make_lgbm()
m.fit(tr[best_cols], tr["label"])



# ============================================================
# 中期相對標籤模型：最新一期頂組名單
# ============================================================
pxm = px.sort_values(["stock_no", "date"]).copy()
pxm["fwd_40"] = (pxm.groupby("stock_no")["close"].shift(-40)
                 / pxm["close"] - 1)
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
mid_cols = best_cols + rev_cols


pxf = px.sort_values(["stock_no", "date"]).copy()
gf = pxf.groupby("stock_no")["close"]
for n in [5, 10, 20, 40]:
    pxf[f"fwd_{n}"] = gf.shift(-n) / pxf["close"] - 1
dfm = dfm.merge(pxf[["stock_no", "date", "fwd_5", "fwd_10",
                     "fwd_20", "fwd_40"]],
                on=["stock_no", "date"], how="left",
                suffixes=("", "_new"))
for c in ["fwd_5", "fwd_10", "fwd_20", "fwd_40"]:
    if c + "_new" in dfm.columns:
        dfm[c] = dfm[c + "_new"]
dfm = dfm[dfm["stock_no"].str.fullmatch(r"\d{4}")]
dfm = dfm[~dfm["stock_no"].str.startswith("00")]
dfm = dfm[dfm["close"] >= 10]
split_ts = pd.Timestamp(SPLIT)


d0 = dfm.dropna(subset=["fwd_5", "fwd_10", "fwd_20", "fwd_40"]).copy()
for n in [5, 10, 20, 40]:
    d0 = d0[d0[f"fwd_{n}"].abs() <= 0.105 * n]

# E55 extra 特徵
px2 = px.sort_values(["stock_no", "date"]).copy()
g2 = px2.groupby("stock_no")
px2["ret_60"] = g2["close"].pct_change(60)
px2["ma60_bias"] = px2["close"] / g2["close"].transform(lambda s: s.rolling(60).mean()) - 1
px2["volatility_60"] = g2["ret_1"].transform(lambda s: s.rolling(60).std())
px2["dist_high60"] = px2["close"] / g2["close"].transform(lambda s: s.rolling(60).max()) - 1
hi60 = g2["close"].transform(lambda s: s.rolling(60).max())
lo60 = g2["close"].transform(lambda s: s.rolling(60).min())
px2["range_pos60"] = (px2["close"] - lo60) / (hi60 - lo60)
delta = g2["close"].diff()
gain = delta.clip(lower=0).groupby(px2["stock_no"]).transform(lambda s: s.rolling(14).mean())
loss = (-delta.clip(upper=0)).groupby(px2["stock_no"]).transform(lambda s: s.rolling(14).mean())
px2["rsi14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
px2["obv"] = (np.sign(px2["ret_1"].fillna(0)) * px2["volume"]).groupby(px2["stock_no"]).cumsum()
px2["obv_slope"] = px2.groupby("stock_no")["obv"].pct_change(20)
px2["gap"] = px2["open"] / g2["close"].shift(1) - 1
vol_ma = g2["volume"].transform(lambda s: s.rolling(20).mean())
vol_sd = g2["volume"].transform(lambda s: s.rolling(20).std())
px2["vol_z"] = (px2["volume"] - vol_ma) / vol_sd
extra_cols = ["ret_60", "ma60_bias", "volatility_60", "dist_high60",
              "range_pos60", "rsi14", "obv_slope", "gap", "vol_z"]
d = d0.merge(px2[["stock_no", "date"] + extra_cols],
             on=["stock_no", "date"], how="left")
d["y"] = (d["fwd_10"] >= 0.10).astype(int)
tr = d[d["date"] < split_ts - pd.Timedelta(days=60)]
te0 = d[d["date"] >= split_ts]
price12 = stock_cols + ["ret_60", "ma60_bias", "volatility_60",
                        "dist_high60", "range_pos60"]
tech4 = ["rsi14", "obv_slope", "gap", "vol_z"]
full_cols = price12 + tech4 + inst_cols + mg_cols + rank_cols + rev_cols

def eval_cols(cols):
    m = make_lgbm()
    m.fit(tr[cols], tr["y"])
    te = te0.copy()
    te["prob"] = m.predict_proba(te[cols])[:, 1]
    auc = roc_auc_score(te["y"], te["prob"])
    te["rank_pct"] = te.groupby("date")["prob"].rank(pct=True)
    top = te[te["rank_pct"] >= 0.9]
    return auc, top["fwd_20"].mean()

# E56 瘦身驗證
auc, top = eval_cols(full_cols)
print("full35", len(full_cols), round(auc, 4), round(top, 4))
drop6 = ["ma5_bias", "volatility_20", "volatility_60",
         "trust_ratio", "ret_5_rank", "rev_yoy"]
slim_cols = [c for c in full_cols if c not in drop6]
auc, top = eval_cols(slim_cols)
print("slim29", len(slim_cols), round(auc, 4), round(top, 4))

# E57 達標模型 35 特徵回測（持有20日、每日換1/20、成本0.38%）
m = make_lgbm()
m.fit(tr[full_cols], tr["y"])
te = te0.copy()
te["prob"] = m.predict_proba(te[full_cols])[:, 1]
te["rank_pct"] = te.groupby("date")["prob"].rank(pct=True)
top = te[te["rank_pct"] >= 0.9]
bot = te[te["rank_pct"] <= 0.1]
pxb = px.sort_values(["stock_no", "date"]).copy()
pxb["ret_1d"] = pxb.groupby("stock_no")["close"].pct_change()
pxb = pxb[pxb["ret_1d"].abs() <= 0.6]
ret_pivot = pxb.pivot(index="date", columns="stock_no", values="ret_1d")
dates = list(ret_pivot.index)
date_pos = {d: i for i, d in enumerate(dates)}
def cohort(sel):
    daily = {}
    for d, grp in sel.groupby("date"):
        i = date_pos.get(pd.Timestamp(d))
        if i is None:
            continue
        stocks = [s for s in grp["stock_no"] if s in ret_pivot.columns]
        for k in range(2, 22):
            if i + k >= len(dates):
                break
            r = ret_pivot.iloc[i + k][stocks].mean()
            if pd.notna(r):
                daily.setdefault(dates[i + k], []).append(r / 20)
    return pd.Series({d: np.sum(v) for d, v in daily.items()}).sort_index()
s_top, s_bot = cohort(top), cohort(bot)
for name, s in [("target35_long", s_top - 0.0038 / 20),
                ("target35_ls", s_top - s_bot - 0.0076 / 20)]:
    total = (1 + s).prod() - 1
    sharpe = s.mean() / s.std() * np.sqrt(252)
    dd = ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()
    print(name, "total", round(total, 4), "sharpe", round(sharpe, 3),
          "maxdd", round(dd, 4), "days", len(s))
s_top.to_csv("target_daily.csv", header=["ret"])
print("saved target", len(s_top))

# 達標策略最新頂組名單
latest = d["date"].max()
day = d[d["date"] == latest].copy()
day["prob"] = m.predict_proba(day[full_cols])[:, 1]
top30 = day.nlargest(30, "prob")[["stock_no", "close", "prob"]]
print("date", latest.date())
print(top30.to_string(index=False))

# E60 Rank IC + Tradability Mask（達標模型）
from scipy.stats import spearmanr
te = te0.copy()
te["prob"] = m.predict_proba(te[full_cols])[:, 1]
ics = []
for dte, grp in te.groupby("date"):
    if len(grp) > 50:
        ic, _ = spearmanr(grp["prob"], grp["fwd_20"])
        ics.append(ic)
ics = pd.Series(ics)
print("RankIC mean", round(ics.mean(), 4),
      "ICIR", round(ics.mean() / ics.std(), 3),
      "pos_ratio", round((ics > 0).mean(), 3), "days", len(ics))

# Mask：漲跌停（|ret_1|>=9.5%）、低量（vol_ratio 極低代理）、低價
te["rank_pct"] = te.groupby("date")["prob"].rank(pct=True)
top_all = te[te["rank_pct"] >= 0.9]
mask = (te["ret_1"].abs() < 0.095) & (te["close"] >= 10)
top_mask = te[mask & (te["rank_pct"] >= 0.9)]
print("top_all", len(top_all), round(top_all["fwd_20"].mean(), 4))
print("top_mask", len(top_mask), round(top_mask["fwd_20"].mean(), 4))

# E61 mask-first：漲跌停價先遮罩再算 rolling 特徵
pxm = px.sort_values(["stock_no", "date"]).copy()
ret_raw = pxm.groupby("stock_no")["close"].pct_change()
pxm["tradable"] = ret_raw.abs() < 0.098
pxm["close_m"] = pxm["close"].where(pxm["tradable"])
gm = pxm.groupby("stock_no")["close_m"]
pxm["ret_5_m"] = gm.pct_change(5)
pxm["ret_20_m"] = gm.pct_change(20)
pxm["ma20_bias_m"] = pxm["close_m"] / gm.transform(
    lambda s: s.rolling(20).mean()) - 1
pxm["volatility_20_m"] = pxm.groupby("stock_no")["ret_1"].transform(
    lambda s: s.where(pxm.loc[s.index, "tradable"]).rolling(20).std())
mask_cols = ["ret_5_m", "ret_20_m", "ma20_bias_m", "volatility_20_m"]
d2 = d.merge(pxm[["stock_no", "date"] + mask_cols],
             on=["stock_no", "date"], how="left")
for c in mask_cols:
    d2[c] = d2[c].replace([np.inf, -np.inf], np.nan).fillna(0)
swap = {"ret_5": "ret_5_m", "ret_20": "ret_20_m",
        "ma20_bias": "ma20_bias_m",
        "volatility_20": "volatility_20_m"}
cols_mask = [swap.get(c, c) for c in full_cols]
tr2 = d2[d2["date"] < split_ts - pd.Timedelta(days=60)]
te2 = d2[d2["date"] >= split_ts].copy()
m2 = make_lgbm()
m2.fit(tr2[cols_mask], tr2["y"])
te2["prob"] = m2.predict_proba(te2[cols_mask])[:, 1]
auc2 = roc_auc_score(te2["y"], te2["prob"])
te2["rank_pct"] = te2.groupby("date")["prob"].rank(pct=True)
top2 = te2[te2["rank_pct"] >= 0.9]
print("mask_first AUC", round(auc2, 4),
      "top_fwd20", round(top2["fwd_20"].mean(), 4))
print("baseline AUC 0.7282 top_fwd20 0.0435")

# E68 達標迴歸：預測未來10日報酬
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
tr_r = d[d["date"] < split_ts - pd.Timedelta(days=60)]
mr = LGBMRegressor(n_estimators=300, max_depth=4,
                   learning_rate=0.05, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8,
                   random_state=42)
mr.fit(tr_r[full_cols], tr_r["fwd_10"])
te_r = te0.copy()
te_r["pred"] = mr.predict(te_r[full_cols])
auc_r = roc_auc_score(te_r["y"], te_r["pred"])
te_r["rank_pct"] = te_r.groupby("date")["pred"].rank(pct=True)
top_r = te_r[te_r["rank_pct"] >= 0.9]
ics = []
for dte, grp in te_r.groupby("date"):
    if len(grp) > 50:
        ic, _ = spearmanr(grp["pred"], grp["fwd_20"])
        ics.append(ic)
print("target_reg AUC", round(auc_r, 4),
      "top_fwd20", round(top_r["fwd_20"].mean(), 4),
      "RankIC", round(pd.Series(ics).mean(), 4))
print("target_cls AUC 0.7282 top_fwd20 0.0435 RankIC -0.028")

# === EXPORT 達標全資料重訓 ===
d_train = d[d["fwd_10"].notna()]
m_tgt = make_lgbm()
m_tgt.fit(d_train[full_cols], d_train["y"])
m_tgt.booster_.save_model("target_model.txt")
latest = d[d["date"] == d["date"].max()].copy()
latest["score"] = m_tgt.predict_proba(latest[full_cols])[:, 1]
latest[["date", "stock_no", "score"]].to_csv("target_scores.csv", index=False)
print("target export", latest["date"].max(), len(latest))