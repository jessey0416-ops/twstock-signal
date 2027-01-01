import pandas as pd, numpy as np
import lightgbm as lgb
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

# 讀 train_all_mid 已算好的特徵太重，這裡重用三支訓練檔的輸出概念：
# 直接呼叫各訓練腳本產生的 te 需改寫，改為本檔自建特徵（短期23+營收3+extra9=35池）
exec(open("train_all_target.py").read().split("feats =")[0].replace(
    'df["fwd_ret_10"] = df.groupby("stock_no")["close"].transform(lambda s: s.shift(-10) / s - 1)\ndf["label"] = (df["fwd_ret_10"] >= 0.10).astype(int)', ""))
# 補營收
rev = pd.concat([pd.read_sql("SELECT stock_no,available_date,yoy_pct,mom_pct,cum_yoy_pct FROM monthly_revenue", engine, parse_dates=["available_date"]),
                 pd.read_sql("SELECT stock_no,available_date,yoy_pct,mom_pct,cum_yoy_pct FROM monthly_revenue_otc", engine, parse_dates=["available_date"])])
rev = rev.rename(columns={"yoy_pct": "rev_yoy", "mom_pct": "rev_mom", "cum_yoy_pct": "rev_cum_yoy"})
for c in ["rev_yoy", "rev_mom", "rev_cum_yoy"]:
    rev[c] = rev[c].clip(-200, 200)
df = pd.merge_asof(df.sort_values("date"), rev.sort_values("available_date"),
                   left_on="date", right_on="available_date", by="stock_no", direction="backward")
df[["rev_yoy", "rev_mom", "rev_cum_yoy"]] = df[["rev_yoy", "rev_mom", "rev_cum_yoy"]].fillna(0)
for n in [5, 10, 40]:
    df[f"fwd{n}"] = df.groupby("stock_no")["close"].transform(lambda s: s.shift(-n) / s - 1)

short23 = ["ret_1", "ret_5", "ret_20", "ma5_bias", "ma20_bias", "vol_ratio", "volatility_20",
           "foreign_ratio", "foreign_ratio5", "trust_ratio", "trust_ratio5",
           "dealer_ratio", "dealer_ratio5", "total_ratio", "total_ratio5",
           "margin_chg5", "short_chg5", "ret_5_rank", "ret_20_rank", "dealer_ratio5_rank",
           "trust_ratio5_rank", "foreign_ratio5_rank", "volatility_20_rank"]
mid26 = short23 + ["rev_yoy", "rev_mom", "rev_cum_yoy"]
target35 = ["ret_1", "ret_5", "ret_20", "ret_60", "ma5_bias", "ma20_bias", "ma60_bias",
            "vol_ratio", "volatility_20", "volatility_60", "dist_high60", "range_pos60",
            "rsi14", "obv_slope", "gap", "vol_z",
            "foreign_ratio", "foreign_ratio5", "trust_ratio", "trust_ratio5",
            "dealer_ratio", "dealer_ratio5", "total_ratio", "total_ratio5",
            "margin_chg5", "short_chg5", "ret_5_rank", "ret_20_rank", "dealer_ratio5_rank",
            "trust_ratio5_rank", "foreign_ratio5_rank", "volatility_20_rank",
            "rev_yoy", "rev_mom", "rev_cum_yoy"]
inst_cols = [c for c in short23 if "ratio" in c and "rank" not in c]

def run(name, feats, label_fn, hold):
    d = df.dropna(subset=inst_cols + [f"fwd{hold}"]).copy()
    d["label"] = label_fn(d)
    for mode, dd in [("withETF", d), ("noETF", d[~d["stock_no"].str.startswith("00")])]:
        tr = dd[dd["date"] < "2026-01-01"]; te = dd[dd["date"] >= "2026-01-01"].copy()
        m = lgb.LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
        m.fit(tr[feats], tr["label"])
        te["p"] = m.predict_proba(te[feats])[:, 1]
        auc = roc_auc_score(te["label"], te["p"])
        ics=[spearmanr(g["p"],g[f"fwd{hold}"]).statistic for _,g in te.groupby("date") if len(g)>30]
        # 每 hold 日換倉一次，頂10%等權，扣0.38%
        dates = sorted(te["date"].unique())[::hold]
        rets = []
        for dt in dates:
            day = te[te["date"] == dt]
            top = day[day["p"] >= day["p"].quantile(0.9)]
            rets.append(top[f"fwd{hold}"].mean() - 0.0038)
        eq = np.prod([1 + r for r in rets]) - 1
        sharpe = np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(252 / hold)
        curve = np.cumprod([1 + r for r in rets])
        mdd = (curve / np.maximum.accumulate(curve) - 1).min()
        print(name, mode, "AUC", round(auc, 4), "rebal", len(rets),
              "total", round(eq, 4), "sharpe", round(sharpe, 3), "mdd", round(mdd, 4),"RankIC", round(np.nanmean(ics),4), flush=True)

run("short", short23, lambda d: (d["fwd5"] > 0).astype(int), 5)
run("mid", mid26, lambda d: (d["fwd40"] > d.groupby("date")["fwd40"].transform("mean")).astype(int), 40)
run("target", target35, lambda d: (d["fwd10"] >= 0.10).astype(int), 10)
