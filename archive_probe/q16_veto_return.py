# Q16: Decision veto 報酬驗證（只讀 cache，不打 API）
import pandas as pd
from lightgbm import LGBMClassifier

# 只執行 annotated 前段到基準模型訓練（第 1-252 行），不跑後面實驗
lines = open("train_models_annotated.py", encoding="utf-8").readlines()
exec("".join(lines[:252]), globals())

cache = pd.read_csv("decision_b2_cache.csv")
print("cache rows", len(cache), "idx unique", cache["idx"].is_unique)

# 舊參數模型：E25 當時版本，subsample 未生效（無 subsample_freq）
m_old = LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8,
                       random_state=42, n_jobs=-1, verbose=-1)
m_old.fit(tr[best_cols], tr["label"])

def build_sample(model):
    te_top = df8[df8["date"] >= SPLIT].copy()
    te_top["prob"] = model.predict_proba(te_top[best_cols])[:, 1]
    te_top = te_top.groupby("date").apply(
        lambda d: d[d["prob"] >= d["prob"].quantile(0.9)],
        include_groups=False).reset_index()
    sb = te_top.sample(500, random_state=123).reset_index(drop=True)
    sb["veto_prob"] = sb.index.map(cache.set_index("idx")["prob"])
    return te_top, sb

for name, model in [("current_E29", m), ("old_preE29", m_old)]:
    te = df8[df8["date"] >= SPLIT].copy()
    te["prob"] = model.predict_proba(te[best_cols])[:, 1]
    te_top = te.groupby("date").apply(
        lambda d: d[d["prob"] >= d["prob"].quantile(0.9)],
        include_groups=False).reset_index()
    for cutoff in sorted(te_top["date"].unique()):
        if cutoff < pd.Timestamp("2026-11-01"):
            continue
        pool = te_top[te_top["date"] <= cutoff]
        sb = pool.sample(500, random_state=123).reset_index(drop=True)
        sb["veto_prob"] = sb.index.map(cache.set_index("idx")["prob"])
        kept = sb[sb["veto_prob"] <= 0.3]
        vetoed = sb[sb["veto_prob"] > 0.3]
        kh = round(kept["label"].mean(), 4)
        vh = round(vetoed["label"].mean(), 4)
        if abs(kh - 0.5442) <= 0.01:
            print(name, "cutoff", cutoff.date(),
                  "pool_days", pool["date"].nunique(),
                  "kept_hit", kh, "vetoed_hit", vh)
        if kh == 0.5442 and vh == 0.4731:
            print("ALIGNED:", name, "cutoff", cutoff.date())
            for label, part in [("all", sb), ("kept", kept), ("vetoed", vetoed)]:
                print(label, "n", len(part),
                      "share", round(len(part) / len(sb), 4),
                      "hit", round(part["label"].mean(), 4),
                      "mean_ret_%", round(part["fwd_ret_5"].mean() * 100, 3),
                      "median_ret_%", round(part["fwd_ret_5"].median() * 100, 3))
print("scan done")