# -*- coding: utf-8 -*-
"""
階段4 解說引擎 v1：股號查詢 -> 事實包 -> Gemini 解說（只依事實包，不編數字）。
用法：python explain.py 2330
"""
import configparser, json, sys
import numpy as np
import pandas as pd
import requests
from sqlalchemy import create_engine
from lightgbm import LGBMClassifier
import lightgbm as lgb
import os
def make_lgbm():
    return LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42,
                          n_jobs=-1, verbose=-1)

def build_features(engine):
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
    stock_cols = ["ret_1", "ret_5", "ret_20", "ma5_bias", "ma20_bias",
                  "vol_ratio", "volatility_20"]
    df = px.dropna(subset=stock_cols)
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
    for c in rank_src:
        df5[c + "_rank"] = df5.groupby("date")[c].rank(pct=True)
    best_cols = stock_cols + inst_cols + mg_cols + [c + "_rank" for c in rank_src]
    rev = pd.read_sql("SELECT * FROM monthly_revenue", engine)
    rev["available_date"] = pd.to_datetime(rev["available_date"])
    rev = rev.sort_values("available_date").rename(
        columns={"yoy_pct": "rev_yoy", "mom_pct": "rev_mom",
                 "cum_yoy_pct": "rev_cum_yoy"})
    rev_cols = ["rev_yoy", "rev_mom", "rev_cum_yoy"]
    for c in rev_cols:
        rev[c] = rev[c].clip(-200, 200)
    dfm = pd.merge_asof(df5.sort_values("date"),
                        rev[["available_date", "stock_no"] + rev_cols],
                        left_on="date", right_on="available_date",
                        by="stock_no", direction="backward")
    dfm[rev_cols] = dfm[rev_cols].fillna(0)
    # 現金流三特徵
    cf = pd.read_sql("SELECT stock_no, available_date, pretax_ttm, cfo_ttm, capex_ttm FROM cashflow", engine)
    cf = cf.rename(columns={"available_date": "cf_date"})
    cf["cf_date"] = pd.to_datetime(cf["cf_date"])
    dfm = pd.merge_asof(dfm.sort_values("date"), cf.sort_values("cf_date"),
                        left_on="date", right_on="cf_date",
                        by="stock_no", direction="backward")
    dfm["cfo_pretax"] = (dfm["cfo_ttm"] / dfm["pretax_ttm"].replace(0, np.nan)).clip(-5, 5)
    dfm["accrual"] = ((dfm["pretax_ttm"] - dfm["cfo_ttm"]) / dfm["pretax_ttm"].abs().replace(0, np.nan)).clip(-5, 5)
    dfm["capex_cfo"] = (-dfm["capex_ttm"] / dfm["cfo_ttm"].replace(0, np.nan)).clip(-5, 5)
    h = dfm.sort_values(["stock_no", "date"]).copy()
    gh = h.groupby("stock_no")["close"]
    h["ret_60"] = gh.pct_change(60)
    h["ma60_bias"] = h["close"] / gh.transform(lambda s: s.rolling(60).mean()) - 1
    h["volatility_60"] = h.groupby("stock_no")["ret_1"].transform(lambda s: s.rolling(60).std())
    h["dist_high60"] = h["close"] / gh.transform(lambda s: s.rolling(60).max()) - 1
    lo = gh.transform(lambda s: s.rolling(60).min())
    hi = gh.transform(lambda s: s.rolling(60).max())
    h["range_pos60"] = (h["close"] - lo) / (hi - lo)
    delta = gh.diff()
    gain = delta.clip(lower=0).groupby(h["stock_no"]).transform(lambda s: s.rolling(14).mean())
    loss = (-delta.clip(upper=0)).groupby(h["stock_no"]).transform(lambda s: s.rolling(14).mean())
    h["rsi14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    h["obv"] = (np.sign(h["ret_1"]) * h["volume"]).groupby(h["stock_no"]).cumsum()
    h["obv_slope"] = h.groupby("stock_no")["obv"].pct_change(20)
    h["gap"] = h["open"] / gh.shift(1) - 1
    h["vol_z"] = (h["volume"] - h.groupby("stock_no")["volume"].transform(lambda s: s.rolling(20).mean())) / h.groupby("stock_no")["volume"].transform(lambda s: s.rolling(20).std())
    dfm = h
    return dfm, best_cols, rev_cols

def fact_pack(dfm, best_cols, rev_cols, stock_no):
    mid29 = best_cols + rev_cols + ["cfo_pretax", "accrual", "capex_cfo"]
    sub = dfm[dfm["stock_no"] == stock_no].sort_values("date")
    if sub.empty:
        return None
    row = sub.iloc[-1]
    pack = {"stock_no": stock_no, "date": str(row["date"].date()),
            "close": float(row["close"]),
            "ret_5_pct": round(float(row["ret_5"]) * 100, 2),
            "ret_20_pct": round(float(row["ret_20"]) * 100, 2),
            "foreign_ratio5": round(float(row["foreign_ratio5"]), 4),
            "trust_ratio5": round(float(row["trust_ratio5"]), 4),
            "rev_yoy_pct": float(row["rev_yoy"])}
    pack["mid_score"] = round(float(lgb.Booster(
    model_file="mid29_model.txt").predict(
    row[mid29].values.reshape(1, -1))[0]), 4)
    booster = lgb.Booster(model_file="short_model.txt")
    score = float(booster.predict(row[best_cols].values.reshape(1, -1))[0])
    pack["short_score"] = round(score, 4)
    extra9 = ["ret_60", "ma60_bias", "volatility_60", "dist_high60",
          "range_pos60", "rsi14", "obv_slope", "gap", "vol_z"]
    tgt35 = best_cols + rev_cols + extra9
    pack["target_score"] = round(float(lgb.Booster(
        model_file="target_model.txt").predict(
        row[tgt35].values.reshape(1, -1))[0]), 4)
    names = {x["公司代號"]: x["公司簡稱"] for x in requests.get(
        "https://openapi.twse.com.tw/v1/opendata/t187ap03_L",
        timeout=30).json()}
    pack["name"] = names.get(stock_no, stock_no)
    return pack

def explain(pack):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        cfg = configparser.ConfigParser(); cfg.read("config.ini")
        key = cfg["Gemini"]["API_KEY"]
    prompt = f"""你是台股分析解說員。根據以下模型指標寫一段總結解說，150字以內。
    指標百分位（0-100，越高越強，這是給你判讀用的，不要在文中重述數字）：
    - 贏全市場（40日趨勢強度）：{pack['new_win_score_pct']}
    - 20日漲10%傾向：{pack['new_20d_score_pct']}
    - 40日漲20%傾向：{pack['new_40d_score_pct']}
    - 60日漲20%傾向：{pack['new_60d_score_pct']}
    大盤當日漲跌點數：{pack.get('market_change','未知')}
    資料日期：{str(pack.get('date',''))[:10]}

    寫作規則：
    1. 不要重述上面已顯示的分數與百分位數字，不要反覆提股號與股名，開頭不要打招呼。
    2. 用定性語言判讀：趨勢偏強/中性/偏弱、短中長期訊號是否一致、哪個期間最突出。
    3. 結合大盤當日漲跌判讀：逆勢強/順勢強/逆勢弱，點出相對大盤的位置。
    4. 訊號一致時點出一致性；分歧時點出分歧代表什麼（例如短線熱、中長線未跟上）。
    5. 最後一句給整體定位與風險提醒（例如強勢但短線過熱、或弱勢待轉強確認）。
    6. 不給買進賣出建議，不編造指標以外的資訊（不要提營收、法人、新聞）。"""
    resp = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-flash-lite-latest:generateContent",
        headers={"x-goog-api-key": key},
        json={"contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 1024}},
        timeout=60)
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
if __name__ == "__main__":
    stock_no = sys.argv[1] if len(sys.argv) > 1 else "2330"
    engine = create_engine("sqlite:///twstock_demo.db")
    dfm, best_cols, rev_cols = build_features(engine)
    pack = fact_pack(dfm, best_cols, rev_cols, stock_no)
    print(pack)
    print(explain(pack))

