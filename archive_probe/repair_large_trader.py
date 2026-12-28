import time
import pandas as pd
from sqlalchemy import create_engine, text
from update_daily import fetch_large_trader
import io, requests

engine = create_engine("sqlite:///twstock.db")

dates = ["2018-10-11", "2021-06-15", "2021-07-14",
         "2021-07-15", "2021-07-16"]

frames = []
for d in dates:
    s = pd.Timestamp(d)
    df = fetch_large_trader((s - pd.Timedelta(days=3)).strftime("%Y/%m/%d"),
                            (s + pd.Timedelta(days=3)).strftime("%Y/%m/%d"))
    df = df[df["date"] == s]
    frames.append(df)
    print(d, len(df))
    time.sleep(2)

fix = pd.concat(frames, ignore_index=True)
print("total fix rows:", len(fix))

cols = ["top5_trader_buy", "top5_trader_sell",
        "top10_trader_buy", "top10_trader_sell",
        "top10_buy_pct", "top10_sell_pct",
        "top5_special_buy", "top5_special_sell",
        "top10_special_buy", "top10_special_sell",
        "top10_special_buy_pct", "top10_special_sell_pct",
        "top5_special_net", "top10_special_net"]
set_clause = ", ".join(f"{c} = :{c}" for c in cols)
with engine.begin() as conn:
    for _, row in fix.iterrows():
        params = {c: row[c] for c in cols}
        params["date"] = row["date"].strftime("%Y-%m-%d 00:00:00.000000")
        conn.execute(
            text(f"UPDATE large_trader_position SET {set_clause} "
                 f"WHERE date = :date"),
            params)
print("updated")

from update_daily import fetch_large_trader
df = fetch_large_trader("2021/07/01", "2021/07/31")
print(df.shape)
print(df.head().to_string())


resp = requests.post(
    "https://www.taifex.com.tw/cht/3/largeTraderFutDown",
    data={"queryStartDate": "2021/07/01", "queryEndDate": "2021/07/31"},
    headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
big = pd.read_csv(io.StringIO(resp.content.decode("big5", errors="replace")),
                  index_col=False)
big["商品(契約)"] = big["商品(契約)"].astype(str).str.strip()
tx = big[big["商品(契約)"] == "TX"]
print(tx["交易人類別"].unique(), tx["交易人類別"].dtype)
print(tx["前五大交易人買方"].unique()[:10])

engine = create_engine("sqlite:///twstock.db")
big = pd.read_sql("SELECT * FROM large_trader_position", engine)
print("negative rows:", (big["top5_trader_buy"] < 0).sum())