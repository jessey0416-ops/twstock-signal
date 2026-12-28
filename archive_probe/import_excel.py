import pandas as pd
from sqlalchemy import create_engine


df = pd.read_excel("data/market_history.xlsm", sheet_name="歷史資料區", header=None)
cols = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
names = ["date", "index_close", "index_change", "turnover_100m_twd",
         "foreign_net_100m_twd", "trust_net_100m_twd", "dealer_net_100m_twd",
         "margin_balance_100m_twd", "margin_change_100m_twd",
         "short_balance_lots", "short_change_lots",
         "foreign_futures_long", "foreign_futures_short", "foreign_futures_net",
         "foreign_futures_net_change", "foreign_call_net_100m_twd",
         "foreign_put_net_100m_twd", "dealer_call_net_100m_twd",
         "dealer_put_net_100m_twd"]

df = df.iloc[2:, cols]
df.columns = names
df["date"] = pd.to_datetime(df["date"], errors="coerce")
for col in names[1:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["date", "index_close"]).drop_duplicates("date")

engine = create_engine("sqlite:///twstock.db")
df.to_sql("market_daily", engine, if_exists="replace", index=False)
print(len(df), df["date"].min(), df["date"].max())

fut = pd.read_excel("data/futures_history.xlsm", sheet_name="期貨", header=None)
print(fut.shape)
fut = fut.iloc[1:, [0, 1, 2, 3, 4, 7, 9]]
fut.columns = ["date", "open", "high", "low", "close", "volume", "open_interest"]
fut["date"] = pd.to_datetime(fut["date"], errors="coerce")
for col in fut.columns[1:]:
    fut[col] = pd.to_numeric(fut[col], errors="coerce")
fut = fut.dropna(subset=["date", "close"]).drop_duplicates("date")
fut.to_sql("futures_daily", engine, if_exists="replace", index=False)
print(len(fut), fut["date"].min(), fut["date"].max())
print(fut["volume"].isna().sum(), fut["open_interest"].isna().sum())

frames = []
for sheet, inst in [("外資", "foreign"), ("自營", "dealer")]:
    pos = pd.read_excel("data/futures_history.xlsm", sheet_name=sheet, header=None)
    pos = pos.iloc[2:, [0, 1, 3, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]]
    pos.columns = ["date", "spot_close", "futures_close", "basis",
                   "futures_long", "futures_short", "futures_net",
                   "call_buy", "call_sell", "call_net",
                   "put_buy", "put_sell", "put_net", "options_net"]
    pos["institution"] = inst
    frames.append(pos)

pos = pd.concat(frames, ignore_index=True)
pos["date"] = pd.to_datetime(pos["date"], errors="coerce")
for col in pos.columns[1:-1]:
    pos[col] = pd.to_numeric(pos[col], errors="coerce")
pos = pos.dropna(subset=["date","futures_net"]).drop_duplicates(["date", "institution"])
pos.to_sql("institutional_position", engine, if_exists="replace", index=False)
print(len(pos), pos["date"].min(), pos["date"].max())

bad = pos[(pos["futures_net"] - (pos["futures_long"] - pos["futures_short"])).abs() > 1]
print("inconsistent:", len(bad))
if len(bad):
    print(bad["date"].min(), bad["date"].max())

big = pd.read_excel("data/futures_history.xlsm", sheet_name="法人", header=None)
big = big.iloc[2:, [0, 1, 3, 5, 6, 8, 10, 12, 14, 15, 16, 18, 20, 22, 24, 25, 38, 40]]
big.columns = ["date", "spot_close", "futures_close", "basis",
               "top5_trader_buy", "top5_trader_sell",
               "top10_trader_buy", "top10_trader_sell",
               "top10_buy_pct", "top10_sell_pct",
               "top5_special_buy", "top5_special_sell",
               "top10_special_buy", "top10_special_sell",
               "top10_special_buy_pct", "top10_special_sell_pct",
               "top5_special_net", "top10_special_net"]
big["date"] = pd.to_datetime(big["date"], errors="coerce")
for col in big.columns[1:]:
    big[col] = pd.to_numeric(big[col], errors="coerce")
big = big.dropna(subset=["date", "top5_trader_buy"]).drop_duplicates("date")
big.to_sql("large_trader_position", engine, if_exists="replace", index=False)
print(len(big), big["date"].min(), big["date"].max())

tables = pd.read_sql(
    "SELECT name FROM sqlite_master WHERE type='table'", engine
)
for name in tables["name"]:
    n = pd.read_sql(f"SELECT COUNT(*) AS n FROM {name}", engine)["n"][0]
    print(name, n)