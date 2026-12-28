import pandas as pd
from sqlalchemy import create_engine
import matplotlib.pyplot as plt

engine = create_engine("sqlite:///twstock.db")

for table in ["daily_price", "market_daily", "futures_daily",
              "institutional_position", "large_trader_position"]:
    df = pd.read_sql(f"SELECT * FROM {table}", engine)
    print("=" * 50)
    print(table, df.shape)
    print(df.dtypes)
    print("missing:")
    print(df.isna().sum()[df.isna().sum() > 0])

big = pd.read_sql("SELECT * FROM large_trader_position", engine)
big["date"] = pd.to_datetime(big["date"])
neg = big[big["top5_trader_buy"] < 0]
print("negative rows:", len(neg))
print(neg["date"].min(), neg["date"].max())

pos = pd.read_sql(
    "SELECT * FROM institutional_position WHERE institution='foreign'",
    engine)
pos["date"] = pd.to_datetime(pos["date"])
neg2 = pos[pos["futures_long"] < 0]
print("foreign negative long:", len(neg2))
if len(neg2):
    print(neg2["date"].min(), neg2["date"].max())

px = pd.read_sql("SELECT * FROM daily_price", engine)
px["date"] = pd.to_datetime(px["date"])
px = px.sort_values(["stock_no", "date"])
px["ret"] = px.groupby("stock_no")["close"].pct_change()
print(px["ret"].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
print("abs ret > 10%:", (px["ret"].abs() > 0.10).sum())

extreme = px[px["ret"].abs() > 0.10]
print(extreme["is_ex_dividend"].value_counts())
print(px.nlargest(5, "ret")[["date", "stock_no", "close", "ret", "is_ex_dividend"]].to_string())
print(px.nsmallest(5, "ret")[["date", "stock_no", "close", "ret", "is_ex_dividend"]].to_string())

mkt = pd.read_sql("SELECT * FROM market_daily", engine)
mkt["date"] = pd.to_datetime(mkt["date"])
mkt = mkt.sort_values("date")
mkt["next_ret"] = mkt["index_close"].pct_change().shift(-1)
cols = ["foreign_net_100m_twd", "margin_change_100m_twd",
        "foreign_futures_net", "foreign_futures_net_change",
        "turnover_100m_twd"]
print(mkt[cols + ["next_ret"]].corr()["next_ret"])

fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(mkt["date"], mkt["index_close"], color="tab:blue", label="index")
ax2 = ax1.twinx()
ax2.plot(mkt["date"], mkt["foreign_futures_net"],
         color="tab:red", alpha=0.6, label="foreign futures net")
ax1.set_title("TAIEX vs Foreign Futures Net Position")
plt.tight_layout()
plt.savefig("eda_index_futures.png", dpi=150)
print("saved")