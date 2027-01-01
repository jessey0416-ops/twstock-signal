import pandas as pd
from sqlalchemy import create_engine
engine = create_engine("sqlite:///twstock.db")
df = pd.concat([
    pd.read_sql("SELECT date,stock_no,close FROM daily_price", engine, parse_dates=["date"]),
    pd.read_sql("SELECT date,stock_no,close FROM daily_price_otc", engine, parse_dates=["date"])])
df = df[(df["stock_no"].str.len()==4) & (~df["stock_no"].str.startswith("00"))]
df = df.sort_values(["stock_no","date"])
for n in [40,60]:
    fwd = df.groupby("stock_no")["close"].transform(lambda s: s.shift(-n)/s-1)
    for x in [0.20,0.30,0.35,0.40]:
        print(n, x, round((fwd>=x).mean(),4), int((fwd>=x).sum()))
