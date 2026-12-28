import requests, pandas as pd
from sqlalchemy import create_engine
url = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
r = requests.get(url, timeout=30)
r.raise_for_status()
df = pd.DataFrame(r.json())
out = pd.DataFrame({
    "stock_no": df["公司代號"],
    "shares": pd.to_numeric(
        df["已發行普通股數或TDR原股發行股數"], errors="coerce"),
    "industry": df["產業別"],
})
out = out.dropna(subset=["shares"])
engine = create_engine("sqlite:///twstock.db")
out.to_sql("shares_outstanding", engine, if_exists="replace",
           index=False)
print("saved", len(out))