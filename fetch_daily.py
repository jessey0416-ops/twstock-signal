import requests
import pandas as pd
from sqlalchemy import create_engine
import time

def fetch_month(stock_no,year_month):
    url = "https://www.twse.com.tw/exchangeReport/STOCK_DAY"
    params = {"response": "json", "date": f"{year_month}01", "stockNo": stock_no}
    headers = {"User-Agent": "Mozilla/5.0"}

    resp = requests.get(url, params=params, headers=headers, timeout=30)
    data = resp.json()
    df = pd.DataFrame(data["data"], columns=data["fields"])
    df["日期"] = df["日期"].apply(roc_to_date)
    df["日期"] = pd.to_datetime(df["日期"])
    df["成交股數"] = df["成交股數"].str.replace(",","").astype(int)
    df["開盤價"] = df["開盤價"].str.replace(",","").astype(float)
    df["最高價"] = df["最高價"].str.replace(",","").astype(float)
    df["最低價"] = df["最低價"].str.replace(",","").astype(float)
    df["收盤價"] = df["收盤價"].str.replace(",","").astype(float)
    df["成交金額"] = df["成交金額"].str.replace(",", "").astype(int)
    df["成交筆數"] = df["成交筆數"].str.replace(",", "").astype(int)
    df["除權息"] = df["漲跌價差"].str.startswith("X")
    df["漲跌價差"] = df["漲跌價差"].str.replace("X","").astype(float)
    df = df.rename(columns={
    "日期": "date",
        "成交股數": "volume",
        "成交金額": "amount",
        "開盤價": "open",
        "最高價": "high",
        "最低價": "low",
        "收盤價": "close",
        "漲跌價差": "change",
        "成交筆數": "trades",
        "除權息": "is_ex_dividend",
    })
    df = df.drop(columns = ["註記"])    
    df["stock_no"] = stock_no
    return df


def roc_to_date(s):
    y,m,d= s.split("/")
    return f"{int(y)+1911}-{m}-{d}"

def month_list(start, end):
    dates = pd.date_range(start= start,end= end, freq="MS")
    return [d.strftime("%Y%m") for d in dates]
months = month_list("2024-01-01", "2026-12-01")

frames = []
for ym in months:
    frames.append(fetch_month("2330",ym))
    print(ym,"done")
    time.sleep(1)

df = pd.concat(frames, ignore_index = True)
print(len(df), df["date"].min(), df["date"].max())
engine = create_engine("sqlite:///twstock.db")
existing = pd.read_sql("SELECT* FROM daily_price",engine)
existing["date"] = pd.to_datetime(existing["date"])
existing_keys = set(zip(existing["stock_no"], existing["date"]))

mask = [key not in existing_keys for key in zip(df["stock_no"], df["date"])]
new_df = df[mask]
print("new rows:",len(new_df))

new_df.to_sql("daily_price", engine, if_exists= "append", index = False)

