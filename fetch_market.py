import re
import pandas as pd
import requests
import time
from sqlalchemy import create_engine


def fetch_market_day(date_str):
    url = "https://www.twse.com.tw/exchangeReport/MI_INDEX"
    params = {"response": "json", "date": date_str, "type": "ALLBUT0999"}
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, params=params, headers=headers, timeout=30)
    data = resp.json()
    if data["stat"] != "OK":
        return None

    table = None
    for t in data["tables"]:
        if "證券代號" in t.get("fields", []):
            table = t
            break
    df = pd.DataFrame(table["data"], columns=table["fields"])

    sign = df["漲跌(+/-)"].str.extract(r">([+\-X ])<")[0].str.strip()
    df["is_ex_dividend"] = sign == "X"
    change = pd.to_numeric(df["漲跌價差"].str.replace(",", ""), errors="coerce")
    df["change"] = change.where(sign != "-", -change)

    for col in ["成交股數", "成交金額", "成交筆數"]:
        df[col] = pd.to_numeric(df[col].str.replace(",", ""), errors="coerce")
    for col in ["開盤價", "最高價", "最低價", "收盤價"]:
        df[col] = pd.to_numeric(
            df[col].str.replace(",", "").replace("--", None), errors="coerce"
        )

    df = df.rename(columns={
        "證券代號": "stock_no", "成交股數": "volume", "成交金額": "amount",
        "開盤價": "open", "最高價": "high", "最低價": "low",
        "收盤價": "close", "成交筆數": "trades",
    })
    df["date"] = pd.to_datetime(date_str)
    return df[["date", "stock_no", "volume", "amount", "open", "high",
               "low", "close", "change", "trades", "is_ex_dividend"]]

if __name__ == "__main__":
    engine = create_engine("sqlite:///twstock.db")
    existing = pd.read_sql("SELECT stock_no, date FROM daily_price", engine)
    existing["date"] = pd.to_datetime(existing["date"])
    existing_keys = set(zip(existing["stock_no"], existing["date"]))

    days = pd.bdate_range("2024-01-01", "2026-12-18")
    failed = []
    for day in days:
        date_str = day.strftime("%Y%m%d")
        try:
            df = fetch_market_day(date_str)
        except Exception as e:
            print(date_str, "error:", e)
            failed.append(date_str)
            continue
        if df is None:
            print(date_str, "holiday")
            continue
        mask = [key not in existing_keys for key in zip(df["stock_no"], df["date"])]
        new_df = df[mask]
        new_df.to_sql("daily_price", engine, if_exists="append", index=False)
        existing_keys.update(zip(new_df["stock_no"], new_df["date"]))
        print(date_str, "saved", len(new_df))
        time.sleep(1)

    print("failed:", failed)

    check = pd.read_sql("""
        SELECT COUNT(*) AS rows_total,
            COUNT(DISTINCT stock_no) AS stocks,
            COUNT(DISTINCT date) AS trading_days,
            MIN(date) AS first_date,
            MAX(date) AS last_date
        FROM daily_price
    """,engine
    )
    print(check)

    dup = pd.read_sql("""
        SELECT COUNT(*) AS dup_groups FROM(
            SELECT stock_no, date, COUNT(*) AS c
            FROM daily_price
            GROUP BY stock_no, date
            HAVING c > 1
            )
            """,engine)
    print(dup)

