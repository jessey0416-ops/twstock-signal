import time, re
import pandas as pd
import requests
from sqlalchemy import create_engine, text

engine = create_engine("sqlite:///twstock.db")
H = {"User-Agent": "Mozilla/5.0"}

def num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except Exception:
        return None

def existing(table):
    try:
        with engine.connect() as c:
            return {str(r[0])[:10] for r in c.execute(text(f"SELECT DISTINCT date FROM {table}"))}
    except Exception:
        return set()

def save(df, table):
    if len(df):
        df.to_sql(table, engine, if_exists="append", index=False)

def fetch_price(d):
    u = "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
    r = requests.get(u, params={"date": d.strftime("%Y/%m/%d"), "id": "", "response": "json"}, headers=H, timeout=30)
    t = r.json()["tables"][0]
    rows = []
    for x in t["data"]:
        if not re.fullmatch(r"\d{4}", x[0]):
            continue
        rows.append({"date": d, "stock_no": x[0], "close": num(x[2]), "change": num(x[3]),
                     "open": num(x[4]), "high": num(x[5]), "low": num(x[6]),
                     "volume": num(x[8]), "amount": num(x[9]), "trades": num(x[10])})
    return pd.DataFrame(rows)

def fetch_inst(d):
    u = "https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php"
    roc = f"{d.year-1911}/{d.month:02d}/{d.day:02d}"
    r = requests.get(u, params={"l": "zh-tw", "o": "json", "d": roc, "se": "EW"}, headers=H, timeout=30)
    t = r.json()["tables"][0]
    rows = []
    for x in t["data"]:
        if not re.fullmatch(r"\d{4}", x[0]):
            continue
        rows.append({"date": d, "stock_no": x[0], "foreign_net": num(x[10]),
                     "trust_net": num(x[13]), "dealer_net": num(x[22]), "total_net": num(x[23])})
    return pd.DataFrame(rows)

def fetch_margin(d):
    u = "https://www.tpex.org.tw/www/zh-tw/margin/balance"
    r = requests.get(u, params={"date": d.strftime("%Y/%m/%d"), "id": "", "response": "json"}, headers=H, timeout=30)
    t = r.json()["tables"][0]
    rows = []
    for x in t["data"]:
        if not re.fullmatch(r"\d{4}", x[0]):
            continue
        rows.append({"date": d, "stock_no": x[0],
                     "margin_balance": (num(x[6]) or 0) * 1000,
                     "short_balance": (num(x[14]) or 0) * 1000})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    days = pd.bdate_range("2024-01-02", "2026-12-28")
    done_p, done_i, done_m = existing("daily_price_otc"), existing("institutional_otc"), existing("margin_otc")
    for d in days:
        ds = str(d.date())
        try:
            if ds not in done_p:
                df = fetch_price(d); save(df, "daily_price_otc"); print(ds, "price", len(df), flush=True); time.sleep(1)
            if ds not in done_i:
                df = fetch_inst(d); save(df, "institutional_otc"); print(ds, "inst", len(df), flush=True); time.sleep(1)
            if ds not in done_m:
                df = fetch_margin(d); save(df, "margin_otc"); print(ds, "margin", len(df), flush=True); time.sleep(1)
        except Exception as e:
            print(ds, "FAIL", e, flush=True); time.sleep(3)
    print("all done")


for t in ["daily_price_otc","institutional_otc","margin_otc"]:
    print(t, c.execute(f"SELECT COUNT(*), MIN(date), MAX(date), COUNT(DISTINCT stock_no) FROM {t}").fetchone())