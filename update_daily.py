import pandas as pd
from sqlalchemy import create_engine
import time
from fetch_market import fetch_market_day
import io
import requests
from sqlalchemy import text
import base64
from playwright.sync_api import sync_playwright

engine = create_engine("sqlite:///twstock.db")
class _Resp:
    def __init__(self, content):
        self.content = content

_taifex_page = None

def taifex_post(url, data=None, headers=None, timeout=None):
    global _taifex_page
    if _taifex_page is None:
        p = sync_playwright().start()
        ctx = p.chromium.launch_persistent_context(
            "taifex_profile", channel="chrome", headless=False,
            args=["--disable-blink-features=AutomationControlled"],
            ignore_default_args=["--enable-automation"])
        _taifex_page = ctx.pages[0] if ctx.pages else ctx.new_page()
        _taifex_page.goto(
            "https://www.taifex.com.tw/cht/3/dlFutDailyMarketView")
        print("請點瀏覽器視窗的驗證勾選框...")
        _taifex_page.wait_for_function(
            "() => !document.title.includes('請稍候')", timeout=180000)
        print("期交所驗證通過")
    path = url.replace("https://www.taifex.com.tw", "")
    b64 = _taifex_page.evaluate("""async ([path, data]) => {
        const r = await fetch(path, {method: "POST",
            body: new URLSearchParams(data)});
        const buf = new Uint8Array(await r.arrayBuffer());
        let s = "";
        for (let i = 0; i < buf.length; i += 8192)
            s += String.fromCharCode(...buf.subarray(i, i + 8192));
        return btoa(s);
    }""", [path, data])
    return _Resp(base64.b64decode(b64))

def fetch_futures(start, end):
    url = "https://www.taifex.com.tw/cht/3/futDataDown"
    payload = {"down_type": "1", "queryStartDate": start,
               "queryEndDate": end, "commodity_id": "TX"}
    resp = taifex_post(url, data=payload,
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    text = resp.content.decode("big5", errors="replace")
    fut = pd.read_csv(io.StringIO(text), index_col = False)
    fut = fut[fut["交易時段"].astype(str).str.strip() == "一般"]
    fut["到期月份(週別)"] = fut["到期月份(週別)"].astype(str).str.strip()
    idx = fut.groupby("交易日期")["到期月份(週別)"].idxmin()
    fut = fut.loc[idx]
    fut = fut.rename(columns={
        "交易日期": "date", "開盤價": "open", "最高價": "high",
        "最低價": "low", "收盤價": "close", "成交量": "volume",
        "未沖銷契約數": "open_interest",
    })
    fut["date"] = pd.to_datetime(fut["date"])
    for col in ["open", "high", "low", "close", "volume", "open_interest"]:
        fut[col] = pd.to_numeric(fut[col], errors="coerce")
    return fut[["date", "open", "high", "low", "close",
                "volume", "open_interest"]].sort_values("date")

def update_daily_price():
    last = pd.read_sql(
        "SELECT MAX(date) AS d FROM daily_price", engine)["d"][0]
    start = pd.to_datetime(last) + pd.Timedelta(days=1)
    days = pd.bdate_range(start, last_business_day())
    if len(days) == 0:
        print("daily_price up to date")
        return
    for day in days:
        df = fetch_market_day(day.strftime("%Y%m%d"))
        if df is None:
            print(day.date(), "holiday")
            continue
        df.to_sql("daily_price", engine, if_exists="append", index=False)
        print("daily_price", day.date(), "saved", len(df))
        time.sleep(1)

def update_institutional_stock():
    last = pd.read_sql(
        "SELECT MAX(date) AS d FROM institutional_stock", engine)["d"][0]
    start = pd.to_datetime(last) + pd.Timedelta(days=1)
    days = pd.bdate_range(start, last_business_day())
    if len(days) == 0:
        print("institutional_stock up to date")
        return
    for day in days:
        df = fetch_institutional_stock(day.strftime("%Y%m%d"))
        if df is None:
            print(day.date(), "holiday")
            continue
        df.to_sql("institutional_stock", engine,
                  if_exists="append", index=False)
        print("institutional_stock", day.date(), "saved", len(df))
        time.sleep(1)

# ===================期貨三大法人===================
def fetch_institutional_once(start, end):
    headers = {"User-Agent": "Mozilla/5.0"}
    name_map = {"外資及陸資": "foreign", "自營商": "dealer"}

    resp = taifex_post(
        "https://www.taifex.com.tw/cht/3/futContractsDateDown",
        data={"queryStartDate": start, "queryEndDate": end,
              "commodityId": "TXF"},
        headers=headers, timeout=30)
    fut = pd.read_csv(io.StringIO(resp.content.decode("big5", errors="replace")),
                      index_col=False)
    fut = fut[fut["身份別"].isin(name_map)].copy()
    fut["institution"] = fut["身份別"].map(name_map)
    fut = fut.rename(columns={
        "日期": "date", "多方未平倉口數": "futures_long",
        "空方未平倉口數": "futures_short",
        "多空未平倉口數淨額": "futures_net",
    })[["date", "institution", "futures_long", "futures_short", "futures_net"]]

    resp = taifex_post(
        "https://www.taifex.com.tw/cht/3/callsAndPutsDateDown",
        data={"queryStartDate": start, "queryEndDate": end,
              "commodityId": "TXO"},
        headers=headers, timeout=30)
    opt = pd.read_csv(io.StringIO(resp.content.decode("big5", errors="replace")),
                      index_col=False)
    opt = opt[opt["身份別"].isin(name_map)].copy()
    opt["institution"] = opt["身份別"].map(name_map)
    parts = []
    for side, prefix in [("CALL", "call"), ("PUT", "put")]:
        part = opt[opt["買賣權別"] == side].rename(columns={
            "日期": "date",
            "買方未平倉口數": f"{prefix}_buy",
            "賣方未平倉口數": f"{prefix}_sell",
            "未平倉口數買賣淨額": f"{prefix}_net",
        })[["date", "institution", f"{prefix}_buy",
            f"{prefix}_sell", f"{prefix}_net"]]
        parts.append(part)
    opt = parts[0].merge(parts[1], on=["date", "institution"], how="outer")

    df = fut.merge(opt, on=["date", "institution"], how="outer")
    df["options_net"] = df["call_net"] - df["put_net"]
    df["date"] = pd.to_datetime(df["date"])
    df["spot_close"] = None
    df["futures_close"] = None
    df["basis"] = None
    cols = ["date", "spot_close", "futures_close", "basis",
            "futures_long", "futures_short", "futures_net",
            "call_buy", "call_sell", "call_net",
            "put_buy", "put_sell", "put_net", "options_net", "institution"]
    return df[cols].sort_values(["date", "institution"])

def fetch_institutional(start, end, retries=3):
    for attempt in range(retries):
        try:
            return fetch_institutional_once(start, end)
        except KeyError as e:
            print(start, "retry", attempt + 1, e)
            time.sleep(3)
    raise RuntimeError(f"fetch_institutional failed: {start} {end}")


# ===============三大法個股買賣超=============
def fetch_institutional_stock(date_str):
    resp = requests.get(
        "https://www.twse.com.tw/fund/T86",
        params={"response": "json", "date": date_str,
                "selectType": "ALLBUT0999"},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    data = resp.json()
    if data.get("stat") != "OK":
        return None
    df = pd.DataFrame(data["data"], columns=data["fields"])
    df = df.rename(columns={
        "證券代號": "stock_no",
        "外陸資買賣超股數(不含外資自營商)": "foreign_net",
        "投信買賣超股數": "trust_net",
        "自營商買賣超股數": "dealer_net",
        "三大法人買賣超股數": "total_net",
    })
    for col in ["foreign_net", "trust_net", "dealer_net", "total_net"]:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", ""), errors="coerce")
    df["date"] = pd.to_datetime(date_str)
    return df[["date", "stock_no", "foreign_net", "trust_net",
               "dealer_net", "total_net"]]


# ===============融資、融券===================
def fetch_margin_stock(date_str):
    resp = requests.get(
        "https://www.twse.com.tw/exchangeReport/MI_MARGN",
        params={"response": "json", "date": date_str, "selectType": "ALL"},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    data = resp.json()
    if data.get("stat") != "OK":
        return None
    table = [t for t in data["tables"] if len(t.get("data", [])) > 100][0]
    rows = []
    for r in table["data"]:
        def num(x):
            return pd.to_numeric(str(x).replace(",", ""), errors="coerce")
        rows.append({
            "date": pd.to_datetime(date_str),
            "stock_no": r[0],
            "margin_buy": num(r[2]), "margin_sell": num(r[3]),
            "margin_balance": num(r[6]),
            "short_sell": num(r[9]), "short_buy": num(r[8]),
            "short_balance": num(r[12]),
        })
    return pd.DataFrame(rows)

def update_margin_stock():
    last = pd.read_sql(
        "SELECT MAX(date) AS d FROM margin_stock", engine)["d"][0]
    start = pd.to_datetime(last) + pd.Timedelta(days=1)
    days = pd.bdate_range(start, last_business_day())
    if len(days) == 0:
        print("margin_stock up to date")
        return
    for day in days:
        df = fetch_margin_stock(day.strftime("%Y%m%d"))
        if df is None:
            print(day.date(), "holiday")
            continue
        df.to_sql("margin_stock", engine,
                  if_exists="append", index=False)
        print("margin_stock", day.date(), "saved", len(df))
        time.sleep(1)

# ================借券賣出====================
def fetch_sbl_stock(date_str):
    resp = requests.get(
        "https://www.twse.com.tw/exchangeReport/TWT93U",
        params={"response": "json", "date": date_str},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    data = resp.json()
    if data.get("stat") != "OK":
        return None
    rows = []
    for r in data["data"]:
        if not str(r[0]).strip():
            continue
        def num(x):
            return pd.to_numeric(str(x).replace(",", ""), errors="coerce")
        rows.append({
            "date": pd.to_datetime(date_str),
            "stock_no": str(r[0]).strip(),
            "sbl_sell": num(r[9]),
            "sbl_balance": num(r[12]),
        })
    return pd.DataFrame(rows)

def update_sbl_stock():
    last = pd.read_sql(
        "SELECT MAX(date) AS d FROM sbl_stock", engine)["d"][0]
    start = pd.to_datetime(last) + pd.Timedelta(days=1)
    days = pd.bdate_range(start, last_business_day())
    if len(days) == 0:
        print("sbl_stock up to date")
        return
    for day in days:
        df = fetch_sbl_stock(day.strftime("%Y%m%d"))
        if df is None or len(df) == 0:
            print(day.date(), "holiday")
            continue
        df.to_sql("sbl_stock", engine, if_exists="append", index=False)
        print("sbl_stock", day.date(), "saved", len(df))
        time.sleep(1)

# ================大額交易人==================
def fetch_large_trader(start, end):
    resp = taifex_post(
        "https://www.taifex.com.tw/cht/3/largeTraderFutDown",
        data={"queryStartDate": start, "queryEndDate": end},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    big = pd.read_csv(
        io.StringIO(resp.content.decode("big5", errors="replace")),
        index_col=False)
    big["商品(契約)"] = big["商品(契約)"].astype(str).str.strip()
    big = big[big["商品(契約)"] == "TX"].copy()
    big["到期月份(週別)"] = big["到期月份(週別)"].astype(str).str.strip()
    big = big[big["到期月份(週別)"].str.fullmatch(r"\d{6}")]
    big["到期月份(週別)"] = pd.to_numeric(big["到期月份(週別)"])
    big = big[~big["到期月份(週別)"].isin([666666, 999999])]
    idx = big.groupby("日期")["到期月份(週別)"].idxmin()
    near_months = big.loc[idx, ["日期", "到期月份(週別)"]]
    big = big.merge(near_months, on=["日期", "到期月份(週別)"], how="inner")
    big["交易人類別"] = pd.to_numeric(big["交易人類別"], errors="coerce")
    for col in ["前五大交易人買方", "前五大交易人賣方",
            "前十大交易人買方", "前十大交易人賣方",
            "全市場未沖銷部位數"]:
        big[col] = pd.to_numeric(big[col], errors="coerce")

    trader = big[big["交易人類別"] == 0].rename(columns={
        "日期": "date",
        "前五大交易人買方": "top5_trader_buy",
        "前五大交易人賣方": "top5_trader_sell",
        "前十大交易人買方": "top10_trader_buy",
        "前十大交易人賣方": "top10_trader_sell",
        "全市場未沖銷部位數": "market_oi",
    })[["date", "top5_trader_buy", "top5_trader_sell",
        "top10_trader_buy", "top10_trader_sell", "market_oi"]]
    special = big[big["交易人類別"] == 1].rename(columns={
        "日期": "date",
        "前五大交易人買方": "top5_special_buy",
        "前五大交易人賣方": "top5_special_sell",
        "前十大交易人買方": "top10_special_buy",
        "前十大交易人賣方": "top10_special_sell",
    })[["date", "top5_special_buy", "top5_special_sell",
        "top10_special_buy", "top10_special_sell"]]

    df = trader.merge(special, on="date", how="outer")
    df["date"] = pd.to_datetime(df["date"])
    df["top10_buy_pct"] = df["top10_trader_buy"] / df["market_oi"]
    df["top10_sell_pct"] = df["top10_trader_sell"] / df["market_oi"]
    df["top10_special_buy_pct"] = df["top10_special_buy"] / df["market_oi"]
    df["top10_special_sell_pct"] = df["top10_special_sell"] / df["market_oi"]
    df["top5_special_net"] = df["top5_special_buy"] - df["top5_special_sell"]
    df["top10_special_net"] = df["top10_special_buy"] - df["top10_special_sell"]
    df["spot_close"] = None
    df["futures_close"] = None
    df["basis"] = None
    cols = ["date", "spot_close", "futures_close", "basis",
            "top5_trader_buy", "top5_trader_sell",
            "top10_trader_buy", "top10_trader_sell",
            "top10_buy_pct", "top10_sell_pct",
            "top5_special_buy", "top5_special_sell",
            "top10_special_buy", "top10_special_sell",
            "top10_special_buy_pct", "top10_special_sell_pct",
            "top5_special_net", "top10_special_net"]
    return df[cols].sort_values("date")


# ===========每日市場成交資訊===============
def _num(s):
    return float(str(s).replace(",", ""))

def fetch_market_daily(start, end):
    headers = {"User-Agent": "Mozilla/5.0"}
    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)

    # 1) 指數與成交金額（FMTQIK，一次一個月）
    resp = requests.get(
        "https://www.twse.com.tw/exchangeReport/FMTQIK",
        params={"response": "json",
                "date": start_ts.strftime("%Y%m01")},
        headers=headers, timeout=30)
    data = resp.json()
    rows = []
    for r in data["data"]:
        y, m, d = r[0].split("/")
        date = pd.Timestamp(int(y) + 1911, int(m), int(d))
        if start_ts <= date <= end_ts:
            rows.append({
                "date": date,
                "index_close": _num(r[4]),
                "index_change": _num(r[5]),
                "turnover_100m_twd": _num(r[2]) / 1e8,
            })
    df = pd.DataFrame(rows).sort_values("date")

    # 2) 法人現貨 + 融資融券（一天一抓）
    cash, margin = {}, {}
    for date in df["date"]:
        ds = date.strftime("%Y%m%d")
        resp = requests.get(
            "https://www.twse.com.tw/fund/BFI82U",
            params={"response": "json", "dayDate": ds, "type": "day"},
            headers=headers, timeout=30)
        for r in resp.json()["data"]:
            if r[0].startswith("外資及陸資"):
                cash.setdefault(date, {})["foreign_net_100m_twd"] = _num(r[3]) / 1e8
            elif r[0] == "投信":
                cash.setdefault(date, {})["trust_net_100m_twd"] = _num(r[3]) / 1e8
            elif r[0] == "自營商(自行買賣)":
                cash.setdefault(date, {})["dealer_net_100m_twd"] = _num(r[3]) / 1e8
        resp = requests.get(
            "https://www.twse.com.tw/exchangeReport/MI_MARGN",
            params={"response": "json", "date": ds, "selectType": "MS"},
            headers=headers, timeout=30)
        for r in resp.json()["tables"][0]["data"]:
            if r[0].startswith("融資金額"):
                margin.setdefault(date, {})["margin_balance_100m_twd"] = \
                    _num(r[5]) / 1e5
            elif r[0].startswith("融券"):
                margin.setdefault(date, {})["short_balance_lots"] = _num(r[5])
        time.sleep(0.5)
    df = df.merge(pd.DataFrame.from_dict(cash, orient="index")
                  .rename_axis("date").reset_index(), on="date", how="left")
    df = df.merge(pd.DataFrame.from_dict(margin, orient="index")
                  .rename_axis("date").reset_index(), on="date", how="left")

    # 3) 外資期貨大台等值（TXF + MXF/4 + TMF/20）
    fut_parts = []
    for code, weight in [("TXF", 1), ("MXF", 0.25), ("TMF", 0.05)]:
        resp = taifex_post(
            "https://www.taifex.com.tw/cht/3/futContractsDateDown",
            data={"queryStartDate": start, "queryEndDate": end,
                  "commodityId": code},
            headers=headers, timeout=30)
        part = pd.read_csv(
            io.StringIO(resp.content.decode("big5", errors="replace")),
            index_col=False)
        part = part[part["身份別"] == "外資及陸資"].copy()
        part["date"] = pd.to_datetime(part["日期"])
        for src, dst in [("多方未平倉口數", "long"),
                         ("空方未平倉口數", "short"),
                         ("多空未平倉口數淨額", "net")]:
            part[dst] = part[src] * weight
        fut_parts.append(part[["date", "long", "short", "net"]])
    fut = pd.concat(fut_parts).groupby("date").sum().reset_index()
    fut = fut.rename(columns={
        "long": "foreign_futures_long",
        "short": "foreign_futures_short",
        "net": "foreign_futures_net",
    })
    df = df.merge(fut, on="date", how="left")

    # 4) 外資／自營選擇權淨金額（千元換億元）
    resp = taifex_post(
        "https://www.taifex.com.tw/cht/3/callsAndPutsDateDown",
        data={"queryStartDate": start, "queryEndDate": end,
              "commodityId": "TXO"},
        headers=headers, timeout=30)
    opt = pd.read_csv(
        io.StringIO(resp.content.decode("big5", errors="replace")),
        index_col=False)
    opt["date"] = pd.to_datetime(opt["日期"])
    for inst, prefix in [("外資及陸資", "foreign"), ("自營商", "dealer")]:
        for side in ["CALL", "PUT"]:
            part = opt[(opt["身份別"] == inst) &
                       (opt["買賣權別"] == side)][
                ["date", "未平倉契約金額買賣淨額(千元)"]].copy()
            col = f"{prefix}_{side.lower()}_net_100m_twd"
            part[col] = part["未平倉契約金額買賣淨額(千元)"] / 1e5
            df = df.merge(part[["date", col]], on="date", how="left")

    # 5) 變化欄（衍生值，用差分算）
    df = df.sort_values("date")
    df["margin_change_100m_twd"] = df["margin_balance_100m_twd"].diff()
    df["short_change_lots"] = df["short_balance_lots"].diff()
    df["foreign_futures_net_change"] = df["foreign_futures_net"].diff()
    cols = ["date", "index_close", "index_change", "turnover_100m_twd",
            "foreign_net_100m_twd", "trust_net_100m_twd",
            "dealer_net_100m_twd", "margin_balance_100m_twd",
            "margin_change_100m_twd", "short_balance_lots",
            "short_change_lots", "foreign_futures_long",
            "foreign_futures_short", "foreign_futures_net",
            "foreign_futures_net_change", "foreign_call_net_100m_twd",
            "foreign_put_net_100m_twd", "dealer_call_net_100m_twd",
            "dealer_put_net_100m_twd"]
    return df[cols]
# =================集保=====================
def update_tdcc():
    resp = requests.get("https://opendata.tdcc.com.tw/getOD.ashx?id=1-5",
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    df = pd.read_csv(io.BytesIO(resp.content), encoding="utf-8-sig",
                     dtype={"證券代號": str})
    df["證券代號"] = df["證券代號"].astype(str).str.strip()
    date = pd.to_datetime(str(df["資料日期"].iloc[0]))
    try:
        existing = pd.read_sql(
            "SELECT DISTINCT date FROM tdcc_weekly", engine)
        if date in pd.to_datetime(existing["date"]).values:
            print("tdcc_weekly up to date")
            return
    except Exception:
        pass
    big = df[df["持股分級"] == 15][["證券代號", "占集保庫存數比例%"]]
    big = big.rename(columns={"證券代號": "stock_no",
                              "占集保庫存數比例%": "big_pct"})
    retail = df[df["持股分級"] <= 5].groupby("證券代號")[
        "占集保庫存數比例%"].sum().reset_index()
    retail = retail.rename(columns={"證券代號": "stock_no",
                                    "占集保庫存數比例%": "retail_pct"})
    out = big.merge(retail, on="stock_no", how="outer")
    out["date"] = date
    out[["date", "stock_no", "big_pct", "retail_pct"]].to_sql(
        "tdcc_weekly", engine, if_exists="append", index=False)
    print("tdcc_weekly", date.date(), "saved", len(out))

# ==================月營收===================
def fetch_revenue(year, month):
    roc = year - 1911
    url = (f"https://mopsov.twse.com.tw/nas/t21/sii/"
           f"t21sc03_{roc}_{month}_0.html")
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"},
                        timeout=30)
    if resp.status_code != 200:
        return None
    text = resp.content.decode("cp950", errors="ignore")
    tables = pd.read_html(io.StringIO(text), flavor="bs4")
    frames = []
    for t in tables:
        cols = [c[1] if isinstance(c, tuple) else c for c in t.columns]
        if "公司 代號" not in cols:
            continue
        t = t.copy()
        t.columns = cols
        frames.append(t)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["stock_no"] = df["公司 代號"].astype(str).str.strip()
    df = df[df["stock_no"].str.fullmatch(r"[0-9A-Z]+", na=False)]
    def num(col):
        return pd.to_numeric(
            df[col].astype(str).str.replace(",", ""), errors="coerce")
    out = pd.DataFrame({
        "stock_no": df["stock_no"],
        "data_month": pd.Timestamp(year, month, 1),
        "available_date": pd.Timestamp(year, month, 1)
        + pd.offsets.MonthBegin(1) + pd.Timedelta(days=10),
        "revenue": num("當月營收"),
        "mom_pct": num("上月比較 增減(%)"),
        "yoy_pct": num("去年同月 增減(%)"),
        "cum_yoy_pct": num("前期比較 增減(%)"),
    })
    return out.drop_duplicates("stock_no")

def update_revenue():
    last = pd.read_sql(
        "SELECT MAX(data_month) AS d FROM monthly_revenue", engine)["d"][0]
    start = pd.to_datetime(last) + pd.offsets.MonthBegin(1)
    # 營收次月10日前公布，只抓已公布月份
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=10)
    months = pd.date_range(start, end, freq="MS")
    if len(months) == 0:
        print("monthly_revenue up to date")
        return
    for m in months:
        df = fetch_revenue(m.year, m.month)
        if df is None or len(df) == 0:
            print("monthly_revenue", m.date(), "no data")
            continue
        df.to_sql("monthly_revenue", engine, if_exists="append", index=False)
        print("monthly_revenue", m.date(), "saved", len(df))
        time.sleep(1)
# ==================股本=====================
def update_shares():
    url = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    out = pd.DataFrame({
        "stock_no": df["公司代號"],
        "shares": pd.to_numeric(
            df["已發行普通股數或TDR原股發行股數"], errors="coerce"),
        "industry": df["產業別"],
    }).dropna(subset=["shares"])
    out.to_sql("shares_outstanding", engine,
               if_exists="replace", index=False)
    print("shares updated", len(out))

# ==================回填=====================

def fill_spot_basis():
    with engine.begin() as conn:
        for table in ["institutional_position", "large_trader_position"]:
            conn.execute(text(f"""
                UPDATE {table}
                SET spot_close = (SELECT index_close FROM market_daily
                                  WHERE market_daily.date = {table}.date),
                    futures_close = (SELECT close FROM futures_daily
                                     WHERE futures_daily.date = {table}.date)
                WHERE spot_close IS NULL
            """))
            conn.execute(text(f"""
                UPDATE {table} SET basis = futures_close - spot_close
                WHERE basis IS NULL AND futures_close IS NOT NULL
                  AND spot_close IS NOT NULL
            """))
# ===================================================================
def last_business_day():
    today = pd.Timestamp.today().normalize()
    return today - pd.Timedelta(days=max(0, today.weekday() - 4))

def update_monthly(table, fetch_fn, key_cols, include_last=False):
    last = pd.read_sql(
        f"SELECT MAX(date) AS d FROM {table}", engine)["d"][0]
    start = pd.to_datetime(last)
    if not include_last:
        start += pd.Timedelta(days=1)
    end = last_business_day()
    if start > end:
        print(table, "up to date")
        return
    existing = pd.read_sql(
        f"SELECT {', '.join(key_cols)} FROM {table}", engine)
    existing["date"] = pd.to_datetime(existing["date"])
    existing_keys = set(map(tuple, existing[key_cols].values))
    months = pd.date_range(start, end, freq="MS")
    if len(months) == 0 or months[0] > start:
        months = months.insert(0, start)
    for m in months:
        s = max(m, start)
        e = min(m + pd.offsets.MonthEnd(0), end)
        if s > e:
            continue
        try:
            df = fetch_fn(s.strftime("%Y/%m/%d"), e.strftime("%Y/%m/%d"))
        except Exception as exc:
            print(table, s.date(), e.date(), "skip", exc)
            continue
        if len(df) == 0:
            print(table, s.date(), e.date(), "no data")
            continue
        mask = [key not in existing_keys
                for key in map(tuple, df[key_cols].values)]
        df = df[mask]
        df.to_sql(table, engine, if_exists="append", index=False)
        existing_keys.update(map(tuple, df[key_cols].values))
        print(table, s.date(), e.date(), "saved", len(df))
        time.sleep(1)

if __name__ == "__main__":
    update_daily_price()
    update_institutional_stock()
    update_margin_stock()
    update_tdcc()
    update_sbl_stock()
    update_shares()
    update_monthly("futures_daily", fetch_futures, ["date"])
    update_monthly("institutional_position", fetch_institutional,
                   ["date", "institution"])
    update_monthly("large_trader_position", fetch_large_trader, ["date"])
    update_monthly("market_daily", fetch_market_daily, ["date"],
                   include_last=True)
    fill_spot_basis()
    print("all done")



import requests
resp = requests.post("https://www.taifex.com.tw/cht/3/futDataDown",
    data={"down_type": "1", "queryStartDate": "2026/12/22",
          "queryEndDate": "2026/12/24", "commodity_id": "TX"},
    headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
print(resp.status_code, len(resp.content))
print(resp.content[:300])