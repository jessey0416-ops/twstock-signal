import time, io
import pandas as pd
import requests
from sqlalchemy import create_engine

engine = create_engine("sqlite:///twstock.db")
H = {"User-Agent": "Mozilla/5.0"}

rows_all = []
for ym in pd.period_range("2023-12", "2026-11", freq="M"):
    roc = ym.year - 1911
    u = f"https://mopsov.twse.com.tw/nas/t21/otc/t21sc03_{roc}_{ym.month}_0.html"
    r = requests.get(u, headers=H, timeout=30)
    r.encoding = "big5"
    tables = [t for t in pd.read_html(io.StringIO(r.text)) if t.shape[1] >= 10]
    df = pd.concat(tables, ignore_index=True)
    df.columns = [str(c[-1]).replace(" ", "") if isinstance(c, tuple) else str(c) for c in df.columns]
    print(ym, df.shape, list(df.columns), flush=True)
    code_col = [c for c in df.columns if "代號" in c][0]
    df = df[df[code_col].astype(str).str.fullmatch(r"\d{4}")].copy()
    def col(key):
        return pd.to_numeric(df[[c for c in df.columns if key in c][0]].astype(str).str.replace(",", ""), errors="coerce")
    out = pd.DataFrame({
        "stock_no": df[code_col].astype(str),
        "data_month": ym.to_timestamp(),
        "yoy_pct": col("去年同月增減"),
        "mom_pct": col("上月比較增減"),
        "cum_yoy_pct": col("前期比較增減"),
    })
    out["available_date"] = (ym + 1).to_timestamp() + pd.Timedelta(days=10)
    rows_all.append(out)
    time.sleep(3)

all_df = pd.concat(rows_all, ignore_index=True)
all_df.to_sql("monthly_revenue_otc", engine, if_exists="replace", index=False)
print("saved", len(all_df), all_df["stock_no"].nunique())

import time, io
import pandas as pd
import requests
from sqlalchemy import create_engine

engine = create_engine("sqlite:///twstock.db")
H = {"User-Agent": "Mozilla/5.0"}

rows_all = []
for ym in pd.period_range("2023-12", "2026-11", freq="M"):
    roc = ym.year - 1911
    u = f"https://mopsov.twse.com.tw/nas/t21/otc/t21sc03_{roc}_{ym.month}_0.html"
    r = requests.get(u, headers=H, timeout=30)
    r.encoding = "big5"
    tables = [t for t in pd.read_html(io.StringIO(r.text)) if t.shape[1] >= 10]
    df = pd.concat(tables, ignore_index=True)
    df.columns = [str(c[-1]).replace(" ", "") if isinstance(c, tuple) else str(c) for c in df.columns]
    print(ym, df.shape, list(df.columns), flush=True)
    code_col = [c for c in df.columns if "代號" in c][0]
    df = df[df[code_col].astype(str).str.fullmatch(r"\d{4}")].copy()
    def col(key):
        return pd.to_numeric(df[[c for c in df.columns if key in c][0]].astype(str).str.replace(",", ""), errors="coerce")
    out = pd.DataFrame({
        "stock_no": df[code_col].astype(str),
        "data_month": ym.to_timestamp(),
        "yoy_pct": col("去年同月增減"),
        "mom_pct": col("上月比較增減"),
        "cum_yoy_pct": col("前期比較增減"),
    })
    out["available_date"] = (ym + 1).to_timestamp() + pd.Timedelta(days=10)
    rows_all.append(out)
    time.sleep(3)

all_df = pd.concat(rows_all, ignore_index=True)
all_df.to_sql("monthly_revenue_otc", engine, if_exists="replace", index=False)
print("saved", len(all_df), all_df["stock_no"].nunique())

print(r.status_code, len(r.text))