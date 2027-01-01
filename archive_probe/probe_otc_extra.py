import pandas as pd
from sqlalchemy import create_engine
e = create_engine("sqlite:///twstock.db")
df = pd.read_sql("SELECT * FROM daily_price_otc", e, parse_dates=["date"])
print(df.shape, df["date"].min(), df["date"].max())
print(df.isna().mean().round(4))
df = df.sort_values(["stock_no","date"])
df["ret1"] = df.groupby("stock_no")["close"].pct_change()
print(df["ret1"].describe(percentiles=[.001,.01,.99,.999]))
print("ret>10%", (df["ret1"]>0.10).sum(), "ret<-10%", (df["ret1"]<-0.10).sum())
print(df.nlargest(10,"ret1")[["date","stock_no","close","ret1"]])
print(df.nsmallest(10,"ret1")[["date","stock_no","close","ret1"]])
print("=====")
x = df[df["ret1"].abs()>0.105].copy()
x["ret_chg"] = x["change"]/(x["close"]-x["change"])
print(x[["date","stock_no","close","change","ret1","ret_chg"]].head(15).to_string())
print(x["ret_chg"].describe())

import shutil, sqlite3
shutil.copy("twstock.db", "twstock_backup_20261230.db")
con = sqlite3.connect("twstock.db")
cols = [r[1] for r in con.execute("PRAGMA table_info(daily_price_otc)")]
if "is_ex_dividend" not in cols:
    con.execute("ALTER TABLE daily_price_otc ADD COLUMN is_ex_dividend INTEGER DEFAULT 0")
df["flag"] = ((df["change"].isna() & df["close"].notna()) | (df["ret1"].abs()>0.105)).astype(int)
print("flag", df["flag"].sum())
for _, r in df[df["flag"]==1].iterrows():
    con.execute("UPDATE daily_price_otc SET is_ex_dividend=1 WHERE substr(date,1,10)=? AND stock_no=?",
            (str(r["date"].date()), r["stock_no"]))
con.commit()
print(con.execute("SELECT is_ex_dividend, COUNT(*) FROM daily_price_otc GROUP BY 1").fetchall())
con.close()

for t in ["institutional_otc","margin_otc","monthly_revenue_otc","sbl_otc","cashflow_otc"]:
    d = pd.read_sql(f"SELECT * FROM {t}", e)
    print(t, d.shape)
    print(d.isna().mean().round(4).to_dict())

for t in ["daily_price_otc","institutional_otc","margin_otc","sbl_otc"]:
    d = pd.read_sql(f"SELECT date, stock_no FROM {t}", e)
    print(t, "dup", d.duplicated().sum())
d = pd.read_sql("SELECT stock_no, data_month FROM monthly_revenue_otc", e)
print("revenue dup", d.duplicated().sum())

con = sqlite3.connect("twstock.db")
cur = con.execute("""UPDATE daily_price_otc
SET close=amount/volume, open=amount/volume, high=amount/volume, low=amount/volume
WHERE close IS NULL AND volume>0""")
print("filled", cur.rowcount)
con.commit(); con.close()