import sqlite3
import numpy as np
import pandas as pd

df = pd.read_csv("cashflow_cache_otc.csv", dtype={"stock_no": str})
df = df[df["ok"] == 1].copy()

cols = ["pretax", "cfo", "capex", "cfi", "cff", "depr"]
# 上一年度全年：優先用去年Q4的ytd，114年用114Q4的prev欄（=FY113）
fy = df[df["season"] == 4][["stock_no", "year"] + [f"{c}_ytd" for c in cols]].copy()
fy.columns = ["stock_no", "fy_year"] + [f"{c}_fy" for c in cols]
df["fy_year"] = df["year"] - 1
df = df.merge(fy, on=["stock_no", "fy_year"], how="left")
fy2 = df[df["season"] == 4][["stock_no", "year"] + [f"{c}_ytd_prev" for c in cols]].copy()
fy2.columns = ["stock_no", "fy2_year"] + [f"{c}_fy2" for c in cols]
df["fy2_year"] = df["year"]
df = df.merge(fy2, on=["stock_no", "fy2_year"], how="left")
for c in cols:
    fy_prev = df[f"{c}_fy"].fillna(df[f"{c}_fy2"])
    df[f"{c}_ttm"] = np.where(df["season"] == 4, df[f"{c}_ytd"],
                              fy_prev + df[f"{c}_ytd"] - df[f"{c}_ytd_prev"])

def avail(row):
    y = row["year"] + 1911
    return {1: f"{y}-05-16", 2: f"{y}-08-15", 3: f"{y}-11-15", 4: f"{y+1}-04-01"}[row["season"]]

df["available_date"] = df.apply(avail, axis=1)
out = df[["stock_no", "typek", "year", "season", "available_date"]
         + [f"{c}_ttm" for c in cols]]
con = sqlite3.connect("twstock.db")
out.to_sql("cashflow_otc", con, if_exists="replace", index=False)
con.close()
print(out.shape, out["available_date"].min(), out["available_date"].max())
# print(out[out["stock_no"] == "2330"].to_string(index=False))