# Q19 pilot 失敗診斷（只讀 cache，不打網站）
import pandas as pd

df = pd.read_csv("cashflow_cache.csv", dtype={"stock_no": str})
print("shape", df.shape)
print("columns", list(df.columns))
print("\nok by typek")
print(df.groupby("typek")["ok"].agg(["sum", "count", "mean"]).round(4))

kind = df["kind"].astype(str)
group = kind.where(~kind.str.startswith("ERROR"), "ERROR")
print("\nkind 組成")
print(group.value_counts(dropna=False))
print("\nERROR 訊息前 10")
print(kind[kind.str.startswith("ERROR")].value_counts().head(10))

df["block"] = df.index // 200
print("\n每 200 家的 ok 數（看是不是前段成功、後段全滅）")
print(df.groupby("block")["ok"].agg(["sum", "count"]))

ok_idx = df.index[df["ok"] == 1]
print("\nok 位置：第一筆", ok_idx.min() if len(ok_idx) else None,
      "最後一筆", ok_idx.max() if len(ok_idx) else None, "共", len(ok_idx))
print("\n失敗樣本前 10")
print(df[df["ok"] == 0][["stock_no", "typek", "kind"]].head(10).to_string(index=False))
if "cfo_ytd" in df.columns:
    print("\ncfo_ytd 有值筆數", int(df["cfo_ytd"].notna().sum()))