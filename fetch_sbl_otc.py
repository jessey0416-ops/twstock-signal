import requests, time, pandas as pd
from sqlalchemy import create_engine
engine = create_engine("sqlite:///twstock.db")
try:
    done = set(pd.read_sql("SELECT DISTINCT date FROM sbl_otc", engine)["date"].astype(str))
except Exception:
    done = set()
rows=[]
for d in pd.bdate_range("2024-01-02","2026-12-28"):
    ds=d.strftime("%Y-%m-%d")
    if ds in done: continue
    r=requests.get("https://www.tpex.org.tw/www/zh-tw/margin/sbl",params={"date":d.strftime("%Y/%m/%d")},timeout=20)
    try: data=r.json()["tables"][0]["data"]
    except Exception: data=[]
    for x in data:
        if len(x[0])==4 and x[0].isdigit():
            rows.append({"date":ds,"stock_no":x[0],
                "sbl_sell":int(x[9].replace(",","") or 0),
                "sbl_balance":int(x[12].replace(",","") or 0)})
    print(ds,len(data)); time.sleep(0.5)
pd.DataFrame(rows).to_sql("sbl_otc",engine,if_exists="append",index=False)
print("saved",len(rows))
