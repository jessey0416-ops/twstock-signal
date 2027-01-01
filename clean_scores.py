import sqlite3, pandas as pd
con=sqlite3.connect("twstock_demo.db")
con.execute("DELETE FROM scores_new WHERE stock_no NOT GLOB '[0-9][0-9][0-9][0-9]'")
con.commit()
df=pd.read_sql("SELECT * FROM scores_new",con)
for c in ["new_win_score","new_20d_score","new_40d_score","new_60d_score"]:
    df[c+"_pct"]=(df[c].rank(pct=True)*100).round(1)
df.to_sql("scores_new",con,if_exists="replace",index=False)
print(len(df))


import requests
h={"User-Agent":"Mozilla/5.0"}
r=requests.get("https://www.twse.com.tw/exchangeReport/STOCK_DAY",
  params={"response":"json","date":"20261201","stockNo":"2330"},headers=h,timeout=10)
print("上市",r.status_code,r.json().get("data",[])[-1:])
r=requests.get("https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock",
  params={"code":"4174","date":"2026/12/01","response":"json"},headers=h,timeout=10)
print("上櫃",r.status_code,r.text[:300])