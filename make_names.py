import requests, sqlite3, pandas as pd, html
rows=[]
for url,market in [("https://openapi.twse.com.tw/v1/opendata/t187ap03_L","上市"),
("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O","上櫃")]:
    for x in requests.get(url,timeout=30).json():
        no=x.get("公司代號") or x.get("SecuritiesCompanyCode")
        short=html.unescape(x.get("公司簡稱") or x.get("CompanyAbbreviation") or "").replace("*","").strip()
        full=html.unescape(x.get("公司名稱") or x.get("CompanyName") or "")
        full=full.replace("股份有限公司","").replace("控股","").strip()
        name=short if len(short)>=2 else full
        if no and name: rows.append((str(no),name,market))
pd.DataFrame(rows,columns=["stock_no","name","market"]).drop_duplicates("stock_no").to_sql(
"names",sqlite3.connect("twstock_demo.db"),if_exists="replace",index=False)
print(len(rows))
