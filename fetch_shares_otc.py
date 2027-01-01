import requests, pandas as pd
from sqlalchemy import create_engine
r=requests.get("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O",timeout=20)
df=pd.DataFrame(r.json())
print(df.columns.tolist())
print(df.iloc[0].to_dict())
out = pd.DataFrame({"stock_no": df["SecuritiesCompanyCode"],
                    "shares": pd.to_numeric(df["IssueShares"], errors="coerce"),
                    "industry": df["SecuritiesIndustryCode"]})
out.to_sql("shares_otc", create_engine("sqlite:///twstock.db"), if_exists="replace", index=False)
print(len(out))
