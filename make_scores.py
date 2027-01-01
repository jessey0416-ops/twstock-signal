from sqlalchemy import create_engine
from explain import build_features, fact_pack
import pandas as pd, sqlite3
engine = create_engine("sqlite:///twstock.db")
dfm, best, rev = build_features(engine)
latest = dfm["date"].max()
rows = []
for no in dfm[dfm["date"] == latest]["stock_no"]:
    p = fact_pack(dfm, best, rev, no)
    if p: rows.append(p)
pd.DataFrame(rows).to_sql("scores", sqlite3.connect("twstock_demo.db"),
                          if_exists="replace", index=False)
print(latest, len(rows))