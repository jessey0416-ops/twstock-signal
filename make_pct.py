import sqlite3, pandas as pd
con=sqlite3.connect("twstock_demo.db")
for table,cols in [("scores",["short_score","mid_score","target_score"]),
("scores_new",["new_win_score","new_20d_score","new_40d_score","new_60d_score"])]:
    df=pd.read_sql(f"SELECT * FROM {table}",con)
    for c in cols:
        df[c+"_pct"]=(df[c].rank(pct=True)*100).round(1)
    df.to_sql(table,con,if_exists="replace",index=False)
    print(table,len(df))
