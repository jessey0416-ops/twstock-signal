import shutil, sqlite3
shutil.copy("twstock.db", "twstock_demo.db")
con = sqlite3.connect("twstock_demo.db")
tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
for t in tables:
    cols = [c[1] for c in con.execute(f"PRAGMA table_info({t})")]
    if "date" in cols:
        con.execute(f"DELETE FROM {t} WHERE date < '2025-10-01'")
        print(t, "trimmed")
con.commit(); con.execute("VACUUM"); con.close()
print("done")