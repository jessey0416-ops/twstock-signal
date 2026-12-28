import numpy as np, pandas as pd
from sqlalchemy import create_engine
engine = create_engine("sqlite:///twstock.db")
px = pd.read_sql("SELECT * FROM daily_price ORDER BY stock_no, date",
                 engine)
px["date"] = pd.to_datetime(px["date"])

def etf_pair_year(form_year, test_year, etf="0050",
                  z_entry=2.0, bull_thr=0.10):
    liq = (px[(px["date"] >= f"{form_year}-01-01")
              & (px["date"] < f"{test_year}-01-01")
              & (~px["stock_no"].str.startswith("00"))]
           .groupby("stock_no")["amount"].mean()
           .sort_values(ascending=False).head(100).index.tolist())
    close_p = px[px["stock_no"].isin(liq + [etf])].pivot(
        index="date", columns="stock_no", values="close").sort_index()
    form = close_p[(close_p.index >= f"{form_year}-01-01")
                   & (close_p.index < f"{test_year}-01-01")]
    test = close_p[(close_p.index >= f"{test_year}-01-01")
                   & (close_p.index < f"{test_year+1}-01-01")]
    def bt(a):
        xy = pd.concat([np.log(form[etf]), np.log(form[a])],
                       axis=1).dropna()
        beta = np.polyfit(xy.iloc[:, 0], xy.iloc[:, 1], 1)[0]
        full = close_p[[etf, a]].dropna()
        spread = np.log(full[a]) - beta * np.log(full[etf])
        z = ((spread - spread.rolling(60).mean())
             / spread.rolling(60).std()).reindex(test.index)
        pos, rets, prev = 0, [], 0
        ra, re = test[a].pct_change(), test[etf].pct_change()
        idx_ret60 = close_p[etf].pct_change(60).reindex(test.index)
        for t in range(1, len(z)):
            bull = idx_ret60.iloc[t-1] > bull_thr
            if pos == 0 and bull and z.iloc[t-1] > z_entry:
                pos = 1
            elif pos == 0 and bull and z.iloc[t-1] < -z_entry:
                pos = -1
            elif pos != 0 and not bull:
                pos = 0
            elif pos != 0 and abs(z.iloc[t-1]) < 0.5:
                pos = 0
            elif pos != 0 and abs(z.iloc[t-1]) > 3.5:
                pos = 0
            cost = 0.0038 if pos != prev else 0
            prev = pos
            borrow = 0.02 / 252 if pos != 0 else 0
            rets.append(pos * (ra.iloc[t] - beta * re.iloc[t])
                        / (1 + abs(beta)) - cost - borrow)
        return pd.Series(rets, index=test.index[1:])
    port = pd.concat([bt(a) for a in liq],
                     axis=1).mean(axis=1).fillna(0)
    total = (1 + port).prod() - 1
    sharpe = port.mean() / port.std() * np.sqrt(252)
    print(test_year, "z", z_entry, "bull", bull_thr,
          "total", round(total, 4), "sharpe", round(sharpe, 3))
    return port

for z_thr in [1.5, 2.0, 2.5]:
    for bull_thr in [0.05, 0.10, 0.15]:
        etf_pair_year(2024, 2025, z_entry=z_thr, bull_thr=bull_thr)
        etf_pair_year(2025, 2026, z_entry=z_thr, bull_thr=bull_thr)


# E82 價差OU半衰期分布
def half_life(spread):
    s = spread.dropna()
    ds = s.diff().dropna()
    lag = s.shift(1).dropna()
    ds, lag = ds.align(lag, join="inner")
    beta = np.polyfit(lag, ds, 1)[0]
    return -np.log(2) / beta if beta < 0 else np.nan

liq = (px[(px["date"] >= "2025-01-01") & (px["date"] < "2026-01-01")
          & (~px["stock_no"].str.startswith("00"))]
       .groupby("stock_no")["amount"].mean()
       .sort_values(ascending=False).head(100).index.tolist())
close_p = px[px["stock_no"].isin(liq + ["0050"])].pivot(
    index="date", columns="stock_no", values="close").sort_index()
form = close_p[(close_p.index >= "2025-01-01")
               & (close_p.index < "2026-01-01")]
hls = []
for a in liq:
    xy = pd.concat([np.log(form["0050"]), np.log(form[a])],
                   axis=1).dropna()
    beta = np.polyfit(xy.iloc[:, 0], xy.iloc[:, 1], 1)[0]
    spread = np.log(form[a]) - beta * np.log(form["0050"])
    hls.append((a, half_life(spread)))
hl = pd.Series([h for _, h in hls]).dropna()
print("half_life median", round(hl.median(), 1),
      "mean", round(hl.mean(), 1), "n", len(hl))
print(sorted(hls, key=lambda x: x[1])[:5])

etfs = (px[px["stock_no"].str.startswith("00")]
        .groupby("stock_no")["amount"].mean()
        .sort_values(ascending=False).head(30).index.tolist())
for etf in etfs:
    try:
        etf_pair_year(2025, 2026, etf=etf)
    except Exception as e:
        print(etf, "skip", e)
port = etf_pair_year(2025, 2026)
port.to_csv("pairs_new_daily.csv", header=["ret"])
print(len(port))