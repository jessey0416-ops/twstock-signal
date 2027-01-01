# TWStockSignal 網頁查詢 v1
import sqlite3
from flask import Flask, request, jsonify, render_template
from explain import explain
app = Flask(__name__)
_cache = {}
def cached(key, fn):
    if key not in _cache:
        _cache[key] = fn()
    return _cache[key]
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/stock")
def api_stock():
    no = request.args.get("no", "2330").strip()
    con = sqlite3.connect("twstock_demo.db"); con.row_factory = sqlite3.Row
    if not no.isdigit():
        hit = con.execute(
            "SELECT stock_no FROM names WHERE name LIKE ? ORDER BY LENGTH(name) LIMIT 1",
            (f"%{no}%",)).fetchone()
        if hit is None:
            return jsonify({"error": "查無股名"}), 404
        no = hit[0]

    r = con.execute("SELECT s.*,n.name,n.market FROM scores_new s LEFT JOIN names n ON s.stock_no=n.stock_no WHERE s.stock_no=?", (no,)).fetchone()
    if r is None:
        return jsonify({"error": "查無股號"}), 404
    pack = dict(r)
    try:
        x = _rq.get("https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK", timeout=10).json()[-1]
        pack["market_change"] = float(x["Change"])
    except Exception:
        pack["market_change"] = None

    key = f"explain-{no}-{str(pack.get('date',''))[:10]}"
    text = _cache.get(key)
    if not text or len(text) < 80:
        text = explain(pack)
        if text and len(text) >= 80:
            _cache[key] = text
    pack["explain"] = text

    return jsonify(pack)

@app.route("/api/top")
def api_top():
    con = sqlite3.connect("twstock_demo.db"); con.row_factory = sqlite3.Row
    out = {}
    for col in ["new_20d_score","new_40d_score","new_60d_score"]:
        rows = con.execute(f"SELECT s.stock_no,n.name,n.market,{col}_pct pct FROM scores_new s LEFT JOIN names n ON s.stock_no=n.stock_no WHERE s.stock_no IN (SELECT stock_no FROM scores_new ORDER BY new_win_score DESC LIMIT 300) ORDER BY {col} DESC LIMIT 10").fetchall()
        out[col] = [dict(r) for r in rows]
    for col in ["new_win_score"]:
        rows = con.execute("SELECT s.stock_no,n.name,n.market,new_win_score_pct pct FROM scores_new s LEFT JOIN names n ON s.stock_no=n.stock_no ORDER BY new_win_score DESC LIMIT 300").fetchall()
        out["strong"] = [dict(r) for r in rows]
    return jsonify(out)

import requests as _rq, datetime as _dt
@app.route("/api/market")
def api_market():
    def fetch():
        r = _rq.get("https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK", timeout=10)
        x = r.json()[-1]; d = x["Date"]
        return {"date": f"{int(d[:3])+1911}-{d[3:5]}-{d[5:]}",
                "index_close": float(x["TAIEX"]),
                "index_change": float(x["Change"]),
                "turnover_100m_twd": round(float(x["TradeValue"]) / 1e8, 1),
                "volume_100m_shares": round(float(x["TradeVolume"]) / 1e8, 1)}
    return jsonify(cached(f"market-{_dt.date.today()}", fetch))


@app.route("/api/kline")
def api_kline():
    no = request.args.get("no", "2330")
    import datetime as _d
    key = f"kline-{no}-{_d.date.today()}"
    if key in _cache: return jsonify(_cache[key])
    import datetime as _dt
    h = {"User-Agent": "Mozilla/5.0"}
    def safe_get(url, params):
        try:
            return _rq.get(url, params=params, headers=h, timeout=15)
        except Exception:
            return None
    rows = []
    today = _dt.date.today()
    for back in range(3, -1, -1):
        y, m = today.year, today.month - back
        while m <= 0: y, m = y - 1, m + 12
        r = safe_get("https://www.twse.com.tw/exchangeReport/STOCK_DAY",
            {"response": "json", "date": f"{y}{m:02d}01", "stockNo": no})
        if r is None: continue
        for x in r.json().get("data", []):
            rows.append([x[0], x[3], x[4], x[5], x[6], x[1]])
    if not rows:
        for back in range(3, -1, -1):
            y, m = today.year, today.month - back
            while m <= 0: y, m = y - 1, m + 12
            r = safe_get("https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock",
                {"code": no, "date": f"{y}/{m:02d}/01", "response": "json"})
            if r is None: continue
            for x in r.json()["tables"][0].get("data", []):
                rows.append([x[0], x[3], x[4], x[5], x[6], x[1]])
    if not rows:
        for suf in (".TW", ".TWO"):
            r = safe_get(f"https://query1.finance.yahoo.com/v8/finance/chart/{no}{suf}",
                         {"range": "6mo", "interval": "1d"})
            if r is None: continue
            try:
                res = r.json()["chart"]["result"][0]
                q = res["indicators"]["quote"][0]
                import datetime as _dd
                for i, ts in enumerate(res["timestamp"]):
                    if q["close"][i] is None: continue
                    rows.append([_dd.datetime.fromtimestamp(ts).strftime("%Y/%m/%d"),
                                 q["open"][i], q["high"][i], q["low"][i],
                                 q["close"][i], q["volume"][i] or 0])
                if rows: break
            except Exception:
                continue
    def num(s):
        s = str(s).replace(",", "").strip()
        return float(s) if s not in ("--", "-", "") else None
    out = [{"date": x[0], "open": num(x[1]), "high": num(x[2]),
                     "low": num(x[3]), "close": num(x[4]), "volume": num(x[5])}
                    for x in rows if num(x[4]) is not None]
    if out: _cache[key] = out
    return jsonify(out)


   
if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=False)