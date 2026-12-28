# Q19 現金流量表抓取（pilot: 115Q3 全上市櫃，可續跑）
import io, os, time
import pandas as pd
import requests

URL = "https://mopsov.twse.com.tw/mops/web/t164sb05"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
QUARTERS = [(115, 3)]          # pilot 先一季，之後改這裡回補歷史
CACHE = "cashflow_cache.csv"
ROWS = {"pretax_ytd": "本期稅前淨利（淨損）",
        "cfo_ytd": "營業活動之淨現金流入（流出）",
        "capex_ytd": "取得不動產、廠房及設備",
        "cfi_ytd": "投資活動之淨現金流入（流出）",
        "cff_ytd": "籌資活動之淨現金流入（流出）",
        "depr_ytd": "折舊費用"}

def universe():
    sii = requests.get("https://openapi.twse.com.tw/v1/opendata/t187ap03_L",
                       headers=HEADERS, timeout=30).json()
    otc = requests.get("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O",
                       headers=HEADERS, timeout=30).json()
    out = [("sii", str(r["公司代號"]).strip()) for r in sii]
    out += [("otc", str(r["SecuritiesCompanyCode"]).strip()) for r in otc]
    out = [(t, c) for t, c in out if len(c) == 4 and c.isdigit()]
    print("universe", len(out),
          "sii", sum(t == "sii" for t, _ in out),
          "otc", sum(t == "otc" for t, _ in out))
    return out

def fetch_one(typek, co, year, season):
    params = {"TYPEK": typek, "co_id": co, "year": year,
              "season": f"{season:02d}", "step": 1, "firstin": 1,
              "off": 1, "encodeURIComponent": 1}
    resp = requests.get(URL, params=params, headers=HEADERS, timeout=30)
    resp.encoding = "utf-8"
    text = resp.text
    kind = "合併" if "合併現金流量表" in text else (
        "個別" if "個別現金流量表" in text else "未知")
    tables = pd.read_html(io.StringIO(text))
    big = max(tables, key=lambda t: t.shape[0] * t.shape[1])
    vals = {}
    for _, row in big.iterrows():
        name = str(row.iloc[0]).strip()
        for key, label in ROWS.items():
            if name == label and key not in vals:
                vals[key] = pd.to_numeric(row.iloc[1], errors="coerce")
    return kind, vals

done = set()
if os.path.exists(CACHE):
    old = pd.read_csv(CACHE, dtype={"stock_no": str})
    done = set(zip(old["stock_no"], old["year"], old["season"]))
print("cache existing", len(done))

records, ok, fail = [], 0, 0
jobs = [(t, c, y, s) for t, c in universe() for y, s in QUARTERS
        if (c, y, s) not in done]
print("jobs", len(jobs))
for i, (typek, co, year, season) in enumerate(jobs, 1):
    rec = {"stock_no": co, "typek": typek, "year": year, "season": season}
    try:
        kind, vals = fetch_one(typek, co, year, season)
        rec["kind"] = kind
        rec.update(vals)
        rec["ok"] = int("cfo_ytd" in vals and pd.notna(vals["cfo_ytd"]))
    except Exception as exc:
        rec["kind"], rec["ok"] = f"ERROR {exc}"[:80], 0
    ok += rec["ok"]; fail += 1 - rec["ok"]
    records.append(rec)
    if i % 100 == 0:
        pd.DataFrame(records).to_csv(
            CACHE, mode="a", header=not os.path.exists(CACHE), index=False)
        records = []
        print("progress", i, "/", len(jobs), "ok", ok, "fail", fail)
    time.sleep(1.2)
if records:
    pd.DataFrame(records).to_csv(
        CACHE, mode="a", header=not os.path.exists(CACHE), index=False)
print("done ok", ok, "fail", fail, "coverage", round(ok / max(ok + fail, 1), 4))