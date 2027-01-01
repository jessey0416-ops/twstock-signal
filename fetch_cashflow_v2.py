# Q19 現金流量表抓取 v2（115Q3 全上市櫃，3.5 秒間隔、退避重試、可續跑）
import io, os, time
import pandas as pd
import requests

URL = "https://mopsov.twse.com.tw/mops/web/t164sb05"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
QUARTERS = [(115, 3), (115, 2), (115, 1), (114, 4), (114, 3), (114, 2), (114, 1)]            # 先一季驗證覆蓋率，之後改這裡回補歷史
CACHE = "cashflow_cache_otc.csv"  # 新檔，不沿用錯位的舊 cache
INTERVAL = 3.5                   # 每個請求間隔秒數（1.2 秒會被 MOPS 封鎖）
ROWS = {"pretax_ytd": "本期稅前淨利（淨損）",
        "cfo_ytd": "營業活動之淨現金流入（流出）",
        "capex_ytd": "取得不動產、廠房及設備",
        "cfi_ytd": "投資活動之淨現金流入（流出）",
        "cff_ytd": "籌資活動之淨現金流入（流出）",
        "depr_ytd": "折舊費用"}
COLS = (["stock_no", "typek", "year", "season", "kind"]
        + list(ROWS) + [k + "_prev" for k in ROWS] + ["ok", "error"])
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


class Blocked(Exception):
    pass


def universe():
    # sii = SESSION.get("https://openapi.twse.com.tw/v1/opendata/t187ap03_L",
    #                   timeout=30).json()
    otc = SESSION.get("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O",
                      timeout=30).json()
    # out = [("sii", str(r["公司代號"]).strip()) for r in sii]
    out = [("otc", str(r["SecuritiesCompanyCode"]).strip()) for r in otc]
    out = [(t, c) for t, c in out if len(c) == 4 and c.isdigit()]
    print("universe", len(out),
          "sii", sum(t == "sii" for t, _ in out),
          "otc", sum(t == "otc" for t, _ in out), flush=True)
    return out


def norm(name):
    return (str(name).replace("　", "").replace(" ", "")
            .replace("(", "（").replace(")", "）").strip())


def parse_html(text):
    if "現金流量表" not in text:
        raise Blocked("page has no cashflow statement")
    try:
        tables = pd.read_html(io.StringIO(text))
    except ValueError as exc:
        raise Blocked(str(exc))
    kind = "合併" if "合併現金流量表" in text else (
        "個別" if "個別現金流量表" in text else "未知")
    big = max(tables, key=lambda t: t.shape[0] * t.shape[1])
    vals = {}
    for _, row in big.iterrows():
        name = norm(row.iloc[0])
        for key, label in ROWS.items():
            if name == norm(label) and key not in vals:
                vals[key] = pd.to_numeric(row.iloc[1], errors="coerce")
                if len(row) > 2:  # 去年同期欄，順手存下來省一次回補
                    vals[key + "_prev"] = pd.to_numeric(row.iloc[2],
                                                        errors="coerce")
    return kind, vals


def fetch_one(typek, co, year, season):
    params = {"TYPEK": typek, "co_id": co, "year": year,
              "season": f"{season:02d}", "step": 1, "firstin": 1,
              "off": 1, "encodeURIComponent": 1}
    resp = SESSION.get(URL, params=params, timeout=30)
    resp.encoding = "utf-8"
    return parse_html(resp.text)


def load_cache():
    records = {}
    if os.path.exists(CACHE):
        old = pd.read_csv(CACHE, dtype={"stock_no": str})
        for rec in old.to_dict("records"):
            key = (str(rec["stock_no"]).zfill(4),
                   int(rec["year"]), int(rec["season"]))
            records[key] = rec
    return records


def save_cache(records):
    df = pd.DataFrame(list(records.values()))
    df = df.reindex(columns=COLS)
    df = df.sort_values(["year", "season", "stock_no"])
    df.to_csv(CACHE + ".tmp", index=False)
    os.replace(CACHE + ".tmp", CACHE)


def main():
    records = load_cache()
    done = {k for k, r in records.items() if r.get("ok") == 1}
    print("cache existing", len(records), "already ok", len(done), flush=True)
    jobs = [(t, c, y, s) for t, c in universe() for y, s in QUARTERS
            if (c, y, s) not in done]
    print("jobs", len(jobs),
          "estimated hours", round(len(jobs) * INTERVAL / 3600, 2), flush=True)
    ok = fail = 0
    start = time.time()
    try:
        for i, (typek, co, year, season) in enumerate(jobs, 1):
            rec = {"stock_no": co, "typek": typek, "year": year,
                   "season": season, "error": ""}
            for attempt, wait in enumerate([0, 120, 300]):
                if wait:
                    print(f"blocked at {co}, cooling down {wait}s "
                          f"(retry {attempt})", flush=True)
                    time.sleep(wait)
                try:
                    kind, vals = fetch_one(typek, co, year, season)
                    rec["kind"] = kind
                    rec.update(vals)
                    rec["ok"] = int("cfo_ytd" in vals
                                    and pd.notna(vals["cfo_ytd"]))
                    if not rec["ok"]:
                        rec["error"] = "cfo row not found"
                    break
                except Blocked as exc:
                    if attempt == 2:
                        records[(co, year, season)] = {
                            **rec, "kind": "未知", "ok": 0,
                            "error": f"BLOCKED {exc}"[:80]}
                        save_cache(records)
                        print("still blocked after cooldown, stopping. "
                              "Rerun later to resume.", flush=True)
                        return
                except Exception as exc:
                    rec["kind"], rec["ok"] = "未知", 0
                    rec["error"] = f"ERROR {exc}"[:80]
                    break
            records[(co, year, season)] = rec
            ok += rec["ok"]
            fail += 1 - rec["ok"]
            if i % 50 == 0:
                save_cache(records)
                print("progress", i, "/", len(jobs), "ok", ok, "fail", fail,
                      "elapsed_min", round((time.time() - start) / 60, 1),
                      flush=True)
            time.sleep(INTERVAL)
    except KeyboardInterrupt:
        save_cache(records)
        print("\ninterrupted, progress saved. Rerun to resume.", flush=True)
        return
    save_cache(records)
    print("done ok", ok, "fail", fail,
          "coverage", round(ok / max(ok + fail, 1), 4), flush=True)


if __name__ == "__main__":
    main()