# Q19 現金流量表來源探測（MOPS t164sb05，只探 6 個案例）
import io, re, time
import pandas as pd
import requests

URL = "https://mopsov.twse.com.tw/mops/web/t164sb05"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
CASES = [("sii", "2330", 115, 3),   # 上市大型
         ("sii", "2317", 115, 3),   # 上市大型
         ("sii", "2882", 115, 3),   # 金控，格式可能不同
         ("otc", "3081", 115, 3),   # 上櫃
         ("sii", "2330", 112, 4),   # 歷史深度
         ("sii", "2330", 113, 1)]   # 歷史深度
KEYS = ["營業活動之淨現金流入", "取得不動產", "本期稅前淨利",
        "投資活動之淨現金流入", "籌資活動之淨現金流入"]

for typek, co, year, season in CASES:
    params = {"TYPEK": typek, "co_id": co, "year": year,
              "season": f"{season:02d}", "step": 1, "firstin": 1,
              "off": 1, "encodeURIComponent": 1}
    try:
        resp = requests.get(URL, params=params, headers=HEADERS, timeout=30)
        resp.encoding = "utf-8"
        text = resp.text
        kind = "合併" if "合併現金流量表" in text else (
            "個別" if "個別現金流量表" in text else "未知")
        print(f"\n== {typek} {co} {year}Q{season} status {resp.status_code} "
              f"len {len(text)} {kind}")
        tables = pd.read_html(io.StringIO(text))
        print("tables", len(tables), [t.shape for t in tables])
        found = 0
        for t in tables:
            for _, row in t.iterrows():
                first = str(row.iloc[0])
                if any(k in first for k in KEYS):
                    vals = [str(v) for v in row.iloc[1:3]]
                    print(" ", first.strip(), vals)
                    found += 1
        if found == 0:
            print("  關鍵列沒找到，前 300 字:", re.sub(r"\s+", " ", text)[:300])
    except Exception as exc:
        print(f"\n== {typek} {co} {year}Q{season} ERROR {exc}")
    time.sleep(3)
print("\ndone")