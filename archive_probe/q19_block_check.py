# Q19 封鎖頁檢查（只打 2 個請求）
import re, time
import requests

URL = "https://mopsov.twse.com.tw/mops/web/t164sb05"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

for co in ["1466", "2330"]:   # 1466 是第一家失敗的，2330 是探測成功過的
    params = {"TYPEK": "sii", "co_id": co, "year": 115, "season": "03",
              "step": 1, "firstin": 1, "off": 1, "encodeURIComponent": 1}
    resp = requests.get(URL, params=params, headers=HEADERS, timeout=30)
    resp.encoding = "utf-8"
    text = re.sub(r"<[^>]+>", " ", resp.text)
    text = re.sub(r"\s+", " ", text).strip()
    print(f"\n== {co} status {resp.status_code} len {len(resp.text)}")
    print(text[:600])
    time.sleep(5)
print("\ndone")