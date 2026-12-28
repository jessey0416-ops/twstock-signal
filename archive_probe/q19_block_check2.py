# Q19 解封確認（只打 1466 一個請求）
import io, re
import pandas as pd
import requests

URL = "https://mopsov.twse.com.tw/mops/web/t164sb05"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
params = {"TYPEK": "sii", "co_id": "1466", "year": 115, "season": "03",
          "step": 1, "firstin": 1, "off": 1, "encodeURIComponent": 1}
resp = requests.get(URL, params=params, headers=HEADERS, timeout=30)
resp.encoding = "utf-8"
text = resp.text
print("status", resp.status_code, "len", len(text))
for kw in ["合併現金流量表", "個別現金流量表", "營業活動之淨現金流入",
           "頻繁", "稍後再試", "驗證碼"]:
    print(kw, kw in text)
try:
    tables = pd.read_html(io.StringIO(text))
    print("tables", len(tables), [t.shape for t in tables][:5])
except Exception as exc:
    print("read_html ERROR", exc)
i = text.find("營業活動之淨現金流入")
if i >= 0:
    snippet = re.sub(r"<[^>]+>", " ", text[i:i + 400])
    print(re.sub(r"\s+", " ", snippet))