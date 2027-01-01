import requests
r = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes", timeout=30)
print(r.status_code, len(r.text))
d = r.json(); print(len(d)); print(d[0])

import re
codes=[x["SecuritiesCompanyCode"] for x in d]
print("4碼", sum(1 for c in codes if re.fullmatch(r"\d{4}",c)))
print("00開頭", sum(1 for c in codes if c.startswith("00")))

import requests
u="https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock"
r=requests.get(u,params={"code":"6488","date":"2026/12/01","id":"","response":"json"},timeout=30)
print(r.status_code, r.text[:500])

import requests
u="https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
r=requests.get(u,params={"date":"2026/12/28","id":"","response":"json"},timeout=30)
print(r.status_code, r.text[:400])

params={"type":"Daily","sect":"EW","date":"2026/12/28","id":"","response":"json"}
u="https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php"
r=requests.get(u,params={"l":"zh-tw","o":"json","d":"115/12/28","se":"EW"},headers={"User-Agent":"Mozilla/5.0"},timeout=30)
print(r.status_code, r.text[:400])

u="https://www.tpex.org.tw/www/zh-tw/margin/balance"
r=requests.get(u,params={"date":"2026/12/28","id":"","response":"json"},timeout=30)
print(r.status_code, r.text[:400])

u="https://mopsov.twse.com.tw/nas/t21/otc/t21sc03_113_1_0.html"
r=requests.get(u,headers={"User-Agent":"Mozilla/5.0"},timeout=30)
print(r.status_code, len(r.text), r.text[:300])