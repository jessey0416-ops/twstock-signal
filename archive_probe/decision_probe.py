import configparser
import requests

cfg = configparser.ConfigParser()
cfg.read("config.ini", encoding="utf-8")
key = cfg["Gemini"]["API_KEY"]
print("key found:", bool(key))

resp = requests.post(
    "https://generativelanguage.googleapis.com/v1beta/decisions",
    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    json={
        "model": "gemini-decision-2",
        "input": "台積電今日外資買超佔成交量 12%，近5日累計買超，股價站上20日均線。",
        "questions": {
            "up_5d": {
                "type": "noul",
                "instructions": "這檔股票未來5個交易日上漲的可能性高嗎？",
            }
        },
    },
    timeout=30,
)
print(resp.status_code)
print(resp.text[:1000])

