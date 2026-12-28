# TWStockSignal 網頁查詢 v1
from flask import Flask, request, jsonify, render_template
from sqlalchemy import create_engine
from explain import build_features, fact_pack, explain

app = Flask(__name__)
engine = create_engine("sqlite:///twstock_demo.db")
dfm, best_cols, rev_cols = build_features(engine)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/stock")
def api_stock():
    no = request.args.get("no", "2330")
    pack = fact_pack(dfm, best_cols, rev_cols, no)
    if pack is None:
        return jsonify({"error": "查無股號"}), 404
    pack["explain"] = explain(pack)
    return jsonify(pack)

if __name__ == "__main__":
   app.run(host="0.0.0.0", debug=True)